"""V4.9 rank buffers, financial gates, execution and replay checks."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import growth
import market
import research
import retention
import test_growth


class Rules(unittest.TestCase):
    def setUp(self):
        self.f = pd.DataFrame(
            dict(
                GQ=np.linspace(1, 0, 60),
                industry=[str(i % 10) for i in range(60)],
                PARENT_NETPROFIT=1.0,
                DEDUCT_BASIC_EPS=1.0,
                MGJYXJJE=1.0,
            ),
            index=[f"s{i+1}" for i in range(60)],
        )

    def test_cutoffs_and_order(self):
        books = retention.rules(self.f)
        held = {"s30", "s31", "s50", "s51", "absent"}
        for k, expected in [("R30", [30]), ("R50", [30, 31, 50])]:
            plan = books[k].select(held)
            self.assertEqual(
                plan.place.tolist(), list(range(1, 21 - len(expected))) + expected
            )
            self.assertTrue(plan.weight.eq(0.05).all())
        self.assertEqual(books["RP"].select(held).place.tolist(), list(range(1, 21)))

    def test_industry_limit_applies_to_retained_names_first(self):
        self.f.loc["s21":"s26", "industry"] = "same"
        plan = retention.rules(self.f)["R30"].select(set(self.f.loc["s21":"s26"].index))
        self.assertEqual(
            plan.loc[plan.industry == "same"].place.tolist(), [21, 22, 23, 24]
        )
        self.assertEqual(len(plan), 20)

    def test_missing_invalid_and_financial_exemptions(self):
        self.f.loc["s1":"s6", "MGJYXJJE"] = [0, np.nan, -1, 0, -1, np.nan]
        self.f.loc["s1":"s4", "industry"] = ["银行", "非银金融", "银行", "非银金融"]
        self.f.loc["s3", "DEDUCT_BASIC_EPS"] = 0
        self.f.loc["s4", "PARENT_NETPROFIT"] = np.nan
        self.f.loc["s7", "DEDUCT_BASIC_EPS"] = np.inf
        self.assertEqual(
            retention.passes(self.f).head(8).tolist(),
            [True, True, False, False, False, False, False, True],
        )

    def test_screen_precedes_rank_without_rescoring(self):
        self.f.loc["s1":"s10", "MGJYXJJE"] = 0
        plan = retention.rules(self.f)["RP30"].select({"s1", "s40", "s41"})
        self.assertEqual(plan.index[-1], "s40")
        self.assertEqual(plan.place.iloc[-1], 30)
        self.assertNotIn("s1", plan.index)
        self.assertEqual(plan.GQ.iloc[-1], self.f.at["s40", "GQ"])

    def test_ties_keep_input_order_and_cash_if_empty(self):
        self.f["GQ"] = 0.7
        self.f["PARENT_NETPROFIT"] = 0
        books = retention.rules(self.f)
        self.assertEqual(
            books["R30"].select({}).index.tolist(), self.f.index[:20].tolist()
        )
        self.assertTrue(books["RP50"].select({"s1"}).empty)

    def test_same_signal_independent_inventory(self):
        rule = retention.rules(self.f)["R30"]
        a = rule.select({"s30": 100})
        b = rule.select({"s29": 100})
        self.assertIn("s30", a.index)
        self.assertNotIn("s30", b.index)
        self.assertIn("s29", b.index)
        pd.testing.assert_frame_equal(
            rule.select({}), growth.select(rule.ranked, [("GQ", 20)])
        )


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_growth.Replay.setUpClass()
        p = test_growth.Replay.p
        cls.p = dict(
            p,
            retention=True,
            focus=p["focus"].assign(
                DEDUCT_BASIC_EPS=1.0, MGJYXJJE=np.where(p["focus"].roe > 20, 1.0, -1.0)
            ),
        )
        cls.d = research.run(cls.p)

    def test_missing_eps_counts_and_idle_cash(self):
        p = self.p
        frame, _ = growth.rank(p, 300, research.scores(p, 300))
        frame["DEDUCT_BASIC_EPS"] = np.nan
        study = retention.Study()
        study.review(300, frame, "day", last=True)
        self.assertGreater(study.latest["candidates"], 0)
        self.assertEqual(study.latest["missingEPS"], len(frame))
        self.assertEqual(study.latest["qualified"], 0)
        self.assertEqual(study.preview["RP"].select({}).weight.sum(), 0)
        self.assertEqual(len(study.preview["GQ"].select({})), 20)

    def test_required_fields(self):
        with self.assertRaisesRegex(ValueError, "盈利质量"):
            research.run(dict(test_growth.Replay.p, retention=True))

    def test_ledger_reconciles(self):
        d = self.d
        for k in retention.LIMITS:
            entries = [r for r in d["retention"]["history"] if r["book"] == k]
            self.assertEqual(len(entries), 3)
            self.assertEqual(entries[0]["previous"], "")
            self.assertEqual(entries[0]["extra"], "")
            for i, r in enumerate(entries):
                self.assertEqual(r["signal"], d["dates"][20 * i])
                self.assertEqual(r["executed"], d["dates"][20 * i + 1])
                if i:
                    self.assertEqual(r["previous"], entries[i - 1]["actual"])
            self.assertAlmostEqual(
                sum(r["turnover"] for r in entries), d["stats"][k]["turnover"]
            )
            self.assertAlmostEqual(
                sum(r["fees"] for r in entries), d["stats"][k]["fees"]
            )
            self.assertIn(k, d["validation"]["full"]["metrics"])
            self.assertEqual([r["bps"] for r in d["stress"][k]], [0, 5, 10, 20])
            self.assertTrue(all("turnover" in r for r in d["stress"][k]))

    def test_zero_cost_replay_uses_actual_inventory(self):
        p = self.p
        study = retention.Study()
        for t in (300, 320, 340):
            f, _ = growth.rank(p, t, research.scores(p, t))
            study.review(t, f, "", last=False)
        for k in ("R30", "RP50"):
            got = research.stress(
                p,
                study.plans[k],
                300,
                research.CFG["backtest"]["start_cash"],
                0,
                capture=True,
            )
            np.testing.assert_allclose(got["nav"], self.d["paths"][k], atol=1e-7)

    def test_export_preview_and_menu(self):
        self.assertEqual(
            list(market.SCOPE)[52:56],
            ["retain", "retain500", "retain-cycle", "retain-test"],
        )
        d = dict(
            self.d,
            demo=True,
            source=dict(cache=False, excluded=[], stocks=60, days=361, rows=21660),
        )
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            research.write_report(d, out)
            self.assertIn("盈利质量与持仓保留", d["briefing"])
            history = pd.read_csv(out / "retention.csv")
            picks = pd.read_csv(out / "retention_latest.csv")
            self.assertEqual(len(history), 18)
            self.assertTrue((history.executed <= d["dates"][-1]).all())
            self.assertTrue(picks.signal.eq(d["dates"][-1]).all())
            self.assertTrue((picks.release < picks.signal).all())
            self.assertTrue(set(retention.LIMITS) == set(picks.book))


if __name__ == "__main__":
    unittest.main()
