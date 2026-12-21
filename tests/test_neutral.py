"""V5.1 factor timing, apportionment, market and replay regression."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import market
import neutral as n
import research
import test_growth


class Rules(unittest.TestCase):
    def test_signal_and_future_isolation(self):
        m = pd.Series([0.01] * 65)
        l = pd.Series([1.0] * 65)
        a = n.signal(m, l, 60)
        self.assertEqual(a[0], "偏小盘")
        self.assertAlmostEqual(a[1], 1.01**20 - 1)
        self.assertAlmostEqual(a[2], 1.01**60 - 1)
        m.iloc[61:] = -1
        l.iloc[61:] = 50
        self.assertEqual(a, n.signal(m, l, 60))
        self.assertEqual(n.signal(-m, l, 60)[0], "偏大盘")
        m.iloc[41:61] = -0.005
        self.assertEqual(n.signal(m, l, 60)[0], "均衡")
        self.assertEqual(n.signal(m * 0, l, 60)[0], "均衡")

    def test_small_groups_ties_and_missing_caps(self):
        f = pd.DataFrame(
            dict(
                industry=list("AAAAAABBBB"),
                cap=[2, 2, 1, 4, 5, np.nan, 1, 2, 3, 4],
                GQ=0.4,
            )
        )
        b = n.score(f, "偏大盘")
        s = n.score(f, "偏小盘")
        np.testing.assert_allclose(
            b.sizeRank, [0.375, 0.375, 0, 0.75, 1, 0.5, 0.5, 0.5, 0.5, 0.5]
        )
        np.testing.assert_allclose(s.score + b.score, 0.84)
        self.assertTrue(n.score(f, "均衡").score.eq(0.4).all())
        self.assertNotIn("score", f)

    def test_exact_remainder_and_name_order(self):
        q = n.quotas(dict.fromkeys("FEDCBA", 10))
        self.assertEqual(q, dict(A=4, B=4, C=3, D=3, E=3, F=3))
        self.assertEqual(n.quotas(dict(A=100, B=3)), dict(A=4, B=3))
        self.assertEqual(n.quotas({}), {})

    def test_capacity_and_deficit(self):
        for i in range(1, 31):
            counts = {str(k): 1 + (k * 7) % 15 for k in range(i)}
            q = n.quotas(counts)
            self.assertEqual(
                sum(q.values()), min(20, sum(min(4, c) for c in counts.values()))
            )
            self.assertTrue(all(0 <= q[k] <= min(4, c) for k, c in counts.items()))

    def test_retention_inside_quotas(self):
        frame = pd.DataFrame(dict(industry=[str(i % 10) for i in range(80)]))
        rule = n.Selection(
            frame, n.quotas(frame.industry.value_counts().to_dict()), 0.75
        )
        plan = rule.select({49: 100, 50: 100})
        self.assertEqual(len(plan), 20)
        self.assertIn(49, plan.index)
        self.assertNotIn(50, plan.index)
        self.assertTrue(plan.industry.value_counts().eq(2).all())
        self.assertTrue(plan.index.is_monotonic_increasing)
        self.assertAlmostEqual(plan.weight.sum(), 0.75)
        self.assertNotIn(49, rule.select({}).index)

    def test_distance_excludes_cash_and_handles_exited_industries(self):
        self.assertEqual(n.distance(dict(A=2, B=2), dict(B=100, C=100)), 0.5)
        self.assertEqual(n.distance(dict(A=2, B=2), dict(B=1, A=1)), 0.0)
        self.assertIsNone(n.distance(dict(A=1), {}))

    def test_complete_blocks_only(self):
        def blocks(days):
            series = pd.Series(
                1.001 ** np.arange(days + 1),
                index=pd.bdate_range("2020-01-01", periods=days + 1),
            )
            return n.windows(dict.fromkeys(n.ALL, series))

        self.assertFalse(blocks(377))
        self.assertEqual(len(blocks(378)), 1)
        rows = blocks(505)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["end"], rows[1]["start"])
        self.assertAlmostEqual(rows[1]["NX"], 1.001**126 - 1)

    def test_issuer_overlap_and_held_out_roster(self):
        def members(folder):
            return set(
                " ".join(
                    pd.read_csv(ROOT / "data" / folder / "members.csv").codes
                ).split()
            )

        roster = pd.read_csv(ROOT / "data/history1000/selection.csv")
        raw = set(
            roster.loc[roster.seen.eq(0) & roster.selected.eq(0), "code"].iloc[120:240]
        )
        test = members("history_next119")
        self.assertEqual(len(test), 119)
        self.assertEqual(raw - test, {"sz300114"})
        self.assertEqual(members("history_next120"), test | {"sz302132"})
        for folder in [
            "history",
            "history_long",
            "history500",
            "history1000",
            "history_new120",
        ]:
            self.assertTrue(members(folder).isdisjoint(test))

    def test_delisting_jump_is_narrowly_matched(self):
        days = pd.to_datetime(["2025-04-30", "2025-06-30"])
        bars = pd.DataFrame(
            {k: [0.86, 0.26] for k in market.PRICES}, index=days
        ).assign(volume=100)
        market.validate(bars, "sz300208", historical=True, days=2)
        for code, historical in [("sz300208", False), ("sz300207", True)]:
            with self.assertRaises(ValueError):
                market.validate(bars, code, historical=historical, days=2)
        with self.assertRaises(ValueError):
            market.validate(bars * 1.01, "sz300208", historical=True, days=2)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_growth.Replay.setUpClass()
        p = test_growth.Replay.p
        cls.p = dict(
            p,
            retention=True,
            regime_mix=True,
            neutral=True,
            shield=(1 + p["market"].fillna(0)).cumprod(),
            focus=p["focus"].assign(DEDUCT_BASIC_EPS=1.0, MGJYXJJE=1.0),
        )
        cls.d = research.run(cls.p)

    def test_required_fields(self):
        with self.assertRaisesRegex(ValueError, "市场状态"):
            research.run(dict(self.p, regime_mix=False))

    def test_orders_and_fees(self):
        d = self.d
        study = d["neutral"]
        self.assertEqual(study["latest"]["signal"], d["dates"][-1])
        self.assertEqual(len(study["history"]), 3)
        for k in n.ALL:
            orders = [r for r in study["orders"] if r["book"] == k]
            self.assertEqual([x["executed"] for x in orders], d["dates"][1::20])
            self.assertAlmostEqual(
                sum(x["turnover"] for x in orders), d["stats"][k]["turnover"]
            )
            self.assertAlmostEqual(
                sum(x["fees"] for x in orders), d["stats"][k]["fees"]
            )
            self.assertTrue(all(0 <= x["actual"] <= 1 for x in orders))
            self.assertEqual([x["bps"] for x in d["stress"][k]], [0, 5, 10, 20])
            self.assertIn(k, d["validation"]["full"]["metrics"])

    def test_exports_and_menu(self):
        self.assertEqual(
            list(market.SCOPE)[61:68],
            [
                "neutral",
                "neutral500",
                "neutral-cycle",
                "neutral-test",
                "neutral-new",
                "neutral-next",
                "neutral-all",
            ],
        )
        d = dict(
            self.d,
            demo=True,
            source=dict(cache=False, excluded=[], stocks=60, days=361, rows=21660),
        )
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            research.write_report(d, out)
            self.assertIn("风格与行业配额", d["briefing"])
            self.assertEqual(len(pd.read_csv(out / "neutral.csv")), 3)
            self.assertEqual(len(pd.read_csv(out / "neutral_orders.csv")), 18)
            self.assertFalse(pd.read_csv(out / "neutral_sectors.csv").empty)
            self.assertTrue(pd.read_csv(out / "neutral_windows.csv").empty)
            self.assertTrue(
                pd.read_csv(out / "neutral_latest.csv").signal.eq(d["dates"][-1]).all()
            )


if __name__ == "__main__":
    unittest.main()
