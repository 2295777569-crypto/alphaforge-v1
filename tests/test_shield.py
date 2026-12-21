"""V4.7 causal volatility, off-cycle risk reduction and replay checks."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import market
import research
import shield
import test_growth


class Risk(unittest.TestCase):
    def test_estimate_uses_full_portfolio_and_cash(self):
        a = np.linspace(-0.03, 0.03, 60)
        returns = pd.DataFrame(dict(a=a, b=-a, c=np.nan))
        plan = pd.DataFrame(dict(weight=[0.05, 0.03]), index=["b", "a"])
        self.assertAlmostEqual(
            shield.estimate(returns, plan), float(a.std(ddof=1) * 0.02 * np.sqrt(252))
        )
        self.assertIsNone(shield.estimate(returns.iloc[:-1], plan))
        returns.loc[0, "b"] = np.nan
        self.assertIsNone(shield.estimate(returns, plan))
        self.assertEqual(shield.estimate(returns, plan.iloc[:0]), 0.0)

    def test_caps_and_no_leverage(self):
        self.assertEqual(shield.budgets(0, False)["QV"], 1.0)
        self.assertEqual(shield.budgets(None, False)["QV"], 0.5)
        self.assertEqual(shield.budgets(0.3, False)["QS"], 0.5)
        self.assertEqual(shield.budgets(0.3, True)["QS"], 0.1)
        self.assertAlmostEqual(shield.budgets(3, True)["QA"], 0.05)
        self.assertEqual(shield.budgets(None, True)["QH"], 0.5)

    def test_recovery_clock_includes_unfinished_periods(self):
        self.assertEqual(
            shield.underwater(np.array([1.0, 0.8, 0.9, 1.0, 0.9, 0.8, 0.7])), 3
        )
        self.assertEqual(shield.underwater(np.array([1.0, 1.0, 1.1])), 0)
        self.assertEqual(shield.underwater(np.array([1.0, 0.95, 1.0, 0.98])), 1)

    def test_no_future_and_regular_signal_priority(self):
        dates = pd.bdate_range("2020-01-01", periods=350)
        p = dict(
            close=pd.DataFrame(index=dates),
            ret=pd.DataFrame(dict(a=np.linspace(-0.02, 0.02, len(dates))), index=dates),
            market=pd.Series(-0.001, index=dates),
            shield=pd.Series(np.linspace(15, 10, len(dates)), index=dates),
        )
        plan = pd.DataFrame(dict(weight=[0.05]), index=["a"])
        one = shield.Study(p, 300)
        one.review(300, plan)
        one.schedule()
        self.assertAlmostEqual(one.plans["QA"][300].at["a", "weight"], 0.005)
        self.assertIs(one.plans["QA"][301], shield.CHECK_TRIM)
        self.assertNotIn(349, one.plans["QA"])
        p["ret"].iloc[301:] = 0.99
        p["market"].iloc[301:] = 0.1
        p["shield"].iloc[301:] = 1000
        other = shield.Study(p, 300)
        other.review(300, plan)
        self.assertEqual(one.history, other.history)
        pd.testing.assert_frame_equal(one.plans["QA"][300], other.plans["QA"][300])

    def test_trigger(self):
        self.assertFalse(shield.should_trim(None, 1.0))
        self.assertFalse(shield.should_trim(shield.CHECK_TRIM, 0.12))
        self.assertTrue(shield.should_trim(shield.CHECK_TRIM, 0.121))


class Execution(unittest.TestCase):
    def setUp(self):
        prices = pd.DataFrame(
            10.0, index=pd.bdate_range("2020-01-01", periods=5), columns=list("abcd")
        )
        self.p = dict(
            close=prices,
            industry=prices.copy(),
            sellable=prices.gt(0),
            buyable=prices.gt(0),
        )
        self.plan = pd.DataFrame(dict(weight=[0.05] * 4), index=prices.columns)

    def test_price_drop_cancels_trim(self):
        held = {"a": 1000}
        self.p["close"].loc[:, "a"] = 5
        self.assertEqual(
            research.reduce_exposure(self.p, 2, held, 50000), (50000, 0.0, 0.0)
        )
        self.assertEqual(held, {"a": 1000})

    def test_suspended_stock_cannot_be_sold(self):
        held = {"a": 1000, "b": 1000}
        self.p["sellable"].loc[:, "a"] = False
        cash, fees, turn = research.reduce_exposure(self.p, 2, held, 80000)
        self.assertEqual(held, {"a": 1000, "b": 500})
        self.assertAlmostEqual(cash + fees, 85000)
        self.assertAlmostEqual(turn, 0.025)

    def test_stress_retries_after_lock_and_never_rebuys(self):
        self.p["sellable"].iloc[2] = False
        plans = {0: self.plan, 2: shield.CHECK_TRIM, 3: shield.CHECK_TRIM}
        first = research.stress(self.p, plans, 0, 1000000, 0, track_turnover=True)
        plans[1] = shield.CHECK_TRIM
        retry = research.stress(self.p, plans, 0, 1000000, 0, track_turnover=True)
        self.assertEqual(first, retry)
        self.assertGreater(first["turnover"], 0.1)
        costly = research.stress(self.p, plans, 0, 1000000, 20, track_turnover=True)
        self.assertGreater(costly["fees"], first["fees"])
        self.assertLess(costly["total"], first["total"])


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_growth.Replay.setUpClass()
        p = test_growth.Replay.p
        cls.p = dict(p, shield=(1 + p["market"].fillna(0)).cumprod())
        cls.result = research.run(cls.p)

    def test_metrics_and_labels(self):
        d = self.result
        x = d["shield"]
        self.assertEqual(len(x["history"]), 3)
        self.assertEqual(x["latest"]["action"], "定期调仓")
        self.assertEqual(x["latest"]["signal"], d["dates"][-1])
        for k in shield.ALL:
            self.assertIn(k, d["validation"]["full"]["metrics"])
            self.assertEqual([r["bps"] for r in d["stress"][k]], [0, 5, 10, 20])
            self.assertEqual(len(x["actual"][k]), 60)
            self.assertAlmostEqual(x["stats"][k]["average"], np.mean(x["actual"][k]))
            self.assertAlmostEqual(
                x["stats"][k]["realized"],
                pd.Series(d["paths"][k]).pct_change().std() * np.sqrt(252),
                places=5,
            )
        self.assertTrue(all(0 <= v["QS"] <= v["QV"] <= 1 for v in x["history"]))

    def test_export(self):
        self.assertEqual(
            list(market.SCOPE)[44:48],
            ["shield", "shield500", "shield-cycle", "shield-test"],
        )
        d = dict(
            self.result,
            demo=True,
            source=dict(cache=False, excluded=[], stocks=60, days=361, rows=21660),
        )
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            research.write_report(d, out)
            self.assertIn(
                "质量成长防御",
                json.loads((out / "results.json").read_text())["briefing"],
            )
            for file, n in [
                ("shield", 3),
                ("shield_daily", 60),
                ("shield_trims", len(d["shield"]["trims"])),
            ]:
                self.assertEqual(len(pd.read_csv(out / (file + ".csv"))), n)


if __name__ == "__main__":
    unittest.main()
