import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backtest
import factors
from dual import demo, prepare, scores, portfolio
from research import run, execute
from validation import cache_history, periods


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = demo(381)
        cls.data["code"] = cls.data.code.str.replace("DEMO", "sh600")
        cls.p = prepare(cls.data)

    def test_ic_matches_original(self):
        forward = factors.forward_returns(self.p["close"], [10])[10]
        previous = backtest.build_ic_matrix(
            self.p["fac"], forward, self.p["ic"].columns
        )
        pd.testing.assert_frame_equal(previous, self.p["ic"])

    def test_periods(self):
        dates = pd.bdate_range("2024-01-01", periods=124)
        v = pd.Series(np.arange(1.0, 125.0), index=dates)
        rows = periods({"E": v})
        self.assertEqual([r["days"] for r in rows], [60, 60, 3])
        self.assertFalse(rows[-1]["complete"])
        self.assertAlmostEqual(np.prod([1 + r["returns"]["E"] for r in rows]), 124)

    def test_stress(self):
        result = run(self.p)
        for group in ("B", "E"):
            cases = result["stress"][group]
            self.assertEqual([c["bps"] for c in cases], [0, 5, 10, 20])
            self.assertAlmostEqual(
                cases[0]["total"], result["paths"][group][-1] - 1, places=6
            )
            self.assertGreater(cases[-1]["fees"], cases[0]["fees"])

    def test_extra_cost_both_sides(self):
        plan = portfolio(scores(self.p, 300), "E", 3).iloc[:1]
        code = plan.index[0]
        held = {}
        cash, paid, _ = execute(self.p, 301, plan, held, 1000000.0, 20)
        value = self.p["close"].iloc[301][code] * held[code]
        self.assertAlmostEqual(cash + paid + value, 1000000.0)
        self.assertGreaterEqual(paid, value * 0.002)
        end, cost, _ = execute(self.p, 302, plan.iloc[:0], held, cash, 20)
        self.assertFalse(held)
        self.assertAlmostEqual(
            cost,
            round((end + cost - cash) * 0.00075, 2) + (end + cost - cash) * 0.002,
            places=5,
        )

    def test_bad_ohlc(self):
        d = self.data.copy()
        d.loc[0, "low"] = 10000
        with self.assertRaisesRegex(ValueError, "最低价"):
            prepare(d)
        with self.assertRaisesRegex(ValueError, "缺列"):
            prepare(d.drop(columns=["high"]))

    def test_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "daily.pkl"):
                cache_history(folder)
            d = self.data.copy()
            d.drop(
                columns=["benchmark", "industry", "buyable", "sellable", "eligible"]
            ).to_pickle(folder / "daily.pkl")
            info = d[["code", "industry"]].drop_duplicates().iloc[1:].copy()
            info["code"] = info.code.str[-6:]
            info["limit_pct"] = 0.10
            info.to_pickle(folder / "stock_info.pkl")
            bench = d.groupby("date").benchmark.first()
            pd.to_pickle({"zz500": bench}, folder / "index.pkl")
            rows, n = cache_history(folder)
            self.assertEqual(n, 1)
            self.assertEqual(rows.code.nunique(), 79)
            self.assertTrue(rows.groupby("code").head(249).eligible.eq(0).all())
            self.assertEqual(prepare(rows)["close"].shape, (381, 79))
            pd.to_pickle({"zz500": bench.iloc[1:]}, folder / "index.pkl")
            with self.assertRaisesRegex(ValueError, "完整覆盖"):
                cache_history(folder)

    def test_missing_beta_score(self):
        f = scores(self.p, 300)
        f.loc[f.Alpha.idxmax(), "Beta"] = np.nan
        plan = portfolio(f, "E", 3)
        self.assertEqual(len(plan), 20)
        self.assertTrue(plan.index.is_unique)


if __name__ == "__main__":
    unittest.main()
