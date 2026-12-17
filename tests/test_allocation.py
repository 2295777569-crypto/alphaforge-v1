"""V4.0 causal weights, composition, independent evaluation and data checks."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import allocation as mix
import defense
import diagnostics
import dual
import history
import market
import research


class WeightTests(unittest.TestCase):
    def setUp(self):
        self.ic = pd.DataFrame(0.0, index=range(1, 16), columns=dual.ALPHA_FEATURES)

    def test_minimum_and_no_unfinished_batches(self):
        self.ic.iloc[:, 0] = 0.2
        self.assertEqual(mix.weights(self.ic, 5).nunique(), 1)
        w = mix.weights(self.ic, 6)
        self.assertAlmostEqual(w.iloc[0] / w.iloc[1], 1.5)
        self.ic.iloc[6:] = -1
        pd.testing.assert_series_equal(w, mix.weights(self.ic, 6))

    def test_recent_batches_and_direction(self):
        self.ic.iloc[-12:, 0] = 0.05
        self.ic.iloc[-12:, 1] = [0.05, -0.05] * 6
        self.ic.iloc[-12:, 2] = [-0.05, 0.05] * 6
        self.ic.iloc[:3, 3] = 1
        self.ic.iloc[-12:, 4] = np.nan
        w = mix.weights(self.ic, 15)
        self.assertGreater(w.iloc[0], w.iloc[2])
        self.assertGreater(w.iloc[2], w.iloc[3])
        self.assertGreater(w.iloc[3], w.iloc[1])
        self.assertEqual(w.iloc[3], w.iloc[4])
        self.assertAlmostEqual(w.sum(), 1.0)

    def test_style_tilts_do_not_mutate_base(self):
        base = mix.weights(self.ic, 15)
        small = mix.tilt(base, "小盘")
        big = mix.tilt(base, "大盘")
        self.assertGreater(small["残差20"], base["残差20"])
        self.assertGreater(big["弱市表现"], base["弱市表现"])
        self.assertAlmostEqual(big.sum(), 1)
        self.assertAlmostEqual(small.sum(), 1)
        pd.testing.assert_series_equal(base, mix.tilt(base, "分歧"))
        self.assertEqual(base.nunique(), 1)

    def test_missing_early_ic(self):
        w = mix.weights(self.ic.iloc[:0], 0)
        self.assertTrue(w.eq(0.125).all())


class AllocationTests(unittest.TestCase):
    def setUp(self):
        self.p = dual.prepare(dual.demo(days=341, count=60))
        p = self.p
        p["allocation"] = pd.Series(100.0, index=p["close"].index)
        self.frame = dual.scores(p, 300)
        self.base = pd.Series(0.125, index=dual.ALPHA_FEATURES)

    def test_modes_and_constraints(self):
        for votes, beta in enumerate([4, 4, 12, 16]):
            books, info = mix.plans(
                self.p, 300, self.frame, self.base, dict(votes=votes, signal="test")
            )
            self.assertEqual(info["beta"], beta)
            z = books["Z"]
            self.assertEqual(len(z), 20)
            self.assertEqual(z.side.eq("Beta").sum(), beta)
            self.assertTrue(z.index.is_unique)
            self.assertTrue(z.weight.le(0.05 + 1e-10).all())
            self.assertTrue(z.groupby("industry").weight.sum().le(0.2 + 1e-10).all())
            if votes == 2:
                pd.testing.assert_frame_equal(z, books["Y"])

    def test_invalid_count_and_cash(self):
        for bad in [(1, 1), (21, -1), (4.0, 16.0), (20,)]:
            with self.assertRaises(ValueError):
                dual.portfolio(self.frame, "H", 0, counts=bad)
        plan = dual.portfolio(self.frame.head(3), "H", 0, counts=(4, 16))
        self.assertLessEqual(plan.weight.sum(), 0.15 + 1e-10)

    def test_beta_override_does_not_refit(self):
        fixed = dual.beta_weights(self.p, 300)
        with patch.object(dual.backtest, "ic_weights", side_effect=AssertionError):
            frame = dual.scores(self.p, 300, fixed_beta=fixed)
        pd.testing.assert_frame_equal(frame, self.frame)

    def test_original_nav_and_exports(self):
        p = self.p
        large = p.pop("allocation")
        old = research.run(p)
        self.assertNotIn("allocation", old)
        p["allocation"] = large
        new = research.run(p)
        for key, path in old["paths"].items():
            self.assertEqual(path, new["paths"][key])
        self.assertEqual(len(new["allocation"]["history"]), 2)
        for k in "HXYZ":
            self.assertIn(k, new["validation"]["full"]["metrics"])
            self.assertEqual(len(new["stress"][k]), 4)
        self.assertEqual(new["paths"]["X"], new["paths"]["H"])


class FrozenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = dual.prepare(dual.demo(days=601, count=60))
        p["allocation"] = pd.Series(100.0, index=p["close"].index)
        cls.states = defense.environments(p, 300)
        cls.signals = {t: dual.scores(p, t) for t in range(300, 600, 20)}
        cls.ic = diagnostics.matured_ic(p["close"], cls.signals)
        cls.p = p

    def test_cutoff_and_future_ic_isolation(self):
        args = self.signals, self.ic, self.states, 300
        start, books, meta = mix.frozen_plans(self.p, *args)
        dates = self.p["close"].index
        self.assertEqual(meta["cutoff"], str(dates[552].date()))
        self.assertEqual(start, 560)
        self.assertEqual(meta["days"], 40)
        ic = self.ic.copy()
        ic.loc[ic.index > 552] = 1
        p = dict(self.p, ic=self.p["ic"].copy())
        p["ic"].iloc[542:] = -1
        _, again, info = mix.frozen_plans(p, self.signals, ic, self.states, 300)
        self.assertEqual(meta, info)
        for k in "HXYZ":
            self.assertEqual(list(books[k]), [560, 580])
            for t, frame in books[k].items():
                pd.testing.assert_frame_equal(frame, again[k][t])

    def test_short_history_rejected(self):
        with self.assertRaisesRegex(ValueError, "冻结"):
            mix.frozen_plans(
                self.p, {300: self.signals[300]}, self.ic, self.states, 300
            )

    def test_cash_start_report_and_export(self):
        r = research.run(dict(self.p, external_test=True))
        f = r["allocation"]["frozen"]
        for k, v in f["paths"].items():
            self.assertEqual(len(v), 41)
            self.assertEqual(v[0], 1.0)
            self.assertAlmostEqual(v[-1] - 1, f["stress"][k][0]["total"])
        r["demo"] = True
        r["source"] = dict(cache=False, excluded=0, stocks=60, days=601, rows=60 * 601)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            research.write_report(r, out)
            self.assertEqual(len(pd.read_csv(out / "allocation.csv")), 15)
            self.assertEqual(len(pd.read_csv(out / "frozen.csv")), 16)
            self.assertEqual(len(pd.read_csv(out / "frozen_nav.csv")), 41)
            self.assertIn("冻结检验", r["briefing"])
            json.loads((out / "results.json").read_text(encoding="utf8"))


class PoolTests(unittest.TestCase):
    def test_pool_reconstruction_and_exclusion(self):
        folder = history.BUILTIN.with_name("history1000")
        data = pd.read_csv(folder / "selection.csv")
        self.assertEqual(data.code.nunique(), 1000)
        self.assertEqual(data["rank"].tolist(), list(range(1, 1001)))
        self.assertEqual(data.seen.sum(), 132)
        keep = set(data.loc[data.seen == 0].code.head(300))
        self.assertEqual(set(data.loc[data.selected == 1].code), keep)
        members, _, _, _ = history.timeline(
            folder, pd.bdate_range("2022-07-29", "2026-12-14")
        )
        self.assertEqual(set(members.columns), keep)
        for name in ("history", "history500", "history_long"):
            old = pd.read_csv(folder.parent / name / "members.csv")
            self.assertFalse(keep.intersection(" ".join(old.codes).split()))

    def test_delisting_day_cannot_buy(self):
        dates = pd.to_datetime(["2025-11-25", "2025-12-30"])
        a = pd.DataFrame({k: [3.02, 1.23] for k in market.FIELDS}, index=dates)
        a.index.name = "date"
        market.validate(a, "sz300379", partial=True, historical=True)
        daily, _ = market.align(a, a.close, "sz300379", "计算机", True)
        self.assertTrue(daily.sellable.iloc[-1])
        self.assertFalse(daily.buyable.iloc[-1])
        a.iloc[-1] = 1.20
        with self.assertRaises(ValueError):
            market.validate(a, "sz300379", partial=True, historical=True)


if __name__ == "__main__":
    unittest.main()
