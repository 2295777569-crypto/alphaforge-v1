"""Regression and timing checks for V4.4."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dual
import learning as model
import market
import research


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n = 40
        cls.days = pd.bdate_range("2020-01-01", periods=322)
        ranks = np.arange(1, n + 1) / n
        cls.frame = pd.DataFrame(
            {k: ranks for k in model.RANKS}, index=[f"code{i}" for i in range(n)]
        )
        cls.frame[model.RANKS[0]] = ranks[::-1]
        cls.frame["Alpha"] = cls.frame.mean(axis=1)
        cls.frame["Beta"] = ranks[::-1]
        cls.frame["industry"] = [str(i % 10) for i in range(n)]
        cls.close = pd.DataFrame(
            (1 + ranks / 1000) ** np.arange(len(cls.days))[:, None],
            index=cls.days,
            columns=cls.frame.index,
        )
        cls.signals = {t: cls.frame for t in range(0, 321, 20)}
        cls.plans, cls.report = model.rolling(
            {"close": cls.close}, cls.signals, cls.frame
        )

    def test_exact_boundary_and_window(self):
        history = self.report["history"]
        self.assertFalse(history[6]["ready"])
        self.assertEqual(history[7]["batches"], 6)
        self.assertEqual(history[7]["asOf"], str(self.days[121].date()))
        self.assertEqual(history[-1]["batches"], 12)
        self.assertEqual(history[-1]["first"], str(self.days[60].date()))
        self.assertEqual(self.report["latest"]["asOf"], str(self.days[321].date()))
        self.assertEqual(self.report["summary"]["MG"]["n"], 9)
        self.assertAlmostEqual(self.report["summary"]["MG"]["mean"], 1)

    def test_top_eight_does_not_backfill_missing_outcomes(self):
        score = self.frame.Alpha
        outcome = self.close.iloc[21] / self.close.iloc[1] - 1
        expected = outcome.tail(8).mean() - outcome.mean()
        self.assertAlmostEqual(model.top_spread(score, outcome), expected)
        self.assertIsNone(model.top_spread(score, outcome.iloc[:-1]))
        self.assertIsNone(model.top_spread(score.iloc[:7], outcome))

    def test_no_future_in_plan(self):
        changed = self.close.copy()
        changed.iloc[161:] = changed.iloc[161:, ::-1].values
        plans, report = model.rolling({"close": changed}, self.signals, self.frame)
        self.assertEqual(report["history"][:9], self.report["history"][:9])
        self.assertNotEqual(report["history"][9], self.report["history"][9])
        for k in model.BOOKS:
            pd.testing.assert_frame_equal(plans[160][k], self.plans[160][k])

    def test_early_fallback(self):
        for k in model.BOOKS:
            base = dual.portfolio(self.frame, "C" if k == "MC" else "E", 0)
            pd.testing.assert_frame_equal(self.plans[120][k], base)

    def test_invalid_prices_and_flat_label(self):
        prices = self.close.copy()
        prices.iloc[21, :10] = [np.nan, 0, np.inf, -1, 0] * 2
        batch, y = model.mature(prices, 0, self.frame)
        self.assertEqual(batch.rows, 30)
        np.testing.assert_allclose(y, prices.iloc[21, 10:] / prices.iloc[1, 10:] - 1)
        prices.iloc[1, 10] = 0
        self.assertIsNone(model.mature(prices, 0, self.frame)[0])
        self.assertIsNone(model.mature(prices * 0 + 1, 0, self.frame)[0])

    def test_screening_recovery_and_missing(self):
        def screen(values):
            batches = [
                model.Batch(0, 21, 40, None, None, {model.FEATURES[0]: v})
                for v in values
            ]
            return model.screening(batches)[0]

        self.assertEqual(screen([-0.03] * 4 + [0, 0]), [model.FEATURES[0]])
        self.assertEqual(screen([-0.03] * 4 + [0, 0, 0]), [])
        self.assertEqual(screen([-0.2] * 5 + [None]), [])
        self.assertEqual(screen([-0.01] * 6), [])

    def test_refit_not_masking(self):
        row = self.report["latest"]
        bad = model.FEATURES[0]
        self.assertEqual(row["disabled"], [bad])
        self.assertLess(row["ML"][bad], 0)
        self.assertNotIn(bad, row["MG"])
        self.assertGreater(row["MG"][model.FEATURES[1]], row["ML"][model.FEATURES[1]])
        self.assertEqual(
            self.plans[160]["MG"].side.value_counts().to_dict(),
            {"Beta": 12, "Alpha": 8},
        )
        self.assertEqual((self.plans[160]["MC"].side == "Alpha").sum(), 20)

    def test_no_active_factors(self):
        batch, _ = model.mature(self.close, 0, self.frame)
        batch.ic = dict.fromkeys(model.FEATURES, -0.2)
        scores, row = model.decide(self.frame, [batch] * 6, self.days, 140)
        self.assertEqual(row["MG"], {})
        self.assertTrue(row["ML"])
        for k in ("FA", "MG"):
            pd.testing.assert_series_equal(scores[k], self.frame.Alpha)

    def test_equal_weight_across_dates(self):
        first, _ = model.mature(self.close, 0, self.frame)
        second, _ = model.mature(self.close, 20, self.frame.iloc[:30])
        x = model.features(self.frame)
        _, coef = model.fit(x, [first, second], model.FEATURES, self.frame.Alpha)
        a, b = x.values, x.values[:30]
        a, b = a - a.mean(0), b - b.mean(0)
        c = np.vstack([a / np.sqrt(80), b / np.sqrt(60), np.eye(8) * 0.1])
        y = np.r_[a[:, 1] / np.sqrt(80), b[:, 1] * 40 / 30 / np.sqrt(60), np.zeros(8)]
        np.testing.assert_allclose(
            list(coef.values()), np.linalg.lstsq(c, y, rcond=None)[0]
        )

    def test_market_options_and_export(self):
        self.assertEqual(
            list(market.SCOPE)[32:36],
            ["learn", "learn500", "learn-cycle", "learn-test"],
        )
        p = dual.prepare(dual.demo(days=481, count=60))
        p["learning"] = True
        d = research.run(p)
        for k in (*model.BOOKS, "C", "E"):
            self.assertEqual([s["bps"] for s in d["stress"][k]], [0, 5, 10, 20])
            self.assertIn(k, d["validation"]["full"]["metrics"])
        self.assertEqual(d["paths"]["MG"][:141], d["paths"]["E"][:141])
        self.assertEqual(d["paths"]["MC"][:141], d["paths"]["C"][:141])
        d.update(
            demo=True,
            source=dict(cache=False, excluded=[], stocks=60, days=481, rows=481 * 60),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            research.write_report(d, out)
            saved = json.loads((out / "results.json").read_text())
            self.assertIn("滚动学习", saved["briefing"])
            self.assertEqual(len(pd.read_csv(out / "learning.csv")), 72)
            self.assertEqual(len(pd.read_csv(out / "learning_ic.csv")), 1)
            self.assertEqual(len(pd.read_csv(out / "learning_latest.csv")), 20)


if __name__ == "__main__":
    unittest.main()
