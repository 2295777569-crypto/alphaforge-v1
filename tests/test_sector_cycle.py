"""Offline checks for V4.2 signal timing, ranking and exposure."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import defense
import outlook
import research
import sector_cycle as cycle
from test_blend import prepare_blend


class Regimes(unittest.TestCase):
    def setUp(self):
        self.mid = pd.Series([100.0] * 200 + [80.0] * 15).pct_change()
        self.large = pd.Series([100.0] * 200 + [80.0] * 9 + [120.0] * 6)

    def test_confirmation_and_recovery(self):
        state = cycle.regimes(self.mid, self.large)
        self.assertFalse(state.guard.iloc[:204].any())
        self.assertTrue(state.guard.iloc[204:213].all())
        self.assertFalse(state.guard.iloc[213:].any())
        self.large.iloc[203] = 120.0
        self.assertFalse(cycle.regimes(self.mid, self.large).guard.iloc[204])

    def test_no_future_leak_or_signal_on_flat_prices(self):
        before = cycle.regimes(self.mid, self.large)
        self.mid.iloc[208:] = 1.0
        after = cycle.regimes(self.mid, self.large)
        pd.testing.assert_frame_equal(before.iloc[:208], after.iloc[:208])
        self.assertFalse(cycle.regimes(self.mid * 0, self.large).guard.any())

    def test_invalid_series(self):
        for bad in (
            self.large.iloc[:-1],
            self.large.mask(self.large.index == 201),
            self.large * 0,
        ):
            with self.assertRaises(ValueError):
                cycle.regimes(self.mid, bad)

    def test_defense_only_for_guarded_books(self):
        states = {
            0: dict(guard=True, votes=1, breadth=0.4),
            1: dict(guard=False, votes=1, breadth=0.4),
        }
        for book in cycle.BOOKS:
            ctl = defense.Controller(book, states)
            ctl.actual = 0.5
            s = ctl.signal(0, [1.0], False)
            self.assertAlmostEqual(s["budget"], 0.1 if book in ["DR", "GD"] else 0.58)
            self.assertEqual(s["action"], "减仓" if book in ["DR", "GD"] else "维持")
            ctl.actual = 0.1
            self.assertEqual(ctl.signal(1, [1.0], False)["action"], "维持")


class SectorSignals(unittest.TestCase):
    def test_skip_week_and_require_five_peers(self):
        prices = pd.DataFrame(100.0, index=range(126), columns=range(14))
        groups = pd.Series(list("aaaaabbbbbcccc"))
        prices.iloc[-6, :5] = 110.0
        prices.iloc[-6, 5:] = 90.0
        ranks = cycle.industries(prices, groups)
        self.assertEqual(ranks.index.tolist(), ["a", "b"])
        self.assertEqual(ranks.strength.tolist(), [1.0, 0.0])
        prices.iloc[-5:, :5] = 1.0
        pd.testing.assert_frame_equal(ranks, cycle.industries(prices, groups))
        self.assertEqual(
            cycle.industries(prices.iloc[:, :5], groups).strength.iloc[0], 0.5
        )
        self.assertTrue(cycle.industries(prices.iloc[:, :4], groups).empty)

    def test_preference_requires_confirmation_and_sample(self):
        size = pd.Series([1 / 3] * 10 + [2 / 3] * 10)
        gains = pd.Series([0.2] * 10 + [0.1] * 10)
        self.assertEqual(cycle.preference("小盘", size, gains)[0], "小盘")
        self.assertEqual(cycle.preference("大盘", size, gains)[0], "中性")
        self.assertEqual(cycle.preference("大盘", size, -gains)[0], "大盘")
        self.assertEqual(cycle.preference("分歧", size, gains)[0], "中性")
        self.assertEqual(
            cycle.preference("小盘", size, gains.iloc[:-1]), ("中性", None)
        )

    def test_style_lag_and_immutable_ranking(self):
        dates = pd.bdate_range("2022-01-03", periods=130)
        prices = pd.DataFrame(100.0, index=dates, columns=range(40))
        prices.iloc[-6:, :20] = 120.0
        cap = pd.DataFrame(
            dict(code=prices.columns, asof=dates[123], cap=np.arange(1, 41))
        )
        p = dict(
            close=prices,
            volume=prices.copy(),
            market=pd.Series(0.001, index=dates),
            style=(
                pd.concat([cap, cap.assign(asof=dates[125], cap=-cap.cap)]),
                pd.Series(100.0, index=dates),
            ),
        )
        base = outlook.Buffered(
            pd.DataFrame(dict(S=0.5, industry="a"), index=prices.columns)
        )
        books, info, _ = cycle.plans(p, 125, base)
        self.assertIs(books["GD"], base)
        self.assertIs(books["SZ"], books["DR"])
        self.assertEqual(info["preference"], "小盘")
        self.assertTrue(books["SR"].ranked.S.eq(0.5).all())
        self.assertAlmostEqual(books["SZ"].ranked.S.loc[0], 0.55)
        self.assertTrue(base.ranked.S.eq(0.5).all())
        prices.iloc[126:] = 1.0
        p["volume"].iloc[10, 0] = 0.0
        later, updated, _ = cycle.plans(p, 125, base)
        self.assertEqual(updated["valid"], 39)
        pd.testing.assert_frame_equal(later["SZ"].ranked, books["SZ"].ranked)


class Integration(unittest.TestCase):
    def test_replay_and_exports(self):
        p = prepare_blend()
        p["blend"] = True
        original = research.run(p)
        p["sector_rotation"] = True
        r = research.run(p)
        for key, path in original["paths"].items():
            self.assertEqual(path, r["paths"][key])
        for k in cycle.BOOKS:
            self.assertIn(k, r["validation"]["full"]["metrics"])
            self.assertEqual([v["bps"] for v in r["stress"][k]], [0, 5, 10, 20])
        self.assertEqual(r["sectorCycle"]["guardDays"], 0)
        self.assertIsNone(r["sectorCycle"]["guardReturns"]["GD"])
        self.assertEqual(r["paths"]["DR"], r["paths"]["SZ"])
        self.assertEqual(r["paths"]["GD"], r["paths"]["QF"])
        r["demo"] = True
        r["source"] = dict(cache=False, excluded=0, stocks=60, days=341, rows=60 * 341)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            research.write_report(r, out)
            self.assertEqual(len(pd.read_csv(out / "rotation_history.csv")), 2)
            self.assertEqual(len(pd.read_csv(out / "rotation_picks.csv")), 30)
            self.assertEqual(len(pd.read_csv(out / "defense.csv")), 11 * 40)
            self.assertTrue((out / "rotation_sectors.csv").exists())
            self.assertIn("双指数防御", r["briefing"])


if __name__ == "__main__":
    unittest.main()
