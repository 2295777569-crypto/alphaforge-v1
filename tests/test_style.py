"""V3.7 regression tests for size, relative strength and delayed stop execution."""

from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from costs import fee_of
import dual
import quality
import quality_data as qd
import research
import style
import market_sources as sources


class SizeTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2022-05-05", periods=70)
        self.frame = pd.DataFrame(
            dict(industry=[str(i % 6) for i in range(40)], L=0.5),
            index=[str(i) for i in range(40)],
        )
        self.sizes = pd.DataFrame(
            dict(code=self.frame.index, asof=self.dates[58], cap=np.arange(1.0, 41.0))
        )
        self.index = pd.Series(100.0, index=self.dates)
        self.p = dict(
            style=(self.sizes, self.index),
            market=pd.Series(0.001, index=self.dates),
            close=self.index.to_frame(),
        )

    def test_size_and_regime(self):
        books, info = style.tilt(self.p, 60, self.frame)
        self.assertEqual(info["mode"], "小盘")
        self.assertEqual(books["N"].index[0], "0")
        pd.testing.assert_frame_equal(books["N"], books["O"])
        self.p["market"] *= -1
        books, info = style.tilt(self.p, 60, self.frame)
        self.assertEqual(info["mode"], "大盘")
        self.assertEqual(books["O"].index[0], "39")
        self.assertEqual(books["N"].index[0], "0")
        self.assertTrue(books["O"].weight.le(0.05 + 1e-10).all())
        self.assertTrue(
            books["O"].groupby("industry").weight.sum().le(0.2 + 1e-10).all()
        )
        self.assertIs(books["P"], books["O"])

    def test_disagreement_and_ties(self):
        self.p["market"].iloc[41:61] = -0.001
        for m in (self.p["market"], self.p["market"] * 0):
            books, info = style.tilt(dict(self.p, market=m), 60, self.frame)
            self.assertEqual(info["mode"], "分歧")
            np.testing.assert_allclose(books["O"].O, 0.5)

    def test_future_caps_and_index_cannot_change_plan(self):
        before, info = style.tilt(self.p, 60, self.frame)
        self.index.iloc[61:] = 1e7
        newer = self.sizes.assign(asof=self.dates[59], cap=100 - self.sizes.cap)
        self.p["style"] = pd.concat([newer, self.sizes]), self.index
        after, latest = style.tilt(self.p, 60, self.frame)
        self.assertEqual(info, latest)
        pd.testing.assert_frame_equal(before["N"], after["N"])
        with self.assertRaisesRegex(ValueError, "日期|交易日"):
            style.regime(self.p["market"], self.index.iloc[1:], 60)

    def test_coverage_and_neutral_missing_size(self):
        self.sizes.loc[:3, "cap"] = np.nan
        self.frame.loc["1", "L"] = 1.0
        plan, info = style.tilt(self.p, 60, self.frame)
        self.assertEqual(info["coverage"], 0.90)
        self.assertEqual(plan["N"].loc["1", "small"], 0.5)
        self.sizes.loc[4, "cap"] = np.nan
        with self.assertRaisesRegex(ValueError, "市值覆盖"):
            style.tilt(self.p, 60, self.frame)

    def test_size_data_requires_correct_date_and_symbol(self):
        day = "2025-03-20"
        row = dict(
            SECURITY_CODE="600001",
            SECUCODE="600001.SH",
            TRADE_DATE=day,
            NOTLIMITED_MARKETCAP_A=10e9,
        )
        for bad in [
            dict(row, TRADE_DATE="2025-03-21"),
            dict(row, SECUCODE="600001.SZ"),
            dict(row, NOTLIMITED_MARKETCAP_A=-1),
            dict(row, NOTLIMITED_MARKETCAP_A=float("inf")),
        ]:
            with self.assertRaises(ValueError):
                qd.normalize(qd.CAP, day, ["sh600001"], [bad])
        self.assertEqual(
            qd.normalize(qd.CAP, day, ["sh600001"], [row]).cap.item(), 10e9
        )

    def test_large_index_is_not_stock_adjusted(self):
        sample = [dict(day="2024-01-05", open=10, high=10, low=10, close=10, volume=10)]
        with patch.object(sources, "get", return_value=json.dumps(sample)) as fetch:
            data = sources.sina("sh000300", pd.Timestamp("2024-01-05"), 1)
            self.assertEqual(data.close.item(), 10)
            self.assertEqual(fetch.call_count, 1)


class StopTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2024-05-10", periods=6)
        px = pd.DataFrame(
            dict(a=[10.0, 12.0, 10.8, 10.0, 9.0, 8.0], b=20.0), index=self.dates
        )
        self.p = dict(
            close=px,
            sellable=px > 0,
            buyable=px > 0,
            volume=px * 100,
            industry=px.astype(str),
        )
        self.stops = style.Stops(px * 0 + 0.1)
        self.held = {"a": 100}
        self.plan = pd.DataFrame({"weight": [0.05]}, index=["a"])

    def trigger(self):
        for i in range(3):
            self.assertEqual(
                research.stop_day(self.p, i, None, self.held, 20000, self.stops)[0],
                20000,
            )
        self.assertEqual(self.held, {"a": 100})
        self.assertEqual(len(self.stops.events), 1)
        self.assertEqual(self.stops.events[0]["peak"], 12)
        self.assertIsNone(self.stops.events[0]["executed"])

    def test_delayed_sale_and_no_same_day_rebuy(self):
        self.trigger()
        cash, fees, turn = research.stop_day(
            self.p, 3, self.plan, self.held, 20000, self.stops, 10
        )
        self.assertEqual(self.held, {})
        self.assertAlmostEqual(fees, fee_of(1000, "sell") + 1)
        self.assertAlmostEqual(cash, 21000 - fees)
        self.assertAlmostEqual(turn, 500 / 21000)
        self.assertEqual(self.stops.events[0]["price"], 10)
        research.stop_day(self.p, 4, self.plan, self.held, cash, self.stops)
        self.assertEqual(self.held, {"a": 100})
        self.assertEqual(self.stops.peaks["a"], 9)

    def test_blocked_sale_retries_and_is_charged_once(self):
        self.trigger()
        self.p["sellable"].loc[self.dates[3:5], "a"] = False
        self.p["volume"].loc[self.dates[3], "a"] = 0
        for i in (3, 4):
            self.assertEqual(
                research.stop_day(self.p, i, self.plan, self.held, 20000, self.stops),
                (20000, 0, 0),
            )
            self.assertEqual(self.held, {"a": 100})
        cash, fees, _ = research.stop_day(self.p, 5, None, self.held, 20000, self.stops)
        self.assertEqual(self.held, {})
        self.assertEqual(self.stops.events[0]["delays"], 2)
        self.assertAlmostEqual(cash, 20800 - fees)

    def test_suspended_quote_cannot_trigger(self):
        self.p["volume"].loc[self.dates[2], "a"] = 0
        for i in range(3):
            self.stops.observe(self.p, i, self.held)
        self.assertEqual(self.stops.peaks["a"], 12)
        self.assertFalse(self.stops.pending)

    def test_cash_settlement_cancels_pending_stop(self):
        self.trigger()
        self.p["settlements"] = {self.dates[3]: ["a"]}
        cash = research.settle(self.p, 3, self.held, 20000)
        self.assertEqual(
            research.stop_day(self.p, 3, None, self.held, cash, self.stops),
            (21000, 0, 0),
        )
        self.assertEqual(self.stops.events[0]["status"], "已结算")

    def test_conversion_preserves_existing_successor_shares(self):
        self.trigger()
        self.held["b"] = 200
        self.p["swaps"] = {self.dates[3]: [("a", "b", 0.521)]}
        cash = research.settle(self.p, 3, self.held, 20000)
        cash, fees, _ = research.stop_day(self.p, 3, None, self.held, cash, self.stops)
        self.assertEqual(self.held, {"b": 200})
        self.assertAlmostEqual(cash, 21040 - fees)
        self.assertEqual(self.stops.events[0]["sellCode"], "b")

    def test_trailing_volatility_bounds(self):
        r = pd.DataFrame(
            dict(
                low=np.zeros(22),
                high=np.tile([0.12, -0.12], 11),
                mid=np.tile([0.02, -0.02], 11),
            )
        )
        bands = style.thresholds(r)
        self.assertTrue(bands.iloc[:19].isna().all().all())
        self.assertAlmostEqual(bands.low.iloc[-1], 0.08)
        self.assertAlmostEqual(bands.high.iloc[-1], 0.20)
        self.assertAlmostEqual(
            bands.mid.iloc[-1], 1.5 * np.sqrt(20) * r.mid.iloc[-20:].std()
        )

    def test_stress_replays_its_own_stops(self):
        p = self.p
        plan = {0: self.plan}
        free = research.stress(p, plan, 0, 50000, 0)
        protected = research.stress(p, plan, 0, 50000, 0, self.stops.bands)
        self.assertGreater(protected["total"], free["total"])
        self.assertGreater(protected["fees"], free["fees"])
        self.assertLess(
            research.stress(p, plan, 0, 50000, 20, self.stops.bands)["total"],
            protected["total"],
        )


class ReportTests(unittest.TestCase):
    def test_style_is_opt_in_and_preserves_original_paths(self):
        p = dual.prepare(dual.demo(days=361, count=60))
        dates = p["close"].index
        codes = p["close"].columns
        nums = np.arange(len(codes))
        fin = pd.DataFrame(
            dict(
                code=codes,
                asof=dates[300] - pd.DateOffset(days=450),
                release=dates[299],
                YSTZ=nums,
                SJLTZ=nums,
                roe=nums,
            )
        )
        flows = pd.concat(
            [
                pd.DataFrame(dict(code=codes, asof=dates[t - 2], flow=nums / 100))
                for t in quality.signal_positions(dates, 20)
            ]
        )
        p["quality"] = (fin, flows)
        base = research.run(p)
        self.assertNotIn("style", base)
        p["style"] = flows.assign(cap=1 + flows.flow), pd.Series(100.0, index=dates)
        r = research.run(p)
        for k, path in base["paths"].items():
            self.assertEqual(r["paths"][k], path)
        for k in "NOPQ":
            self.assertIn(k, r["validation"]["full"]["metrics"])
            self.assertEqual(len(r["stress"][k]), 4)
        self.assertEqual(len(r["style"]["history"]), 3)
        self.assertEqual(r["style"]["latest"]["capDay"], str(dates[-3].date()))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            r.update(demo=True, source=dict(stocks=60, days=361, rows=21660))
            research.write_report(r, out)
            self.assertTrue((out / "stops.csv").exists())
            self.assertEqual(len(pd.read_csv(out / "style.csv")), 3)
            self.assertIn("市值风格", r["briefing"])


if __name__ == "__main__":
    unittest.main()
