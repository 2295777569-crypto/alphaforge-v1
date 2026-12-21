"""V4.8 point-in-time scoring, forward diagnostics and end-to-end replay."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dual
import flow
import market
import research
import test_growth


class Signals(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2023-01-01", periods=42)
        self.f = pd.DataFrame(dict(industry=list("AAAAABBBBBCCCC"), GQ=0.5))
        self.p = {
            k: pd.DataFrame(v, index=dates, columns=self.f.index)
            for k, v in dict(high=3.0, low=1.0, close=2.0, volume=1.0).items()
        }
        self.p["close"].iloc[:, :5] = 3
        self.p["close"].iloc[:, 5:10] = 1

    def test_weighting_and_flat_day(self):
        self.p["volume"].iloc[19, 0] = 10
        self.p["close"].iloc[19, 0] = 1
        self.p["high"].iloc[18, 0] = self.p["low"].iloc[18, 0] = 3
        r = flow.rank(self.p, 19, self.f)
        self.assertAlmostEqual(r.at[0, "location"], 17 / 20)
        self.assertAlmostEqual(r.at[0, "cmf"], 8 / 29)
        self.assertTrue(r.cmf.between(-1, 1).all())

    def test_sector_minimum_and_composite(self):
        r = flow.rank(self.p, 19, self.f)
        self.assertEqual(list(r.breadth[:10]), [1] * 5 + [0] * 5)
        self.assertTrue(r.breadth[10:].isna().all())
        np.testing.assert_allclose(r.PI, [0.6] * 5 + [0.4] * 5 + [0.5] * 4)
        np.testing.assert_allclose(r.PM, (r.PV + r.PI) / 2)

    def test_suspension_and_bad_data(self):
        self.p["volume"].iloc[0, 0] = 0
        self.p["low"].iloc[3, 5] = np.nan
        self.p["high"].iloc[4, 10] = np.inf
        r = flow.rank(self.p, 19, self.f)
        self.assertTrue(r.breadth.isna().all())
        for i in [0, 5, 10]:
            self.assertTrue(pd.isna(r.at[i, "cmf"]))
            np.testing.assert_allclose(r.loc[i, list(flow.BOOKS)].astype(float), 0.5)

    def test_ties_and_empty_pool(self):
        self.p["close"].iloc[:, :] = 2
        r = flow.rank(self.p, 19, self.f)
        np.testing.assert_allclose(r[list(flow.BOOKS)], 0.5)
        self.assertTrue(flow.rank(self.p, 19, self.f.iloc[:0]).empty)

    def test_no_future_or_day_minus_twenty(self):
        expected = flow.rank(self.p, 20, self.f)
        for frame in self.p.values():
            frame.iloc[0] = 0
            frame.iloc[21:] = 0
        pd.testing.assert_frame_equal(flow.rank(self.p, 20, self.f), expected)
        with self.assertRaises(ValueError):
            flow.rank(self.p, 18, self.f)

    def test_missing_inputs(self):
        with self.assertRaisesRegex(ValueError, "最高最低"):
            research.run(dict(dual.prepare(dual.demo(days=361, count=60)), flow=True))


class Diagnostics(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2023-01-01", periods=42)
        close = pd.DataFrame(1.0, index=dates, columns=range(21))
        self.f = pd.DataFrame(
            dict(cmf=np.arange(21), location=-np.arange(21), breadth=0.5)
        )
        close.iloc[19] = close.iloc[39] = np.arange(21, 0, -1)
        close.iloc[20] = np.arange(1, 22)
        close.iloc[40] = np.arange(1, 22) ** 2
        self.p = dict(close=close, volume=close * 10)

    def test_execution_closes_and_constant_signal(self):
        d = flow.diagnose(self.p, 19, self.f)
        self.assertEqual(d["start"], str(self.p["close"].index[20].date()))
        self.assertEqual(d["end"], str(self.p["close"].index[40].date()))
        self.assertAlmostEqual(d["cmf"], 1)
        self.assertAlmostEqual(d["location"], -1)
        self.assertIsNone(d["breadth"])
        self.assertIsNone(flow.diagnose(self.p, 21, self.f))

    def test_exclude_untraded_endpoints_and_minimum_size(self):
        self.p["volume"].iloc[20, 0] = 0
        self.assertAlmostEqual(flow.diagnose(self.p, 19, self.f)["cmf"], 1)
        self.p["volume"].iloc[40, 1] = 0
        d = flow.diagnose(self.p, 19, self.f)
        self.assertEqual(d["cmfCount"], 19)
        self.assertIsNone(d["cmf"])


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_growth.Replay.setUpClass()
        base = test_growth.Replay.p
        p = dual.prepare(dual.demo(days=361, count=60), include_ranges=True)
        p.update(
            flow=True,
            focus=base["focus"],
            growth=base["growth"],
            shield=(1 + p["market"].fillna(0)).cumprod(),
        )
        cls.result = research.run(p)
        cls.industry = p["industry"]

    def test_books_and_no_preview_orders(self):
        d = self.result
        z = d["flow"]
        self.assertEqual(len(z["diagnostics"]), 2)
        self.assertEqual(z["latest"]["signal"], d["dates"][-1])
        self.assertEqual(len(z["orders"]), 12)
        for x in z["orders"]:
            self.assertLess(x["signal"], z["latest"]["signal"])
            codes = x["codes"].split()
            self.assertEqual(len(set(codes)), 20)
            self.assertLessEqual(
                self.industry.loc[x["signal"], codes].value_counts().max(), 4
            )
        for k in flow.BOOKS:
            self.assertIn(k, d["validation"]["full"]["metrics"])
            self.assertEqual([v["bps"] for v in d["stress"][k]], [0, 5, 10, 20])

    def test_exports_and_menu(self):
        self.assertEqual(
            list(market.SCOPE)[48:52], ["flow", "flow500", "flow-cycle", "flow-test"]
        )
        d = dict(
            self.result,
            demo=True,
            source=dict(cache=False, excluded=[], stocks=60, days=361, rows=21660),
        )
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            research.write_report(d, out)
            self.assertIn("量价与行业广度", d["briefing"])
            for name, n in [
                ("flow", 3),
                ("flow_orders", 12),
                ("flow_ic", 2),
                ("flow_latest", 20),
            ]:
                self.assertEqual(len(pd.read_csv(out / (name + ".csv"))), n)


if __name__ == "__main__":
    unittest.main()
