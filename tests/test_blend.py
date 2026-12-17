"""Point-in-time factors, allocations, and independent book replays for V4.1."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blend
import defense
import dual
import outlook
import quality
import quality_data as qd
import research
from test_quality import record


class Inputs(unittest.TestCase):
    def test_cache_isolation_and_validation(self):
        dates = pd.bdate_range("2021-01-01", periods=321)
        positions = quality.signal_positions(dates, 20)

        def fetch(report, day, codes, extra=()):
            row = record(report, day)
            if report == qd.CAP:
                row = dict(
                    SECUCODE="600001.SH",
                    SECURITY_CODE="600001",
                    TRADE_DATE=day,
                    NOTLIMITED_MARKETCAP_A=10,
                )
            row.update(dict.fromkeys(extra, 12))
            return [row]

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            qd, "request", side_effect=fetch
        ):
            args = (Path(tmp), ["sh600001"], dates, positions)
            old = qd.load(*args, include_caps=True)
            with self.assertRaises(ValueError):
                qd.load(*args, offline=True, include_value=True)
            fin, _, cap = qd.load(*args, include_value=True)
            self.assertTrue(fin.MGJYXJJE.eq(12).all())
            self.assertTrue(cap.TOTAL_MARKET_CAP.eq(12).all())
            for a, b in zip(old, qd.load(*args, include_caps=True, offline=True)):
                pd.testing.assert_frame_equal(a, b)
        extra = qd.EXTRA_FIELDS[qd.CAP]
        day = "2022-03-31"
        row = fetch(qd.CAP, day, [])[0]
        for bad in (
            row,
            dict(row, TOTAL_MARKET_CAP=0),
            dict(row, TOTAL_MARKET_CAP=np.inf),
        ):
            with self.assertRaises(ValueError):
                qd.normalize(qd.CAP, day, ["sh600001"], [bad], extra)


class Rules(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2025-01-06", periods=4)
        f = pd.DataFrame(
            dict(
                industry=["工业"] * 6 + ["银行"] * 5,
                asof=pd.Timestamp("2023-12-31"),
                BPS=[1] * 5 + [0] + [1] * 5,
                DEDUCT_BASIC_EPS=np.arange(11),
                MGJYXJJE=np.arange(11),
                PARENT_NETPROFIT=np.arange(11) - 2,
                S=0.5,
            )
        )
        self.reference = outlook.Buffered(f)
        self.p = dict(
            close=pd.DataFrame(index=dates),
            style=(
                pd.concat(
                    [
                        pd.DataFrame(dict(code=f.index, asof=d, TOTAL_MARKET_CAP=1.0))
                        for d in dates
                    ],
                    ignore_index=True,
                ),
                None,
            ),
        )

    def test_incremental_scores_and_financials(self):
        books, info = blend.plans(self.p, 2, self.reference)
        self.assertEqual(info["cashflow"], 5 / 11)
        self.assertEqual(info["recurring"], 10 / 11)
        self.assertEqual(info["capDay"], "2025-01-06")
        self.assertTrue(self.reference.ranked.S.eq(0.5).all())
        for key, score in zip(blend.BOOKS, [0.5, 0.45, 0.4, 0.35]):
            self.assertAlmostEqual(books[key].ranked.loc[0, "S"], score)
        self.assertEqual(books["CF"].ranked.loc[5, "S"], 0.5)
        self.assertEqual(books["CF"].ranked.loc[6, "S"], books["QF"].ranked.loc[6, "S"])
        self.assertEqual(books["VL"].ranked.loc[0, "yieldRank"], 0)

    def test_same_day_cap_does_not_leak(self):
        original = blend.plans(self.p, 2, self.reference)[0]["VL"].ranked
        caps = self.p["style"][0]
        caps.loc[11:, "TOTAL_MARKET_CAP"] = np.arange(1, 34) ** 3
        after = blend.plans(self.p, 2, self.reference)[0]["VL"].ranked
        pd.testing.assert_frame_equal(original, after)
        caps.loc[5, "TOTAL_MARKET_CAP"] = 100
        self.assertFalse(
            original.equals(blend.plans(self.p, 2, self.reference)[0]["VL"].ranked)
        )

    def test_small_groups_ties_and_missing(self):
        r = blend.ranks(
            pd.Series([1, 2, 2, 3, 4, np.nan, 1, 2, 3, 4]),
            pd.Series(["a"] * 6 + ["b"] * 4),
        )
        self.assertEqual(r.iloc[1], 0.375)
        self.assertTrue(r.iloc[5:].isna().all())

    def test_budget_bounds_and_no_midcycle_purchase(self):
        for name in blend.BOOKS:
            for votes, b, target in [
                (0, 0, 0.3),
                (1, 0.4, 0.58),
                (2, 0.2, 1),
                (3, 1, 1),
            ]:
                mgr = defense.Controller(name, {0: dict(votes=votes, breadth=b)})
                s = mgr.signal(0, [1], False)
                self.assertAlmostEqual(s["budget"], target)
                self.assertEqual(s["action"], "维持")
                mgr.actual = 0.8
                self.assertEqual(
                    mgr.signal(0, [1], False)["action"],
                    "减仓" if target < 0.8 else "维持",
                )


class Integration(unittest.TestCase):
    def test_old_paths_and_signal_alignment(self):
        p = dual.prepare(dual.demo(days=341, count=60))
        dates = p["close"].index
        codes = p["close"].columns
        rank = np.arange(len(codes))
        fin = pd.DataFrame(
            dict(
                code=codes,
                asof=dates[300] - pd.DateOffset(days=450),
                release=dates[299],
                YSTZ=rank,
                SJLTZ=rank,
                roe=rank,
                BPS=1.0,
                PARENT_NETPROFIT=rank,
                DEDUCT_BASIC_EPS=rank,
                MGJYXJJE=rank,
            )
        )
        flows = pd.concat(
            [
                pd.DataFrame(dict(code=codes, asof=dates[t - 2], flow=rank / 100))
                for t in quality.signal_positions(dates, 20)
            ]
        )
        p.update(
            quality=(fin, flows),
            style=(
                flows.assign(cap=1 + flows.flow, TOTAL_MARKET_CAP=2.0),
                pd.Series(100.0, index=dates),
            ),
            guidance=pd.DataFrame(
                dict(code=codes, notice=dates[298], period=dates[299], growth=rank)
            ),
            defense=True,
        )
        base = research.run(p)
        p["blend"] = True
        r = research.run(p)
        for k, path in base["paths"].items():
            self.assertEqual(path, r["paths"][k])
        weak = np.array([v["votes"] < 2 for v in r["defense"]["books"]["U"]["history"]])
        for key in blend.BOOKS:
            self.assertIn(key, r["validation"]["full"]["metrics"])
            self.assertEqual(len(r["stress"][key]), 4)
            nav = np.array(r["paths"][key])
            self.assertAlmostEqual(
                r["blend"]["weakReturns"][key],
                np.prod((nav[1:] / nav[:-1])[weak]) - 1,
                places=5,
            )
        r["demo"] = True
        r["source"] = dict(
            cache=False, excluded=0, stocks=60, days=len(dates), rows=60 * len(dates)
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            research.write_report(r, out)
            self.assertEqual(len(pd.read_csv(out / "defense.csv")), 7 * 40)
            self.assertEqual(len(pd.read_csv(out / "blend.csv")), 2)
            self.assertEqual(len(pd.read_csv(out / "blend_candidates.csv")), 30)
            self.assertIn("动态组合与基本面", r["briefing"])


if __name__ == "__main__":
    unittest.main()
