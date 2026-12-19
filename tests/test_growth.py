"""V4.6 availability, portfolio constraints and offline integration."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dual
import growth
import market
import quality
import quality_data as qd
import research
from test_quality import record


class Financials(unittest.TestCase):
    def setUp(self):
        self.day = pd.Timestamp("2025-05-10")
        self.fin = pd.DataFrame(
            dict(
                code=["A"] * 3,
                asof=pd.to_datetime(["2023-09-30", "2023-12-31", "2024-03-31"]),
                reported=pd.to_datetime(["2023-10-20", "2024-03-15", "2024-04-18"]),
                release=pd.to_datetime(["2024-10-20", "2025-03-15", "2025-04-18"]),
                SJLTZ=[30, 10, 16],
            )
        )
        self.notes = pd.DataFrame(
            dict(
                code=["A"] * 5,
                notice=pd.to_datetime(
                    [
                        "2024-04-01",
                        "2024-04-12",
                        "2024-04-18",
                        "2024-04-19",
                        "2024-04-16",
                    ]
                ),
                period=pd.to_datetime(["2024-03-31"] * 4 + ["2023-12-31"]),
                growth=[6, 12, 100, 120, 200],
            )
        )

    def test_last_same_period_before_actual(self):
        r = growth.earnings(self.fin, self.notes, self.day).loc["A"]
        self.assertEqual((r.acceleration, r.forecast, r.surprise), (6, 12, 4))
        self.assertEqual(r.notice, pd.Timestamp("2024-04-12"))

    def test_release_and_revision_boundary(self):
        self.fin.loc[2, "release"] = self.day
        self.assertEqual(
            growth.earnings(self.fin, self.notes, self.day).at["A", "SJLTZ"], 10
        )
        after = self.day + pd.DateOffset(days=1)
        self.assertEqual(
            growth.earnings(self.fin, self.notes, after).at["A", "SJLTZ"], 16
        )

    def test_no_substitution_across_missing_quarters(self):
        r = growth.earnings(self.fin.drop(index=1), self.notes.iloc[2:], self.day)
        self.assertTrue(pd.isna(r.at["A", "acceleration"]))
        self.assertTrue(pd.isna(r.at["A", "surprise"]))

    def test_excludes_stale_reports(self):
        r = growth.earnings(self.fin, self.notes, pd.Timestamp("2026-01-01"))
        self.assertTrue(r.empty)

    def test_financial_cache_and_no_margin_requests(self):
        def fetch(report, day, codes, extra):
            self.assertIn(report, (qd.CAP, qd.FINANCE))
            if report == qd.CAP:
                row = dict(
                    SECUCODE="600001.SH",
                    SECURITY_CODE="600001",
                    TRADE_DATE=day,
                    NOTLIMITED_MARKETCAP_A=50,
                )
            else:
                row = record(report, day)
            row.update(dict.fromkeys(extra, 100))
            return [row]

        dates = pd.bdate_range("2022-01-01", periods=361)
        with tempfile.TemporaryDirectory() as root, patch.object(
            qd, "request", side_effect=fetch
        ):
            args = (Path(root), ["sh600001"], dates, [300, 320, 340, 360])
            fin, caps = qd.load(*args, growth_only=True)
            self.assertTrue(
                (fin.reported + pd.DateOffset(years=1) == fin.release).all()
            )
            self.assertEqual(
                caps["asof"].tolist(), dates[[298, 318, 338, 358]].tolist()
            )
            for old, new in zip(
                (fin, caps), qd.load(*args, offline=True, growth_only=True)
            ):
                pd.testing.assert_frame_equal(old, new)


class Allocations(unittest.TestCase):
    def setUp(self):
        x = np.arange(60)
        self.f = pd.DataFrame({k: x for k in growth.BOOKS[:5]})
        self.f["industry"] = x % 10

    def test_votes_and_caps(self):
        for votes, budget, small in [
            (0, 0.1, 4),
            (1, 0.35, 4),
            (2, 0.75, 10),
            (3, 1, 12),
        ]:
            b, i = growth.allocate(self.f, votes)
            self.assertEqual(i["small"], small)
            self.assertEqual(i["leaders"], 20 - small)
            self.assertEqual(b["GV"].index.tolist(), b["GW"].index.tolist())
            self.assertAlmostEqual(b["GV"].weight.sum(), budget)
            for plan in b.values():
                self.assertTrue(plan.index.is_unique)
                self.assertLessEqual(plan.weight.max(), 0.05)
                self.assertLessEqual(plan.groupby("industry").weight.sum().max(), 0.20)

    def test_unfilled_slots_stay_cash(self):
        self.f["GS"] = np.nan
        b, i = growth.allocate(self.f, 3)
        self.assertTrue(b["GS"].empty)
        self.assertEqual(len(b["GM"]), 10)
        self.assertEqual(len(b["GW"]), 8)
        self.assertAlmostEqual(i["target"], 0.40)

    def test_industry_cap_applies_across_sleeves(self):
        self.f["industry"] = "one"
        b, i = growth.allocate(self.f, 0)
        self.assertEqual(i["leaders"], 0)
        self.assertEqual(len(b["GV"]), 4)
        self.assertAlmostEqual(b["GV"].weight.sum(), 0.02)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = cls.p = dual.prepare(dual.demo(days=361, count=60))
        dates = p["close"].index
        codes = p["close"].columns
        x = np.arange(60) + 1
        end = (dates[300] - pd.DateOffset(days=390)) - pd.offsets.QuarterEnd()
        p["focus"] = pd.concat(
            [
                pd.DataFrame(
                    dict(
                        code=codes,
                        asof=d,
                        reported=d + pd.DateOffset(days=20),
                        release=d + pd.DateOffset(days=385),
                        YSTZ=x,
                        SJLTZ=x * i,
                        roe=x,
                        PARENT_NETPROFIT=x,
                    )
                )
                for i, d in enumerate([end - pd.offsets.QuarterEnd(), end], 1)
            ],
            ignore_index=True,
        )
        notes = pd.DataFrame(
            dict(code=codes, period=end, notice=end + pd.DateOffset(days=10), growth=x)
        )
        caps = pd.concat(
            [
                pd.DataFrame(
                    dict(code=codes, asof=dates[t - 2], cap=x, TOTAL_MARKET_CAP=x * 2)
                )
                for t in quality.signal_positions(dates, 20)
            ],
            ignore_index=True,
        )
        p["growth"] = (caps, notes)
        cls.frame = dual.scores(p, 300)

    def test_small_and_leader_eligibility(self):
        f, i = growth.rank(self.p, 300, self.frame)
        self.assertEqual(i["surprises"], len(self.frame))
        self.assertTrue((f.loc[f.GS.notna(), "cap"] <= 20).all())
        leaders = f.dropna(subset=["GL"])
        self.assertTrue(leaders.industry.isin(i["strong"]).all())
        self.assertLessEqual(leaders.groupby("industry").size().max(), 4)
        self.assertEqual(len(i["strong"]), 4)

    def test_future_and_same_day_data_ignored(self):
        p = self.p
        expected = growth.rank(p, 300, self.frame)
        caps, n = p["growth"]
        day = p["close"].index[300]
        altered = pd.concat([caps, caps.iloc[:60].assign(asof=day, cap=1)])
        fin = pd.concat(
            [p["focus"], p["focus"].assign(release=day, SJLTZ=1000)], ignore_index=True
        )
        prices = p["close"].copy()
        prices.iloc[301:] = 0
        result = growth.rank(
            dict(p, growth=(altered, n), focus=fin, close=prices), 300, self.frame
        )
        pd.testing.assert_frame_equal(result[0], expected[0])
        self.assertEqual(result[1], expected[1])

    def test_no_reports_never_repopulates_candidates(self):
        p = dict(self.p, focus=self.p["focus"].iloc[:0])
        frame, info = growth.rank(p, 300, self.frame)
        self.assertTrue(frame.empty)
        self.assertEqual(info["financial"], 0)
        self.assertTrue(all(v.empty for v in growth.allocate(frame, 3)[0].values()))

    def test_missing_size_fails_closed(self):
        caps, n = self.p["growth"]
        with self.assertRaisesRegex(ValueError, "流通市值覆盖不足"):
            growth.rank(dict(self.p, growth=(caps.iloc[20:], n)), 300, self.frame)

    def test_exports_and_costs(self):
        self.assertEqual(
            list(market.SCOPE)[40:44],
            ["growth", "growth500", "growth-cycle", "growth-test"],
        )
        d = research.run(self.p)
        for k in growth.BOOKS:
            self.assertEqual([r["bps"] for r in d["stress"][k]], [0, 5, 10, 20])
            self.assertIn(k, d["validation"]["full"]["metrics"])
        data = d["growth"]
        self.assertEqual(len(data["history"]), 3)
        self.assertEqual(data["history"][0]["executed"], d["dates"][1])
        self.assertNotIn("executed", data["latest"])
        d.update(
            demo=True,
            source=dict(cache=False, excluded=[], stocks=60, days=361, rows=21660),
        )
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            research.write_report(d, out)
            self.assertIn(
                "成长与行业龙头",
                json.loads((out / "results.json").read_text())["briefing"],
            )
            for file, n in [
                ("growth", 3),
                ("growth_orders", 24),
                ("growth_latest", len(data["picks"])),
            ]:
                self.assertEqual(len(pd.read_csv(out / (file + ".csv"))), n)


if __name__ == "__main__":
    unittest.main()
