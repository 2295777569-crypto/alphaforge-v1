"""Offline coverage for the V3.6 point-in-time inputs, allocations and attribution."""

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
import history
import market
import quality
import quality_data as qd
import research


def record(report, date):
    row = dict(SECUCODE="600001.SH")
    if report == qd.FINANCE:
        day = str((pd.Timestamp(date) + pd.DateOffset(days=28)).date())
        row.update(
            SECURITY_CODE="600001",
            REPORTDATE=date,
            NOTICE_DATE=day,
            UPDATE_DATE=day,
            YSTZ=8,
            SJLTZ=15,
            WEIGHTAVG_ROE=6,
        )
    else:
        row.update(SCODE="600001", DATE=date, RZMRE10D=60, RZCHE10D=40, RZJME10D=20)
    return row


class DataTests(unittest.TestCase):
    def test_second_cohort_has_no_overlap_at_first_disclosure(self):
        dates = pd.bdate_range("2022-07-29", "2026-12-14")
        members, labels, steps, _ = history.timeline(
            history.BUILTIN.with_name("history500"), dates
        )
        original, _, _, _ = history.timeline(history.BUILTIN, dates)
        self.assertEqual(steps[0]["source"], "AN202203311556274245")
        self.assertTrue(members.sum(axis=1).eq(500).all())
        self.assertFalse(labels.isna().any().any())
        self.assertEqual(
            len(members.columns.intersection(original.columns[original.iloc[0]])), 0
        )
        self.assertEqual(len(members.columns.intersection(original.columns)), 55)

    def test_truncated_response_is_not_cached(self):
        with patch.object(qd.requests, "get") as fetch, patch.object(qd.time, "sleep"):
            fetch.return_value.json.return_value = {
                "result": {"count": 2, "data": [{}]}
            }
            with self.assertRaisesRegex(ValueError, "截断"):
                qd.request(qd.FLOW, "2024-01-05", ["sh600001", "sh600002"])
            self.assertEqual(fetch.call_count, 3)

    def test_revision_and_year_lag(self):
        date = "2023-06-30"
        row = record(qd.FINANCE, date)
        x = qd.normalize(qd.FINANCE, date, ["sh600001"], [row])
        self.assertEqual(x.release.iloc[0], pd.Timestamp("2024-07-28"))
        self.assertEqual(x.roe.iloc[0], 12)
        row["UPDATE_DATE"] = "2024-10-01"
        x = qd.normalize(qd.FINANCE, date, ["sh600001"], [row])
        self.assertEqual(x.release.iloc[0], pd.Timestamp("2024-10-01"))

    def test_invalid_codes_dates_and_duplicates(self):
        d = "2023-06-30"
        r = record(qd.FINANCE, d)
        for bad in (
            [r, r],
            [dict(r, SECUCODE="600001.SZ")],
            [dict(r, REPORTDATE="2023-09-30")],
            [dict(r, UPDATE_DATE=None)],
            [dict(r, NOTICE_DATE="2022-12-31")],
            [dict(r, YSTZ="inf")],
        ):
            with self.assertRaises(ValueError):
                qd.normalize(qd.FINANCE, d, ["sh600001"], bad)

    def test_correct_flow_denominator_and_missing_volume(self):
        d = "2024-01-05"

        def flow(**kwargs):
            r = dict(record(qd.FLOW, d), **kwargs)
            return qd.normalize(qd.FLOW, d, ["sh600001"], [r]).flow.iloc[0]

        self.assertAlmostEqual(flow(), 0.2)
        self.assertTrue(pd.isna(flow(RZMRE10D=0, RZCHE10D=0, RZJME10D=0)))
        with self.assertRaises(ValueError):
            flow(RZJME10D=25)
        with self.assertRaises(ValueError):
            flow(RZCHE10D=-1)

    def test_offline_cache_isolated_by_pool(self):
        dates = pd.bdate_range("2022-01-01", periods=361)
        idx = quality.signal_positions(dates, 20)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch.object(
                qd, "request", side_effect=lambda r, s, c: [record(r, s)]
            ):
                first = qd.load(folder, ["sh600001"], dates, idx)
            with patch.object(qd, "request", side_effect=AssertionError()):
                second = qd.load(folder, ["sh600001"], dates, idx, offline=True)
                for a, b in zip(first, second):
                    pd.testing.assert_frame_equal(a, b)
                with self.assertRaisesRegex(ValueError, "缓存"):
                    qd.load(folder, ["sh600002"], dates, idx, offline=True)
            self.assertEqual(set(first[1]["asof"]), set(dates[np.array(idx) - 2]))

    def test_verified_delisting_reopen_only(self):
        dates = (
            pd.bdate_range("2025-03-17", "2025-03-21")
            .append(pd.DatetimeIndex(["2025-04-28"]))
            .rename("date")
        )
        prices = pd.DataFrame(
            {k: [2.49] * 5 + [0.65] for k in market.PRICES}, index=dates
        )
        prices["volume"] = 1000
        market.validate(prices, "sz300630", historical=True)
        with self.assertRaises(ValueError):
            market.validate(prices, "sz300631", historical=True)
        with self.assertRaises(ValueError):
            market.validate(prices, "sz300630")
        out, _ = market.align(prices, prices.close, "sz300630", "医药生物", True)
        self.assertFalse(out.buyable.iloc[-1])
        self.assertTrue(out.sellable.iloc[-1])
        prices.loc[dates[-1], market.PRICES] = 0.40
        with self.assertRaises(ValueError):
            market.validate(prices, "sz300630", historical=True)


class SignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = dual.prepare(dual.demo(days=361, count=60))
        cls.dates = cls.p["close"].index
        cls.frame = dual.scores(cls.p, 300)
        cls.codes = cls.p["close"].columns
        cls.idx = quality.signal_positions(cls.dates, 20)

    def setUp(self):
        nums = np.arange(len(self.codes))
        self.day = self.dates[300]
        self.fin = pd.DataFrame(
            dict(
                code=self.codes,
                asof=self.day - pd.DateOffset(days=450),
                release=self.day - pd.DateOffset(days=1),
                YSTZ=nums.astype(float),
                SJLTZ=nums,
                roe=nums,
            )
        )
        self.flow = pd.concat(
            [
                pd.DataFrame(
                    dict(code=self.codes, asof=self.dates[i - 2], flow=nums / 100)
                )
                for i in self.idx
            ]
        )
        self.panel = dict(self.p, quality=(self.fin, self.flow))

    def test_only_past_reports_and_two_day_lag(self):
        original, _ = quality.score(self.panel, 300, self.frame)
        later = self.fin.assign(
            asof=self.day - pd.DateOffset(days=370), release=self.day, YSTZ=-1000
        )
        newer = self.flow.assign(asof=self.day, flow=-0.5)
        self.panel["quality"] = (
            pd.concat([self.fin, later]),
            pd.concat([self.flow, newer]),
        )
        current, info = quality.score(self.panel, 300, self.frame)
        pd.testing.assert_frame_equal(original, current)
        self.assertEqual(info["flowDay"], str(self.dates[298].date()))
        later["release"] = self.day - pd.DateOffset(days=1)
        self.panel["quality"] = (pd.concat([later, self.fin]), self.flow)
        self.assertTrue(
            quality.score(self.panel, 300, self.frame)[0].YSTZ.eq(-1000).all()
        )

    def test_stale_and_unavailable_are_rejected(self):
        for pair in [
            (self.fin.assign(asof=self.day - pd.DateOffset(days=601)), self.flow),
            (self.fin, self.flow.iloc[:2]),
        ]:
            self.panel["quality"] = pair
            with self.assertRaisesRegex(ValueError, "覆盖"):
                quality.score(self.panel, 300, self.frame)

    def test_neutral_score_and_weights(self):
        code = self.frame.index[0]
        self.fin.loc[self.fin.code.eq(code), "YSTZ"] = np.nan
        self.flow.loc[self.flow.code.eq(code), "flow"] = np.nan
        ranks, _ = quality.score(self.panel, 300, self.frame)
        self.assertEqual(ranks.loc[code, "margin"], 0.5)
        self.assertTrue(pd.isna(ranks.loc[code, "flow"]))
        np.testing.assert_allclose(
            ranks.K, 0.5 * ranks.Alpha + 0.25 * (ranks.growth + ranks.quality)
        )
        np.testing.assert_allclose(ranks.L, 0.8 * ranks.K + 0.2 * ranks.margin)

    def test_dynamic_bounds_and_caps(self):
        self.assertEqual(
            [quality.count_for(v) for v in [0.39, 0.4, 0.59, 0.6]], [30, 25, 25, 20]
        )
        for n, count in [(0, 30), (len(self.frame) // 2, 25), (len(self.frame), 20)]:
            close = self.p["close"].copy()
            close.iloc[300] = 0.01
            close.loc[self.day, self.frame.index[:n]] = 1e4
            plans, info = quality.plans(dict(self.panel, close=close), 300, self.frame)
            self.assertEqual(len(plans["M"]), count)
            for plan in plans.values():
                self.assertLessEqual(plan.weight.max(), 0.05 + 1e-9)
                self.assertLessEqual(
                    plan.groupby("industry").weight.sum().max(), 0.2 + 1e-9
                )
                self.assertLessEqual(plan.weight.sum(), 1 + 1e-9)
            if count == 20:
                pd.testing.assert_series_equal(plans["L"].weight, plans["M"].weight)

    def test_future_changes_cannot_change_early_nav(self):
        result = research.run(self.panel)
        future = self.flow.copy()
        future.loc[future["asof"] > self.day, "flow"] *= -1
        later = self.fin.assign(
            asof=self.day - pd.DateOffset(days=366),
            release=self.dates[320],
            roe=-self.fin.roe,
        )
        changed = research.run(
            dict(self.panel, quality=(pd.concat([self.fin, later]), future))
        )
        for k in "KLM":
            self.assertEqual(result["paths"][k][:21], changed["paths"][k][:21])
        self.assertNotEqual(result["paths"]["L"], changed["paths"]["L"])

    def test_paths_and_report(self):
        baseline = research.run(self.p)
        enhanced = research.run(self.panel)
        for k, v in baseline["paths"].items():
            self.assertEqual(v, enhanced["paths"][k])
        self.assertEqual(len(enhanced["quality"]["history"]), len(self.idx) - 1)
        self.assertEqual(
            enhanced["quality"]["history"][0]["executed"], str(self.dates[301].date())
        )
        self.assertEqual(
            enhanced["quality"]["latest"]["signal"], str(self.dates[-1].date())
        )
        for key in "CKLM":
            self.assertEqual(len(enhanced["stress"][key]), 4)
            self.assertIn(key, enhanced["validation"]["full"]["metrics"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            enhanced.update(demo=True, source=dict(stocks=60, days=361, rows=21660))
            research.write_report(enhanced, out)
            self.assertTrue((out / "quality.csv").is_file())
            data = json.loads((out / "results.json").read_text(encoding="utf8"))
            self.assertIn("财报与融资验证", data["briefing"])


if __name__ == "__main__":
    unittest.main()
