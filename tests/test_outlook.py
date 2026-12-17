"""Offline regression checks for V3.8."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import guidance
import history
import market
import market_sources
import outlook
import research
import dual
import quality
import style


class GuidanceTests(unittest.TestCase):
    row = dict(
        SECUCODE="600000.SH",
        SECURITY_CODE="600000",
        NOTICE_DATE="2024-01-20",
        REPORT_DATE="2023-12-31",
        PREDICT_FINANCE_CODE="004",
        ADD_AMP_LOWER=10,
        ADD_AMP_UPPER=20,
    )

    def sample(self, *rows):
        return guidance.normalize(
            dict(count=len(rows), data=rows), "2024-01-01", "2025-01-01"
        )

    def test_bounds_duplicate_and_schema(self):
        self.assertEqual(self.sample(self.row).growth.item(), 15)
        self.assertEqual(
            self.sample(dict(self.row, ADD_AMP_UPPER=None)).growth.item(), 10
        )
        self.assertTrue(self.sample(self.row, self.row).empty)
        for bad in [
            dict(PREDICT_FINANCE_CODE="002"),
            dict(ADD_AMP_LOWER=np.inf),
            dict(SECURITY_CODE="000001"),
            dict(NOTICE_DATE="2025-01-01"),
        ]:
            with self.assertRaises(ValueError):
                self.sample(dict(self.row, **bad))

    def test_changed_page_count_and_truncation(self):
        part = dict(pages=2, count=2, data=[self.row])
        with patch.object(guidance, "page", side_effect=[part, dict(part, count=3)]):
            with self.assertRaises(ValueError):
                guidance.fetch("2024-01-01", "2025-01-01")
        with self.assertRaises(ValueError):
            guidance.normalize(part, "2024-01-01", "2025-01-01")

    def test_offline_rechecks_cache(self):
        with tempfile.TemporaryDirectory() as root, patch.object(
            guidance, "fetch"
        ) as fetch:
            args = (
                Path(root),
                ["sh600000"],
                pd.Timestamp("2025-11-11"),
                pd.Timestamp("2026-01-01"),
            )
            with self.assertRaisesRegex(ValueError, "缓存"):
                guidance.load(*args, offline=True)
            fetch.side_effect = lambda start, end: dict(
                count=1, data=[dict(self.row, NOTICE_DATE=start[:4] + "-05-01")]
            )
            events = guidance.load(*args)
            pd.testing.assert_frame_equal(events, guidance.load(*args, offline=True))
            self.assertEqual(fetch.call_count, 2)
            next(Path(root).glob("*.json")).write_text('{"count":1,"data":[]}')
            with self.assertRaises(ValueError):
                guidance.load(*args, offline=True)

    def test_strict_disclosure_and_staleness(self):
        second = dict(self.row, NOTICE_DATE="2024-01-31", ADD_AMP_UPPER=60)
        events = self.sample(
            self.row, second, dict(second, NOTICE_DATE="2024-02-01", ADD_AMP_LOWER=-500)
        )
        check = lambda d: outlook.change(
            events, pd.Timestamp(d), ["sh600000"]
        ).delta.item()
        self.assertTrue(np.isnan(check("2024-01-31")))
        self.assertEqual(check("2024-02-01"), 20)
        self.assertTrue(np.isnan(check("2024-12-01")))

    def test_report_period_order_and_ties(self):
        later = dict(self.row, NOTICE_DATE="2024-02-01", REPORT_DATE="2023-09-30")

        def delta(*rows):
            return outlook.change(
                self.sample(*rows), pd.Timestamp("2024-02-10"), ["sh600000"]
            ).delta.item()

        self.assertTrue(np.isnan(delta(self.row, later)))
        self.assertEqual(
            delta(
                self.row,
                later,
                dict(later, REPORT_DATE="2024-03-31", ADD_AMP_LOWER=-10),
            ),
            -10,
        )
        self.assertEqual(
            outlook.percentile(pd.Series([1, 2, 2, np.nan])).tolist(),
            [0, 0.75, 0.75, 0.5],
        )
        self.assertEqual(
            outlook.percentile(pd.Series([1, np.nan])).tolist(), [0.5, 0.5]
        )


class PortfolioTests(unittest.TestCase):
    def test_industry_minimum_and_no_lookahead(self):
        f = pd.DataFrame(
            dict(industry=list("aaaaabbbbbcccc"), YSTZ=range(14), SJLTZ=range(14))
        )
        c = pd.DataFrame(10.0, index=range(61), columns=f.index)
        c.loc[59, 5:9] = 11
        p = dict(close=c, volume=c.copy())
        v, n = outlook.climate(p, 59, f)
        self.assertEqual(n, 2)
        self.assertEqual(v.tolist(), [0] * 5 + [1] * 5 + [0.5] * 4)
        c.loc[60] = 99
        pd.testing.assert_series_equal(v, outlook.climate(p, 59, f)[0])
        p["volume"].at[25, 1] = 0
        self.assertTrue(outlook.climate(p, 59, f)[0].eq(0.5).all())

    def setUp(self):
        self.codes = [str(i) for i in range(35)]
        f = pd.DataFrame(
            dict(S=np.arange(35, 0, -1), industry=[str(k % 6) for k in range(35)]),
            index=self.codes,
        )
        self.plan = outlook.Buffered(f)

    def test_actual_holdings_boundary_and_caps(self):
        plan = self.plan.select({"29", "30", "22"}, {"22"})
        self.assertEqual(set(plan.index), set(self.codes[:19] + ["29"]))
        self.assertTrue(plan.weight.le(0.05 + 1e-10).all())
        self.assertTrue(plan.groupby("industry").weight.sum().le(0.2 + 1e-10).all())
        self.assertEqual(list(self.plan.select({}, {}).index), self.codes[:20])

    def test_pending_exit_cannot_reenter(self):
        dates = pd.bdate_range("2024-01-01", periods=2)
        close = pd.DataFrame(10.0, index=dates, columns=self.codes)
        p = dict(
            close=close,
            sellable=close.gt(0),
            volume=close,
            buyable=close.gt(0),
            industry=close.astype(str),
        )
        stops = style.Stops(close * 0.01)
        held = {"0": 100}
        stops.peaks["0"] = 15
        stops.observe(p, 0, held)
        self.assertIn("0", stops.pending)
        research.stop_day(p, 1, self.plan, held, 999000, stops)
        self.assertNotIn("0", held)
        self.assertEqual(stops.events[0]["status"], "已卖出")


class ReportTests(unittest.TestCase):
    def test_preserves_old_paths_and_exports(self):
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
            )
        )
        flows = pd.concat(
            [
                pd.DataFrame(dict(code=codes, asof=dates[t - 2], flow=rank / 100))
                for t in quality.signal_positions(dates, 20)
            ]
        )
        p["quality"] = (fin, flows)
        p["style"] = (flows.assign(cap=1 + flows.flow), pd.Series(100.0, index=dates))
        base = research.run(p)
        self.assertNotIn("outlook", base)
        p["guidance"] = pd.DataFrame(
            dict(code=codes, notice=dates[298], period=dates[299], growth=rank)
        )
        r = research.run(p)
        for key, path in base["paths"].items():
            self.assertEqual(r["paths"][key], path)
        self.assertEqual(r["paths"]["R"], r["paths"]["S"])
        for key in "RST":
            self.assertEqual(len(r["stress"][key]), 4)
            self.assertIn(key, r["validation"]["full"]["metrics"])
        r["demo"] = True
        r["source"] = dict(
            cache=False, excluded=0, stocks=60, days=len(dates), rows=len(dates) * 60
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            research.write_report(r, out)
            self.assertEqual(len(pd.read_csv(out / "outlook.csv")), 2)
            self.assertIn("持仓保留", r["briefing"])


class CycleTests(unittest.TestCase):
    def test_timeline_and_no_early_membership(self):
        dates = pd.bdate_range("2018-06-19", "2026-12-14")
        m, labels, steps, _ = history.timeline(
            history.BUILTIN.with_name("history_long"), dates
        )
        self.assertEqual((len(steps), len(m.columns)), (18, 564))
        self.assertEqual(m.iloc[0].sum(), 300)
        self.assertFalse((m & labels.isna()).any().any())
        self.assertTrue(m.loc["2018-08-24"].equals(m.loc["2018-06-19"]))
        self.assertFalse(m.loc["2018-08-27"].equals(m.loc["2018-08-24"]))

    def test_only_reviewed_reopen_allowed(self):
        d = pd.DataFrame(
            {k: [8.84] * 5 + [35.9] for k in market.FIELDS},
            index=pd.bdate_range(end="2020-04-29", periods=5).append(
                pd.to_datetime(["2021-08-10"])
            ),
        )
        market.validate(d, "sz000792", historical=True, days=2061)
        with self.assertRaises(ValueError):
            market.validate(d, "sz000792", historical=True)
        d.iloc[-1] = 35.89
        with self.assertRaises(ValueError):
            market.validate(d, "sz000792", historical=True, days=2061)

    def test_sunday_duplicate_is_exact(self):
        rows = [
            dict(day=day, open=1, close=1, high=1, low=1, volume=100)
            for day in ("2020-07-20", "2021-06-27")
        ]

        def pull():
            with patch.object(
                market_sources,
                "get",
                side_effect=[
                    json.dumps(rows),
                    'f={"total":1,"data":[{"d":"2019-01-01","f":1}]}',
                ],
            ):
                return market_sources.sina("sz300104", pd.Timestamp("2024-01-01"), 20)

        self.assertEqual(len(pull()), 1)
        rows[-1]["volume"] = 101
        with self.assertRaises(ValueError):
            market.validate(pull(), "sz300104", historical=True, days=2061)


if __name__ == "__main__":
    unittest.main()
