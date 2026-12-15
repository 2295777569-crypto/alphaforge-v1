"""Offline market adapters, update safety and an end-to-end report fixture."""

import contextlib
import datetime as dt
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dual
import market as m
import market_sources as feeds


def prices(n=350):
    idx = pd.bdate_range("2024-01-01", periods=n, name="date")
    return pd.DataFrame(
        dict(open=10.0, high=11.0, low=9.0, close=10.0, volume=1e7), index=idx
    )


class FeedTests(unittest.TestCase):
    def test_cutoff_uses_china_close(self):
        now = dt.datetime(2025, 1, 6, 7, 14, tzinfo=dt.timezone.utc)
        self.assertEqual(m.cutoff(now), dt.date(2025, 1, 5))
        self.assertEqual(m.cutoff(now + dt.timedelta(minutes=1)), dt.date(2025, 1, 6))

    def test_sina_handles_ex_date_and_intraday_bar(self):
        df = prices(4)
        df.loc[df.index[:2], m.PRICES] *= 2
        raw = df.reset_index().to_json(orient="records", date_format="iso")
        factors = 'var q={"total":2,"data":[{"d":"2024-01-03","f":"1"},{"d":"1900-01-01","f":"2"}]};'
        with patch.object(feeds, "get", side_effect=[raw, factors]):
            out = feeds.sina("sh600000", df.index[2].date(), 4)
        pd.testing.assert_frame_equal(out, prices(3), check_freq=False)

    def test_invalid_factors_and_duplicates(self):
        df = prices(3).reset_index()
        with self.assertRaises(ValueError):
            feeds.bars(pd.concat([df, df]))
        for factor in (
            '{"total":0,"data":[]}',
            '{"total":1,"data":[{"d":"1900-01-01","f":0}]}',
        ):
            with patch.object(
                feeds,
                "get",
                side_effect=[
                    df.to_json(orient="records", date_format="iso"),
                    "var q=" + factor,
                ],
            ):
                with self.assertRaisesRegex(ValueError, "复权"):
                    feeds.sina("sz000001", dt.date(2024, 1, 3), 3)

    def test_pagination_detects_missing_and_duplicate_codes(self):
        batch = json.dumps([dict(symbol=str(i)) for i in range(100)])
        with patch.object(
            feeds, "get", side_effect=[batch, '[{"symbol":"0"}]']
        ), patch.object(feeds.time, "sleep"):
            with self.assertRaisesRegex(ValueError, "缺失或重复"):
                feeds.node_rows("hs_a", 101)

    def test_sector_count_above_one_page(self):
        def fake(url):
            if "node=hs_a" in url:
                return '"5000"'
            if "newFLJK" in url:
                return 'var v={"a":"hangye_A,行业,100"}'
            return '"320"'

        def nodes(node, n):
            return [{"symbol": str(i)} for i in range(n)]

        with patch.object(feeds, "get", side_effect=fake), patch.object(
            feeds, "node_rows", side_effect=nodes
        ):
            pool = feeds.universe()
        self.assertEqual(len(pool), 5000)
        self.assertEqual(sum(bool(g) for g in pool.values()), 320)

    def test_alternatives_use_adjusted_shares_and_logout(self):
        end = dt.date(2024, 1, 5)
        ak, bs = Mock(), Mock()
        query = bs.query_history_k_data_plus.return_value
        query.error_code = bs.login.return_value.error_code = "0"
        ak.stock_zh_a_hist_tx.return_value = query.get_data.return_value = prices(
            5
        ).reset_index()
        with patch.dict(sys.modules, akshare=ak, baostock=bs):
            for name in ("baostock", "akshare"):
                with feeds.feed(name) as fetch:
                    self.assertEqual(fetch("sz000001", end, 5).volume.iloc[0], 1e7)
        self.assertEqual(ak.stock_zh_a_hist_tx.call_args.kwargs["adjust"], "qfq")
        self.assertEqual(
            bs.query_history_k_data_plus.call_args.kwargs["adjustflag"], "2"
        )
        bs.logout.assert_called_once()

    @patch.object(m.sys, "platform", "win32")
    @patch.object(m.subprocess, "run")
    def test_schedule_explicit_opt_in(self, execute):
        with patch("builtins.input", side_effect=["", "Y", "", "Y", ""]):
            m.schedule("sina", "sample")
            execute.assert_not_called()
            m.schedule("sina", "zz500")
            args = execute.call_args.args[0]
            self.assertIn("17:30", args)
            self.assertIn("--scope zz500 --no-open", args[args.index("/TR") + 1])
            m.schedule("sina", "zz500", remove=True)
            self.assertIn("/Delete", execute.call_args.args[0])

    def test_failed_baostock_login(self):
        with patch.dict(sys.modules, baostock=Mock()):
            with self.assertRaisesRegex(RuntimeError, "登录失败"):
                with feeds.feed("baostock"):
                    self.fail("session started")

    def test_three_markets_and_fixed_pool(self):
        self.assertEqual(
            [m.limit(s) for s in ["bj920001", "sz300001", "sh688001", "sz000001"]],
            [0.3, 0.2, 0.2, 0.1],
        )
        pool = m.members(ROOT, "sample", True, dt.date(2024, 1, 1))
        self.assertEqual(len(pool), 100)
        self.assertEqual(len(set(pool.values())), 10)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.code = "sh600000"
        self.data = prices()
        self.end = self.data.index[-1].date()
        self.file = self.path / (self.code + ".csv")
        self.data.iloc[:-1].to_csv(self.file)

    def test_increment_then_cache_hit(self):
        api = Mock(return_value=self.data.tail(10))
        frame, mode = m.refresh(self.path, self.code, self.end, api)
        self.assertEqual((len(frame), mode), (350, "增量"))
        self.assertLess(api.call_args.args[-1], 20)
        self.assertEqual(m.refresh(self.path, self.code, self.end, api)[1], "缓存")
        api.assert_called_once()

    def test_dividend_reloads_all(self):
        adjusted = self.data.copy()
        adjusted[m.PRICES] *= 0.9
        api = Mock(side_effect=[adjusted.tail(10), adjusted])
        frame, mode = m.refresh(self.path, self.code, self.end, api)
        self.assertIn("重取", mode)
        self.assertEqual(frame.close.iloc[0], 9)
        self.assertEqual(api.call_count, 2)

    def test_bad_update_keeps_previous_file(self):
        before = self.file.read_bytes()
        unusual = self.data.copy()
        unusual.loc[unusual.index[-1], m.PRICES] *= 3
        for bad in [unusual, self.data.iloc[:-1], self.data.tail(10).assign(volume=-1)]:
            with self.assertRaises(ValueError):
                m.refresh(self.path, self.code, self.end, Mock(return_value=bad))
            self.assertEqual(self.file.read_bytes(), before)

    def test_valuation_never_executes_or_creates_pre_listing_data(self):
        frame = self.data.drop(self.data.index[[0, 20, 300]])
        out, gaps = m.align(frame, self.data.close, self.code, "银行")
        self.assertEqual(len(gaps), 2)
        self.assertEqual(len(out), 349)
        gap = out.iloc[299]
        self.assertEqual(gap.volume, 0)
        self.assertEqual(gap.close, 10)
        self.assertFalse(gap.buyable or gap.sellable or gap.eligible)
        self.assertFalse(out.eligible.iloc[249])
        self.assertTrue(out.eligible.iloc[250])

    def test_missing_end_long_gap_and_no_sector_excluded(self):
        for df, g in [
            (self.data.iloc[:-1], "行业"),
            (self.data.drop(self.data.index[1:25]), "行业"),
            (self.data, ""),
        ]:
            with self.assertRaises(ValueError):
                m.align(df, self.data.close, self.code, g)

    def test_truncated_index_and_invalid_identity(self):
        with self.assertRaisesRegex(ValueError, "基准"):
            m.refresh(self.path, m.INDEX, self.end, Mock(return_value=self.data))
        (self.path / f"all-{self.end}.json").write_text('{"../bad":"sector"}')
        with self.assertRaisesRegex(ValueError, "股票池"):
            m.members(self.path, "all", True, self.end)

    def test_failed_coverage_still_writes_audit(self):
        self.data.to_csv(self.path / (m.INDEX + ".csv"))
        with patch.object(m, "DAYS", 350), self.assertRaisesRegex(
            ValueError, "有效股票不足"
        ):
            m.download(self.path, {"sh600001": "银行"}, self.data.close, None, 1)
        self.assertIn(
            "error",
            json.loads((self.path / "audit.json").read_text(encoding="utf8"))[
                "details"
            ][0],
        )

    def test_low_industry_coverage_never_replaces_good_snapshot(self):
        valid = {f"sh{600000+i}": "行业" for i in range(500)}
        invalid = {k: (v if i < 403 else "") for i, (k, v) in enumerate(valid.items())}
        with patch.object(feeds, "index_members", side_effect=[valid, invalid]) as api:
            self.assertEqual(m.members(self.path, "zz500", False, self.end), valid)
            self.assertEqual(m.members(self.path, "zz500", False, self.end), valid)
            api.assert_called_once()
            with self.assertRaisesRegex(ValueError, "403/500"):
                m.members(self.path, "zz500", False, self.end, force=True)
        self.assertEqual(m.members(self.path, "zz500", True, self.end), valid)

    def test_force_refresh_rejects_truncated_history(self):
        prior = self.file.read_bytes()
        with self.assertRaisesRegex(ValueError, "缩水"):
            m.refresh(
                self.path,
                self.code,
                self.end,
                Mock(return_value=self.data.tail(10)),
                force=True,
            )
        self.assertEqual(self.file.read_bytes(), prior)

    def test_offline_report_in_path_with_spaces(self):
        root = self.path / "研究 project"
        folder = root / "data/market/sina"
        folder.mkdir(parents=True)
        df = dual.demo(days=361, count=40)
        bench = df.groupby("date").benchmark.first()
        idx = pd.DataFrame({k: bench for k in m.PRICES})
        idx["volume"] = 1e7
        idx.to_csv(folder / (m.INDEX + ".csv"))
        pool = {}
        for i, (_, d) in enumerate(df.groupby("code")):
            code = f"sh{600000+i}"
            pool[code] = d.industry.iloc[0]
            d.set_index("date")[m.FIELDS].to_csv(folder / (code + ".csv"))
        (folder / f"all-{bench.index[-1].date()}.json").write_text(json.dumps(pool))
        with patch.object(m, "ROOT", root), patch.object(m, "DAYS", 361), patch.object(
            feeds, "get", side_effect=AssertionError()
        ), contextlib.redirect_stdout(io.StringIO()):
            page = m.generate("sina", "all", offline=True)
        html = page.read_text(encoding="utf8")
        self.assertNotIn("assets/research-demo.js", html)
        self.assertIn("新浪财经 · 当前全 A 清单 · 离线", html)
        self.assertIn("幸存者偏差", html)
        result = json.loads((page.parent / "results.json").read_text(encoding="utf8"))
        self.assertFalse(result["demo"])
        self.assertEqual(set(result["stats"]), set("BCDEFGHIJ"))
        self.assertTrue((page.parent / "audit.json").is_file())
        self.assertIn("离线", result["briefing"])


if __name__ == "__main__":
    unittest.main()
