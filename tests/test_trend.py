"""V3.4 temporal boundaries, rotation constraints and independent data scopes."""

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
import market
import market_sources as sources
import research
import trend


def synthetic(count=40):
    codes = [str(i).zfill(3) for i in range(count)]
    dates = pd.bdate_range("2022-01-03", periods=321)
    prices = pd.DataFrame(
        np.tile(np.linspace(10, 20, len(dates))[:, None], (1, count)),
        index=dates,
        columns=codes,
    )
    frame = pd.DataFrame({"industry": np.arange(count) // 6, "Beta": 0.5}, index=codes)
    return (
        dict(
            close=prices,
            buyable=prices.gt(0),
            eligible=prices.gt(0),
            market=pd.Series(0.001, index=dates),
        ),
        frame,
    )


class SignalTests(unittest.TestCase):
    def test_caps_stable_ties_and_scaling(self):
        p, frame = synthetic()
        p["market"] *= -1
        i, j, r = trend.rotation_plan(p, 300, frame.iloc[::-1])
        self.assertEqual(len(i), 20)
        self.assertLessEqual(i.groupby("industry").size().max(), 4)
        self.assertAlmostEqual(i.weight.sum(), 1.0)
        self.assertEqual(i.index[:4].tolist(), ["000", "001", "002", "003"])
        self.assertEqual(r["budget"], 0.75)
        pd.testing.assert_series_equal(j.weight, i.weight * r["budget"])
        self.assertAlmostEqual(j.weight.sum(), r["target"])

    def test_no_eligible_names_means_cash(self):
        p, frame = synthetic()
        p["buyable"].iloc[300] = False
        i, j, r = trend.rotation_plan(p, 300, frame)
        self.assertTrue(i.empty and j.empty)
        self.assertEqual(r["target"], 0)
        self.assertEqual(r["breadth"], 0)

    def test_small_industry_missing_history_and_weak_returns(self):
        p, frame = synthetic(12)
        frame.loc["000", "industry"] = 3
        p["close"].loc[p["close"].index[200], "001"] = np.nan
        p["close"].iloc[300, 2] = 9
        p["eligible"].iloc[300, 6] = False
        frame.loc["007", "Beta"] = np.nan
        p["buyable"].iloc[300, 8] = False
        i, _, r = trend.rotation_plan(p, 300, frame)
        self.assertTrue(
            set(["000", "001", "002", "006", "007", "008"]).isdisjoint(i.index)
        )
        self.assertEqual(r["candidates"], 8)
        self.assertEqual(len(i), 6)
        self.assertAlmostEqual(i.weight.sum(), 0.30)

    def test_industry_medians_before_individual_filter(self):
        p, frame = synthetic(12)
        p["close"].iloc[300, :4] = 9
        x = trend.rank_candidates(p["close"].iloc[180:301], frame)
        self.assertEqual(x.loc["005", "sectorScore"], 0.5)
        self.assertEqual(x.loc["006", "sectorScore"], 1)
        row = x.loc["006"]
        self.assertAlmostEqual(
            row.score, 0.5 * row.momentum + 0.25 * row.sectorScore + 0.25 * row.Beta
        )

    def test_momentum_uses_three_periods(self):
        p, frame = synthetic(12)
        for n in trend.HORIZONS:
            p["close"].iloc[300 - n, 0] = 5
        x = trend.rank_candidates(p["close"].iloc[180:301], frame)
        self.assertAlmostEqual(x.loc["000", "momentum"], 1)
        self.assertAlmostEqual(x.loc["000", "r120"], p["close"].iloc[300, 0] / 5 - 1)

    def test_budget_and_lagged_volatility(self):
        market = pd.Series(np.sin(np.arange(270)) * 0.01)
        market.iloc[-1] = -0.18
        risk = trend.environment(market, 0.49)
        self.assertEqual(risk["budget"], 0.25)
        self.assertEqual(risk["votes"], 0)
        cutoff = market.iloc[:-1].rolling(20).std().dropna().quantile(0.8) * np.sqrt(
            252
        )
        self.assertAlmostEqual(risk["ceiling"], cutoff)
        self.assertEqual(trend.environment(pd.Series([0.001] * 270), 0.5)["budget"], 1)
        with self.assertRaises(ValueError):
            trend.environment(market.iloc[1:], 0.5)

    def test_future_prices_flags_and_returns_do_not_change_signal(self):
        p, frame = synthetic()
        a, b, r = trend.rotation_plan(p, 300, frame)
        p["close"].iloc[301:] *= 5
        p["eligible"].iloc[301:] = False
        p["market"].iloc[301:] = -0.8
        x, y, q = trend.rotation_plan(p, 300, frame)
        pd.testing.assert_frame_equal(a, x)
        pd.testing.assert_frame_equal(b, y)
        self.assertEqual(q, r)


class HoldoutTests(unittest.TestCase):
    @staticmethod
    def report(returns):
        path = pd.Series(
            np.r_[1.0, np.cumprod(1 + np.array(returns))],
            index=pd.bdate_range("2020-01-01", periods=len(returns) + 1),
        )
        return trend.validation_report(dict.fromkeys(trend.BOOKS, path))

    def test_insufficient_history(self):
        report = self.report([0.001] * 252)
        self.assertIsNone(report["test"])
        self.assertFalse(report["blocks"])
        report = self.report([0.001] * 253)
        self.assertIsNone(report["test"]["metrics"]["I"]["annual"])
        self.assertEqual(report["blocks"][0]["days"], 1)

    def test_rebase_excludes_previous_losses_and_counts_tail_once(self):
        report = self.report([0] * 251 + [-0.5] + [0.01] + [0] * 251 + [-0.2])
        self.assertEqual([b["days"] for b in report["blocks"]], [126, 126, 1])
        self.assertFalse(report["blocks"][-1]["complete"])
        v = report["test"]["metrics"]["J"]
        self.assertAlmostEqual(v["total"], 1.01 * 0.8 - 1)
        self.assertAlmostEqual(v["annual"], (1.01 * 0.8) ** (252 / 253) - 1)
        self.assertAlmostEqual(v["drawdown"], -0.2)
        gain = np.prod([1 + b["returns"]["J"] for b in report["blocks"]])
        self.assertAlmostEqual(gain, 1 + v["total"])

    def test_execution_lag_fees_and_latest_signal(self):
        p = dual.prepare(dual.demo(days=365, count=60))
        r = research.run(p)
        x = r["trend"]
        self.assertEqual(x["history"][0]["signal"], r["dates"][0])
        self.assertEqual(x["history"][0]["executed"], r["dates"][1])
        self.assertTrue(all(0 <= v["actual"] <= 1 for v in x["history"]))
        for k in ("I", "J"):
            self.assertEqual([s["bps"] for s in r["stress"][k]], [0, 5, 10, 20])
            self.assertGreater(r["stress"][k][-1]["fees"], r["stress"][k][0]["fees"])
            self.assertAlmostEqual(
                r["stress"][k][0]["total"], r["paths"][k][-1] - 1, places=6
            )
        self.assertAlmostEqual(
            sum(row["scaled"] for row in x["picks"]), x["risk"]["target"]
        )
        json.dumps(r, allow_nan=False)


class UniverseTests(unittest.TestCase):
    def test_hs300_snapshot_and_offline_reuse(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            test_map = {f"sh{600000+i}": "行业" for i in range(300)}
            with patch.object(sources, "index_members", return_value=test_map) as fetch:
                market.members(folder, "hs300", False, "2026-12-14")
                fetch.assert_called_once_with("000300", 300, "2026-12-14")
                self.assertEqual(
                    market.members(folder, "hs300", True, "2026-12-14"), test_map
                )
                with self.assertRaisesRegex(ValueError, "成分数量"):
                    market.members(folder, "zz500", False, "2026-12-14")

    def test_index_adapter_rejects_duplicates(self):
        ak = Mock()
        ak.index_stock_cons_csindex.return_value = pd.DataFrame(
            {
                "成分券代码": ["000001"] * 300,
                "交易所": ["深圳证券交易所"] * 300,
                "日期": ["2026-12-14"] * 300,
                "指数代码": ["000300"] * 300,
            }
        )
        with patch.dict(sys.modules, akshare=ak), self.assertRaisesRegex(
            ValueError, "代码"
        ):
            sources.index_members("000300", 300, "2026-12-14")

    def test_future_constituents_cannot_be_backdated(self):
        ak = Mock()
        ak.index_stock_cons_csindex.return_value = pd.DataFrame(
            {
                "日期": ["2026-12-15"] * 300,
                "指数代码": ["000300"] * 300,
            }
        )
        with patch.dict(sys.modules, akshare=ak), self.assertRaisesRegex(
            ValueError, "日期"
        ):
            sources.index_members("000300", 300, "2026-12-14")

    def test_frozen_snapshot_cannot_be_replaced_by_current_members(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            stocks = market.frozen_etf()
            self.assertEqual(len(set(stocks)), 300)
            now = dict.fromkeys(stocks, "行业")
            now["sz999999"] = "行业"
            with patch.object(sources, "universe", return_value=now):
                pool = market.members(folder, "etf2023", False, "2026-12-14")
            self.assertEqual(set(pool), set(stocks))
            (folder / "etf2023-2026-12-14.json").write_text(json.dumps(now))
            with self.assertRaisesRegex(ValueError, "固定名单"):
                market.members(folder, "etf2023", True, "2026-12-14")


if __name__ == "__main__":
    unittest.main()
