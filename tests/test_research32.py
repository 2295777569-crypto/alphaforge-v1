"""Regression checks for reporting boundaries and the adaptive research sleeve."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import diagnostics as diag
from dual import ALPHA_FEATURES, demo, prepare, scores, portfolio
import research


class WindowTests(unittest.TestCase):
    def test_exactly_one_year_and_short_history(self):
        nav = pd.Series(
            np.linspace(1, 1.2, 253), index=pd.bdate_range("2023-01-02", periods=253)
        )
        out = diag.annual_windows(nav, 0.2)
        self.assertEqual(out["windows"], 1)
        self.assertEqual(out["hit"], 1.0)
        self.assertAlmostEqual(out["latest"], 0.2)
        self.assertIsNone(diag.annual_windows(nav.iloc[:-1], 0.2)["hit"])

    def test_year_boundaries(self):
        days = pd.bdate_range("2022-12-30", "2024-01-02")
        daily = pd.Series(1.0, index=days)
        daily.loc["2023-01-02"] = 1.25
        daily.loc["2024-01-02"] = 0.6
        out = diag.annual_windows(daily.cumprod(), 0.22)
        self.assertEqual([v["hit"] for v in out["years"]], [True, None])
        self.assertAlmostEqual(out["years"][0]["total"], 0.25)

    def test_rank_ic_excludes_open_windows_and_uses_t_plus_one(self):
        close = pd.DataFrame(1.0, index=range(42), columns=range(30))
        close.iloc[0] = np.arange(1, 31) * 3
        close.iloc[21] = np.arange(1, 31)
        frame = pd.DataFrame({k: np.arange(30) for k in diag.NAMES})
        ic = diag.matured_ic(close, {0: frame, 20: frame, 40: frame})
        self.assertEqual(list(ic.index), [21, 41])
        self.assertAlmostEqual(ic.iloc[0].Alpha, 1.0)
        self.assertAlmostEqual(ic.iloc[1].Alpha, -1.0)
        short = diag.matured_ic(close, {0: frame.iloc[:29]})
        self.assertTrue(short.isna().all().all())

    def test_future_ic_never_changes_weights(self):
        ic = pd.DataFrame(0.0, index=range(16), columns=ALPHA_FEATURES)
        ic.iloc[:, 0] = 0.1
        self.assertEqual(diag.adaptive_weights(ic, 4).nunique(), 1)
        known = diag.adaptive_weights(ic, 8)
        self.assertGreater(known.iloc[0], known.iloc[-1])
        self.assertAlmostEqual(known.sum(), 1)
        ic.iloc[9:] = -0.8
        pd.testing.assert_series_equal(known, diag.adaptive_weights(ic, 8))

    def test_rotation_uses_previous_membership(self):
        ret = pd.DataFrame(0.0, index=range(61), columns=list("abcdef"))
        ret.loc[60, "a"] = 0.3
        industries = pd.DataFrame([["X"] * 3 + ["Y"] * 3] * 61, columns=ret.columns)
        industries.loc[60, "a"] = "Y"
        p = dict(ret=ret, industry=industries, eligible=ret.notna(), market=ret.b)
        rotation = diag.rotation(p)
        self.assertAlmostEqual(rotation.loc["X", "recent"], 0.1)
        self.assertEqual(rotation.loc["Y", "recent"], 0)
        p["eligible"].loc[59, "b"] = False
        self.assertNotIn("X", diag.rotation(p).index)

    def test_health_and_missing_prices(self):
        r = np.linspace(-0.01, 0.01, 60)
        ret = pd.DataFrame(dict(x=r, y=r * 2))
        p = dict(ret=ret, industry=pd.DataFrame([dict(x="A", y="B")]))
        w = pd.Series(dict(x=0.04, y=0.04))
        out = diag.risk_profile(p, w)
        self.assertEqual(out["health"], 75)
        self.assertEqual(out["rows"][0]["code"], "y")
        self.assertAlmostEqual(sum(row["risk"] for row in out["rows"]), 1)
        self.assertAlmostEqual(out["pair"][2], 1.0)
        ret.loc[0, "x"] = np.nan
        self.assertIsNone(diag.risk_profile(p, w)["health"])
        self.assertIsNone(diag.risk_profile(p, w * 0)["health"])

    def test_compare_actual_vs_no_trade_with_fee(self):
        prices = pd.DataFrame(
            dict(a=[10.0, 11.0, 12.0], b=[10.0, 9.0, 11.0]),
            index=pd.bdate_range("2025-01-01", periods=3),
        )
        # 1000 yuan equity, 10 yuan cost deducted at execution.
        snapshots = [(0, {"a": 100}, 0, {"b": 90}, 90, 10)]
        row = diag.rebalance_review(prices, snapshots)[0]
        self.assertAlmostEqual(row["before"]["total"], 0.20)
        self.assertAlmostEqual(row["after"]["total"], 0.08)
        self.assertAlmostEqual(row["after"]["drawdown"], -0.10)
        prices.iloc[1, 0] = np.nan
        self.assertTrue(diag.rebalance_review(prices, snapshots)[0]["missing"])


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = demo(481)
        cls.p = prepare(cls.data)
        cls.result = research.run(cls.p)

    def test_h_warmup_and_post_activation(self):
        result = self.result
        # First completed label at 321, sixth at 421, next decision at 440.
        self.assertEqual(result["comparison"]["start"], result["dates"][140])
        self.assertEqual(result["paths"]["E"][:141], result["paths"]["H"][:141])
        self.assertAlmostEqual(sum(v["weight"] for v in result["factors"][:-1]), 1.0)
        self.assertEqual(len(result["stress"]["H"]), 4)
        self.assertAlmostEqual(
            result["comparison"]["H"]["total"],
            result["paths"]["H"][-1] / result["paths"]["H"][140] - 1,
            places=6,
        )

    def test_future_market_data_cannot_change_past(self):
        changed = self.data.copy()
        future = changed.date > self.p["close"].index[450]
        changed.loc[
            future, ["open", "high", "low", "close", "benchmark", "volume"]
        ] *= 2
        result = research.run(prepare(changed))
        for key in ["H", "I", "J"]:
            self.assertEqual(
                self.result["paths"][key][:151], result["paths"][key][:151]
            )

    def test_holdings_and_target_do_not_change_model(self):
        shares = {self.p["close"].columns[0]: 100}
        changed = research.run(self.p, target=0.25, holdings=(shares, 2500.0))
        self.assertEqual(self.result["paths"], changed["paths"])
        self.assertEqual(self.result["picks"], changed["picks"])
        self.assertTrue(changed["external"])
        self.assertEqual(changed["before"]["count"], 1)
        self.assertIsNone(changed["before"]["health"])
        self.assertEqual(changed["target"], 0.25)

    def test_explanations_match_scores(self):
        parts = {}
        frame = scores(self.p, 480, contributions=parts)
        plan = portfolio(frame, "E", 3)
        why = diag.selection_reasons(plan, parts)
        self.assertEqual(why, self.result["explanations"])
        for reason, (_, row) in zip(why, plan.iterrows()):
            self.assertAlmostEqual(reason["score"], row[row.side])
            self.assertTrue(reason["reason"])
        self.assertEqual([i["rank"] for i in why].count(1), 2)

    def test_holdings_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "holdings.csv"
            prices = pd.Series({"000001": 10.0})
            f.write_text("code,shares\n000001,100\n")
            self.assertEqual(
                research.read_holdings(f, 50.0, prices), ({"000001": 100}, 50.0)
            )
            for sample in [
                "000001,1.2",
                "000001,-5",
                "000002,20",
                "000001,20\n000001,30",
            ]:
                f.write_text("code,shares\n" + sample)
                with self.assertRaises(ValueError):
                    research.read_holdings(f, 0, prices)

    def test_as_of_daily_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "assets").mkdir()
            (root / "v3_dashboard.html").write_text(
                (ROOT / "v3_dashboard.html").read_text(encoding="utf8"), encoding="utf8"
            )
            (root / "assets/echarts.min.js").write_text("/*test*/")
            d = self.data.copy()
            d.loc[d.code == "DEMO000", "code"] = "</script>"
            d.to_csv(root / "history.csv", index=False)
            cutoff = self.p["close"].index[360].date().isoformat()
            argv = [
                "research.py",
                "--csv",
                str(root / "history.csv"),
                "--as-of",
                cutoff,
                "--target",
                "23",
            ]
            with patch.object(research, "ROOT", root), patch.object(
                sys, "argv", argv
            ), contextlib.redirect_stdout(io.StringIO()):
                research.main()
            folder = root / "output/v3/archive" / cutoff
            output = json.loads((folder / "results.json").read_text(encoding="utf8"))
            self.assertEqual(output["target"], 0.23)
            self.assertEqual(output["dates"][-1], cutoff)
            self.assertEqual(output["source"]["days"], 361)
            self.assertIsNone(output["comparison"])
            self.assertEqual(
                (folder / "daily" / (cutoff + ".md")).read_text(encoding="utf8"),
                output["briefing"],
            )
            html = (folder / "index.html").read_text(encoding="utf8")
            self.assertNotIn("assets/research-demo.js", html)
            self.assertNotIn('"</script>"', html)
            self.assertFalse((root / "state").exists())


if __name__ == "__main__":
    unittest.main()
