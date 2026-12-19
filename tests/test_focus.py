"""Causality, portfolio construction and reporting checks for V4.5."""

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
import focus
import learning
import market
import quality
import quality_data
import research
import trend


class Selection(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            dict(
                Alpha=np.arange(40),
                Beta=-np.arange(40),
                industry=[str(i % 10) for i in range(40)],
            ),
            index=[str(i) for i in range(40)],
        )
        self.rule = focus.Buffer(self.frame, 0.75)

    def test_split_ties(self):
        y = pd.Series([2] * 7 + [1] * 4 + [0] * 30)
        truth = focus.target(y)
        self.assertEqual(truth.sum(), 8)
        self.assertEqual(truth.iloc[7:11].tolist(), [0.25] * 4)
        self.assertAlmostEqual(focus.evaluate(y.index[:8], y, truth)[1], 7.25 / 8)
        self.assertEqual(focus.evaluate(y.index[:8], y.iloc[1:], truth), (None, None))

    def test_no_holding_matches_fr(self):
        plan = self.rule.select({})
        ref = dual.portfolio(self.frame, "E", 0)
        self.assertEqual(plan.index.tolist(), ref.index.tolist())
        np.testing.assert_allclose(plan.weight, ref.weight * 0.75)

    def test_buffer_boundaries(self):
        plan = self.rule.select({"28": 100, "27": 100, "17": 100, "18": 100})
        self.assertEqual(plan.side.value_counts().to_dict(), {"Alpha": 8, "Beta": 12})
        self.assertEqual(plan.at["28", "side"], "Alpha")
        self.assertEqual(plan.at["17", "side"], "Beta")
        self.assertFalse({"27", "18"} & set(plan.index))
        self.assertFalse(plan.index.has_duplicates)
        self.assertLessEqual(plan.weight.sum(), 0.75 + 1e-12)
        self.assertLessEqual(
            plan.groupby("industry").weight.sum().max(),
            dual.RISK["industry_cap"] * 0.75 + 1e-12,
        )

    def test_remove_alpha_before_beta(self):
        self.frame["Beta"] = self.frame.Alpha
        plan = self.rule.select({"14": 100})
        self.assertEqual(plan.at["14", "side"], "Beta")
        self.assertEqual(len(plan), 20)

    def test_missing_beta_stays_cash(self):
        self.frame["Beta"] = np.nan
        plan = self.rule.select({"4": 100})
        self.assertEqual(len(plan), 8)
        self.assertAlmostEqual(plan.weight.sum(), 0.30)

    def test_finance_boundary(self):
        day = pd.Timestamp("2025-01-01")
        fin = pd.DataFrame(
            dict(
                code=list("ABCD"),
                release=day - pd.to_timedelta([1, 0, 1, 1], unit="D"),
                asof=day - pd.to_timedelta([600, 490, 601, 0], unit="D"),
            )
        )
        self.assertEqual(quality.known_finance(fin, day).index.tolist(), ["A"])

    def test_finance_only_never_fetches_flow(self):
        dates = pd.bdate_range("2020-01-01", periods=481)
        with tempfile.TemporaryDirectory() as root, patch.object(
            quality_data, "request", return_value=[]
        ) as fetch, patch.object(
            quality_data, "normalize", return_value=pd.DataFrame({"row": [1]})
        ):
            df = quality_data.load(
                Path(root), ["sh600001"], dates, [300, 480], finance_only=True
            )
            self.assertTrue(len(df) > 0)
            self.assertTrue(
                all(c.args[0] == quality_data.FINANCE for c in fetch.call_args_list)
            )
            for path in Path(root).glob("*/*.json"):
                path.rename(path.with_name("v41-" + path.name))
            cached = quality_data.load(
                Path(root),
                ["sh600001"],
                dates,
                [300, 480],
                offline=True,
                finance_only=True,
            )
            pd.testing.assert_frame_equal(cached, df)


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = cls.p = dual.prepare(dual.demo(days=501, count=60))
        dates = p["close"].index
        nums = np.arange(60)
        p["focus"] = pd.DataFrame(
            dict(
                code=p["close"].columns,
                asof=dates[300] - pd.DateOffset(days=380),
                release=dates[299],
                YSTZ=nums,
                SJLTZ=nums,
            )
        )
        cls.result = research.run(p)

    def test_budget_and_dates(self):
        data = self.result["focus"]
        self.assertEqual(len(data["history"]), 10)
        self.assertEqual(len(data["evaluation"]), 2)
        self.assertFalse(data["history"][6]["coefficients"])
        self.assertTrue(data["history"][7]["coefficients"])
        for row, original in zip(data["history"], self.result["learning"]["history"]):
            self.assertEqual(row["asOf"], original["asOf"])
            self.assertLessEqual(row["asOf"] or "", row["signal"])
            self.assertEqual(row["budget"], (1 + sum(row["checks"])) / 4)
            self.assertLessEqual(row["target"], row["budget"] + 1e-10)
            self.assertTrue(set(row["extra"]) <= set(row["selected"]))
            self.assertEqual(len(set(row["selected"])), 20)
        self.assertEqual(data["history"][0]["retained"], 0)
        self.assertEqual(data["history"][0]["sectors"], 10)
        for k in ("E", "MG"):
            self.assertEqual(
                data["summary"][k]["spread"],
                self.result["learning"]["summary"][k]["topMean"],
            )

    def test_future_changes_cannot_revise_orders(self):
        p = self.p
        signals = {t: dual.scores(p, t) for t in range(300, 500, 20)}
        risks = {t: trend.rotation_plan(p, t, f)[2] for t, f in signals.items()}
        risks[500] = risks[480]
        cutoff = 460
        prices = p["close"].copy()
        prices.iloc[cutoff + 1 :] = prices.iloc[cutoff + 1 :, ::-1].values
        new = p["focus"].assign(
            release=prices.index[cutoff + 1],
            asof=prices.index[cutoff - 10],
            YSTZ=-p["focus"].YSTZ,
        )
        changed = dict(p, close=prices, focus=pd.concat([p["focus"], new]))
        study = focus.Study(changed, risks)
        learning.rolling(changed, signals, dual.scores(p, 500), study=study)
        for row, old in zip(study.history[:9], self.result["focus"]["history"]):
            for k in row:
                self.assertEqual(row[k], old[k])
        self.assertNotEqual(
            study.history[9]["coefficients"],
            self.result["focus"]["history"][9]["coefficients"],
        )
        for t, books in study.plans.items():
            pd.testing.assert_series_equal(
                books["FC"].weight * risks[t]["budget"], books["FR"].weight
            )

    def test_stress_and_defaults(self):
        for k in focus.BOOKS:
            self.assertEqual(
                [v["bps"] for v in self.result["stress"][k]], [0, 5, 10, 20]
            )
            self.assertIn(k, self.result["validation"]["full"]["metrics"])
            self.assertEqual(
                self.result["stress"][k][0]["turnover"],
                self.result["stats"][k]["turnover"],
            )
            self.assertTrue(all(v["turnover"] > 0 for v in self.result["stress"][k]))
        self.assertEqual(
            self.result["paths"]["E"][:141], self.result["paths"]["FT"][:141]
        )
        self.assertEqual(
            self.result["paths"]["E"][:141], self.result["paths"]["FC"][:141]
        )

    def test_export(self):
        self.assertEqual(
            list(market.SCOPE)[36:40],
            ["focus", "focus500", "focus-cycle", "focus-test"],
        )
        d = dict(
            self.result,
            demo=True,
            source=dict(cache=False, excluded=[], stocks=60, days=501, rows=30060),
        )
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            research.write_report(d, out)
            self.assertIn(
                "前八名、行业与仓位",
                json.loads((out / "results.json").read_text())["briefing"],
            )
            for file, n in [("focus", 10), ("focus_top8", 2), ("focus_latest", 20)]:
                self.assertEqual(len(pd.read_csv(out / (file + ".csv"))), n)


if __name__ == "__main__":
    unittest.main()
