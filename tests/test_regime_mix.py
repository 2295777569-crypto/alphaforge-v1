"""Point-in-time accounting, sleeve limits and V5.0 replay."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import market
import regime_mix as mix
import research
import test_growth


class Coverage(unittest.TestCase):
    def setUp(self):
        self.day = pd.Timestamp("2025-11-20")
        self.frame = pd.DataFrame(
            dict(
                industry="食品",
                GQ=0.8,
                asof=pd.Timestamp("2024-09-30"),
                release=pd.Timestamp("2025-11-01"),
                PARENT_NETPROFIT=1.0,
                MGJYXJJE=1.0,
                DEDUCT_BASIC_EPS=[np.nan, 0.0, -1.0, np.nan],
            ),
            index=list("ABCD"),
        )
        self.finance = pd.DataFrame(
            dict(
                code=list("ABCD"),
                asof=pd.Timestamp("2024-06-30"),
                release=pd.Timestamp("2025-08-15"),
                DEDUCT_BASIC_EPS=[2.0, 1.0, 1.0, -1.0],
            )
        )

    def test_absent_only_and_signed_prior(self):
        f = mix.available(self.frame, self.finance, self.day)
        self.assertEqual(f.borrowed.tolist(), [True, False, False, True])
        self.assertEqual(f.qualified.tolist(), [True, False, False, False])
        self.assertTrue(pd.isna(f.at["A", mix.EPS]))
        self.assertEqual(f.at["A", "epsPeriod"], pd.Timestamp("2024-06-30"))
        self.assertEqual(f.at["A", "eps"], 2.0)

    def test_same_day_not_available_and_no_old_quarters(self):
        self.finance.loc[0, "release"] = self.day
        self.finance.loc[3, "asof"] = pd.Timestamp("2024-03-31")
        self.assertFalse(
            mix.available(self.frame, self.finance, self.day).borrowed.any()
        )

    def test_no_substitution_for_mid_year_or_annual(self):
        self.frame["asof"] = pd.Timestamp("2024-12-31")
        self.finance["asof"] = pd.Timestamp("2024-09-30")
        self.assertFalse(
            mix.available(self.frame, self.finance, self.day).borrowed.any()
        )

    def test_latest_known_revision_and_future_isolation(self):
        known = self.finance.iloc[:1].assign(
            release=self.day - pd.Timedelta(days=1), DEDUCT_BASIC_EPS=-2.0
        )
        future = known.assign(
            release=self.day + pd.Timedelta(days=1), DEDUCT_BASIC_EPS=10.0
        )
        f = mix.available(
            self.frame, pd.concat([self.finance, known, future]), self.day
        )
        self.assertEqual(f.at["A", "eps"], -2.0)
        self.assertFalse(f.at["A", "qualified"])

    def test_first_quarter_uses_only_preceding_year_end(self):
        self.frame["asof"] = pd.Timestamp("2025-03-31")
        self.frame["release"] = pd.Timestamp("2026-05-01")
        self.finance["asof"] = pd.Timestamp("2024-12-31")
        self.finance["release"] = pd.Timestamp("2026-04-16")
        day = pd.Timestamp("2024-12-31") + pd.Timedelta(days=600)
        self.assertTrue(
            mix.available(self.frame, self.finance, day).at["A", "borrowed"]
        )
        self.assertFalse(
            mix.available(self.frame, self.finance, day + pd.Timedelta(days=1)).at[
                "A", "borrowed"
            ]
        )


class Allocation(unittest.TestCase):
    def setUp(self):
        self.f = pd.DataFrame(
            dict(
                industry=[str(x % 10) for x in range(80)],
                GQ=np.linspace(1, 0, 80),
                qualified=np.arange(80) >= 30,
            )
        )

    def test_guard_overrides_votes(self):
        self.assertEqual(mix.regime(3, True), ("防御", 16, 0.1))
        self.assertEqual(
            [mix.regime(n, False)[1:] for n in range(4)],
            [(16, 0.5), (16, 0.5), (10, 0.75), (4, 1.0)],
        )

    def test_independent_holding_priorities_and_cap(self):
        rule = mix.Allocation(self.f, 10, 0.75)
        plan = rule.select({49: 100, 79: 100})
        self.assertEqual(len(plan), 20)
        self.assertEqual(plan.sleeve.eq("screen").sum(), 10)
        self.assertTrue(79 in plan.index and 49 in plan.index)
        self.assertNotIn(79, rule.select({}).index)
        self.assertTrue(plan.index.is_unique and plan.index.is_monotonic_increasing)
        self.assertAlmostEqual(plan.weight.sum(), 0.75)

    def test_shortfall_filled_only_in_mix(self):
        f = self.f.assign(qualified=False)
        self.assertTrue(mix.Allocation(f, 20, 1.0, False).select({}).empty)
        plan = mix.Allocation(f, 16, 0.1).select({49: 100, 50: 100})
        self.assertIn(49, plan.index)
        self.assertNotIn(50, plan.index)
        self.assertEqual(len(plan), 20)
        self.assertAlmostEqual(plan.weight.sum(), 0.1)

    def test_shared_industry_limit(self):
        self.f.loc[30:60, "industry"] = "0"
        plan = mix.Allocation(self.f, 16, 1.0).select({})
        self.assertEqual(len(plan), 20)
        self.assertLessEqual(plan.industry.value_counts().max(), 4)

    def test_external_universe_matches_fixed_selection(self):
        roster = pd.read_csv(ROOT / "data/history1000/selection.csv")
        codes = roster.loc[roster.seen.eq(0) & roster.selected.eq(0), "code"].head(120)
        new = (
            pd.read_csv(ROOT / "data/history_new120/members.csv").codes.iloc[0].split()
        )
        self.assertEqual(sorted(codes), new)
        for folder in ("history", "history500", "history_long", "history1000"):
            old = set(
                " ".join(
                    pd.read_csv(ROOT / "data" / folder / "members.csv").codes
                ).split()
            )
            self.assertTrue(old.isdisjoint(new))


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_growth.Replay.setUpClass()
        p = test_growth.Replay.p
        cls.p = dict(
            p,
            retention=True,
            regime_mix=True,
            shield=(1 + p["market"].fillna(0)).cumprod(),
            focus=p["focus"].assign(DEDUCT_BASIC_EPS=1.0, MGJYXJJE=1.0),
        )
        cls.d = research.run(cls.p)

    def test_missing_prerequisites(self):
        with self.assertRaisesRegex(ValueError, "双策略分配"):
            research.run(dict(self.p, retention=False))

    def test_orders_costs_and_preview(self):
        d = self.d
        report = d["regimeMix"]
        self.assertEqual(len(report["history"]), 3)
        self.assertEqual(report["latest"]["signal"], d["dates"][-1])
        for k in mix.BOOKS:
            orders = [r for r in report["orders"] if r["book"] == k]
            self.assertEqual([v["executed"] for v in orders], d["dates"][1::20])
            self.assertEqual([r["bps"] for r in d["stress"][k]], [0, 5, 10, 20])
            self.assertAlmostEqual(
                sum(r["turnover"] for r in orders), d["stats"][k]["turnover"]
            )
            self.assertIn(k, d["validation"]["full"]["metrics"])
        np.testing.assert_allclose(d["paths"]["S50"], d["paths"]["RP50"])

    def test_exports_and_menu(self):
        self.assertEqual(
            list(market.SCOPE)[56:61],
            ["regime", "regime500", "regime-cycle", "regime-test", "regime-new"],
        )
        d = dict(
            self.d,
            demo=True,
            source=dict(cache=False, excluded=[], stocks=60, days=361, rows=21600),
        )
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            research.write_report(d, out)
            self.assertIn("市场状态与双策略分配", d["briefing"])
            self.assertEqual(len(pd.read_csv(out / "regime.csv")), 3)
            self.assertEqual(len(pd.read_csv(out / "regime_orders.csv")), 15)
            self.assertTrue(pd.read_csv(out / "regime_sources.csv").empty)
            self.assertTrue(
                pd.read_csv(out / "regime_latest.csv").signal.eq(d["dates"][-1]).all()
            )


if __name__ == "__main__":
    unittest.main()
