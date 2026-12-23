"""Executable exit and risk allocation checks for V5.3."""

import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import market
import research
import risk_budget as rb
import test_growth


class Weights(unittest.TestCase):
    def test_bands_and_no_future(self):
        r = pd.DataFrame(dict(a=[0.02, -0.02] * 14, b=0.001, c=[0.15, -0.15] * 14))
        v = r * 0 + 1
        v.loc[:4, "a"] = 0
        b = rb.distances(dict(ret=r, volume=v))
        self.assertEqual(b.at[18, "a"], 0.18)
        self.assertAlmostEqual(b.at[19, "a"], 4 * r.a.iloc[5:20].std())
        self.assertEqual(b.at[19, "b"], 0.06)
        self.assertEqual(b.at[19, "c"], 0.18)
        r.loc[20:, :] = 10
        pd.testing.assert_frame_equal(
            b.iloc[:20], rb.distances(dict(ret=r, volume=v)).iloc[:20]
        )

    def test_budget_and_cash_control(self):
        plan = pd.DataFrame(dict(weight=[0.05, 0.05, 0.05], industry="I"))
        f = rb.size(plan, pd.Series([0.06, 0.1, 0.18]))
        np.testing.assert_allclose(f.budget, [0.05, 0.05, 0.005 / 0.18])
        self.assertTrue((f.budget * f.distance <= 0.005 + 1e-12).all())
        self.assertAlmostEqual(
            rb.targets(f, "BC").weight.sum(), rb.targets(f, "BX").weight.sum()
        )
        self.assertEqual(rb.targets(f, "BC").weight.nunique(), 1)
        self.assertEqual(rb.targets(f, "BT").weight.tolist(), plan.weight.tolist())
        self.assertEqual(len(rb.targets(f.iloc[:0], "BV")), 0)

    def test_roster(self):
        r = pd.read_csv(ROOT / "data/history1000/selection.csv")

        def members(name):
            return set(
                " ".join(
                    pd.read_csv(ROOT / "data" / name / "members.csv").codes
                ).split()
            )

        fourth = members("history_fourth120")
        self.assertEqual(
            fourth, set(r.loc[r.seen.eq(0) & r.selected.eq(0), "code"].iloc[360:480])
        )
        for name in [
            "history",
            "history_long",
            "history500",
            "history1000",
            "history_new120",
            "history_next120",
            "history_third120",
        ]:
            self.assertTrue(fourth.isdisjoint(members(name)))
        self.assertEqual(
            fourth
            - set(pd.read_csv(ROOT / "data/history_fourth120/industries.csv").code),
            {"sh600636", "sz002435", "sz002717"},
        )

    def test_delisting_narrow_exception(self):
        d = pd.DataFrame(
            {k: [4.51, 2.50] for k in market.PRICES},
            index=pd.to_datetime(["2026-04-29", "2026-06-01"]),
        ).assign(volume=10)
        market.validate(d, "sh600636", historical=True, days=2)
        for data, code in [(d * 1.01, "sh600636"), (d, "sh600635")]:
            with self.assertRaises(ValueError):
                market.validate(data, code, historical=True, days=2)


class Exits(unittest.TestCase):
    def setUp(self):
        days = pd.bdate_range("2024-01-02", periods=6)
        c = pd.DataFrame(
            dict(A=[100.0, 112.0, 106.0, 90.0, 80.0, 75.0], B=40.0), index=days
        )
        self.p = dict(
            close=c,
            volume=c * 0 + 1,
            sellable=c.gt(0),
            buyable=c.gt(0),
            industry=c.astype(str),
        )
        self.bands = c * 0 + 0.10
        self.s = rb.Trailing(self.bands, True)
        self.held = {"A": 100}

    def trigger(self):
        for i in range(3):
            self.s.observe(self.p, i, self.held)
        return self.s.events[0]

    def test_trigger_tightens_at_twelve_percent(self):
        e = self.trigger()
        self.assertTrue(e["tight"])
        self.assertAlmostEqual(e["level"], 106.4)
        self.assertEqual(e["status"], "待卖出")
        self.assertEqual(self.held, {"A": 100})
        plain = rb.Trailing(self.bands, False)
        for i in range(3):
            plain.observe(self.p, i, self.held)
        self.assertFalse(plain.events)

    def test_wider_volatility_cannot_lower_line(self):
        self.bands.iloc[2:] = 0.18
        e = self.trigger()
        self.assertAlmostEqual(e["level"], 106.4)
        self.assertAlmostEqual(e["band"], 0.09)

    def test_no_volume_no_signal(self):
        self.p["volume"].iat[2, 0] = 0
        for i in range(3):
            self.s.observe(self.p, i, self.held)
        self.assertFalse(self.s.pending)
        self.s.observe(self.p, 3, self.held)
        self.assertFalse(self.s.events[0]["executed"])

    def test_locked_exit_no_rebuy_on_fill(self):
        e = self.trigger()
        self.p["sellable"].iat[3, 0] = False
        plan = pd.DataFrame(dict(weight=[0.05], industry="I"), index=["A"])
        cash, fees, _ = research.stop_day(self.p, 3, plan, self.held, 250000, self.s)
        self.assertEqual((cash, fees, e["delays"]), (250000, 0, 1))
        cash, fees, _ = research.stop_day(self.p, 4, plan, self.held, cash, self.s)
        self.assertFalse(self.held)
        self.assertEqual(e["price"], 80)
        self.assertEqual(e["executed"], "2024-01-08")
        self.assertAlmostEqual(cash, 258000 - fees)
        self.assertFalse(self.s.entries)
        research.stop_day(self.p, 5, plan, self.held, cash, self.s)
        self.assertEqual(self.s.entries["A"], 75)

    def test_swap_pending_and_fees(self):
        e = self.trigger()
        day = self.p["close"].index[3]
        self.p["swaps"] = {day: [("A", "B", 2)]}
        cash = research.settle(self.p, 3, self.held, 0)
        cash, fees, _ = research.stop_day(self.p, 3, None, self.held, cash, self.s, 20)
        self.assertEqual((e["sellCode"], e["shares"]), ("B", 200))
        self.assertAlmostEqual(fees, research.fee_of(8000, "sell") + 16)
        self.assertAlmostEqual(cash + fees, 8000)
        self.assertFalse(self.held)
        self.assertFalse(self.s.entries)

    def test_settlement_removes_order(self):
        e = self.trigger()
        self.p["settlements"] = {self.p["close"].index[3]: ["A"]}
        cash = research.settle(self.p, 3, self.held, 0)
        research.stop_day(self.p, 3, None, self.held, cash, self.s)
        self.assertEqual(e["status"], "已结算")
        self.assertFalse(self.s.pending)

    def test_partial_changes_keep_peak(self):
        self.s.observe(self.p, 0, self.held)
        self.s.observe(self.p, 1, {"A": 200})
        self.s.observe(self.p, 2, {"A": 100})
        self.assertEqual(self.s.events[0]["shares"], 100)
        self.assertEqual(self.s.entries["A"], 100)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_growth.Replay.setUpClass()
        p = test_growth.Replay.p
        caps, n = p["growth"]
        cls.p = dict(
            p,
            neutral=True,
            regime_mix=True,
            retention=True,
            expect=True,
            risk_budget=True,
            shield=(1 + p["market"].fillna(0)).cumprod(),
            focus=p["focus"].assign(DEDUCT_BASIC_EPS=1.0, MGJYXJJE=1.0),
            growth=(caps, n.assign(lower=n.growth - 1, upper=n.growth + 1)),
        )
        cls.d = research.run(cls.p)

    def test_require_pd(self):
        with self.assertRaisesRegex(ValueError, "PD"):
            research.run(dict(self.p, expect=False))

    def test_bps_rosters_stay_separate(self):
        study = rb.Study(self.p)
        codes = self.p["close"].columns[:2]
        base = pd.DataFrame(dict(industry="I", weight=0.05), index=codes)
        study.capture(0, 300, base)
        study.capture(5, 300, base.iloc[:1])
        self.assertEqual(len(study.allocations), 2)
        for k in rb.BOOKS:
            self.assertEqual(list(study.plans(k, 0)[300].index), list(codes))
            self.assertEqual(list(study.plans(k, 5)[300].index), list(codes[:1]))

    def test_reference_roster(self):
        d = self.d
        r = d["riskBudget"]
        for order in d["expect"]["orders"]:
            if order["book"] == "PD":
                self.assertEqual(
                    order["codes"].split(),
                    [
                        v["code"]
                        for v in r["allocations"]
                        if v["signal"] == order["signal"]
                    ],
                )
        self.assertEqual(
            [x["code"] for x in r["picks"]],
            [x["code"] for x in d["expect"]["picks"] if x["book"] == "PD"],
        )

    def test_exposure_costs_and_trade_dates(self):
        d = self.d
        r = d["riskBudget"]
        for k in rb.ALL:
            self.assertEqual(len(r["exposure"][k]), len(d["dates"]) - 1)
            orders = [o for o in r["orders"] if o["book"] == k]
            for row in orders:
                self.assertEqual(row["regular"], row["signal"] is not None)
            self.assertAlmostEqual(
                sum(o["fees"] for o in orders), d["stats"][k]["fees"]
            )
            self.assertAlmostEqual(
                sum(o["turnover"] for o in orders), d["stats"][k]["turnover"]
            )
            self.assertEqual(
                [o["executed"] for o in orders if o["regular"]], d["dates"][1::20]
            )
            self.assertEqual([o["bps"] for o in d["stress"][k]], [0, 5, 10, 20])
        for e in r["events"]:
            self.assertLessEqual(e["close"], e["level"] + 1e-12)
            if e["executed"]:
                self.assertGreater(e["executed"], e["signal"])

    def test_replay_at_zero_added_cost(self):
        d = self.d
        r = d["riskBudget"]
        distances = rb.distances(self.p)
        allocations = pd.DataFrame(r["allocations"])
        for k in rb.BOOKS:
            plans = {}
            for day, group in allocations.groupby("signal"):
                f = group.set_index("code")
                f["distance"] = distances.loc[day, f.index]
                plans[300 + d["dates"].index(day)] = rb.targets(
                    rb.size(f, f.distance), k
                )
            case = research.stress(
                self.p,
                plans,
                300,
                research.CFG["backtest"]["start_cash"],
                0,
                capture=True,
                exits=rb.Study(self.p).exits(k),
            )
            np.testing.assert_allclose(case["nav"], d["paths"][k], atol=1e-7)

    def test_menu_and_exports(self):
        self.assertEqual(
            list(market.SCOPE)[76:85],
            [
                "risk",
                "risk500",
                "risk-cycle",
                "risk-test",
                "risk-new",
                "risk-next",
                "risk-all",
                "risk-third",
                "risk-fourth",
            ],
        )
        d = dict(
            self.d,
            demo=True,
            source=dict(cache=False, excluded=[], stocks=60, days=361, rows=21660),
        )
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            research.write_report(d, out)
            self.assertIn("个股风险预算与动态退出", d["briefing"])
            for k in ["allocations", "orders", "windows", "picks", "events", "current"]:
                self.assertEqual(
                    len(pd.read_csv(out / ("risk_" + k + ".csv"))),
                    len(d["riskBudget"][k]),
                )
            self.assertEqual(
                len(pd.read_csv(out / "risk_exposure.csv")), len(d["dates"]) - 1
            )


if __name__ == "__main__":
    unittest.main()
