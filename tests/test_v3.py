import datetime as dt
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backtest
import backtest2
import dual
import quotes
import research
import risk_weights as rw
import sim
import v1_daily


class AccountTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        paths = dict(
            ACC="account.json",
            TRD="trades.csv",
            CLOSED="closed.csv",
            NAVF="nav.csv",
            EVENTS="events.log",
        )
        self.enterContext(
            patch.multiple(
                sim,
                SIM=str(root),
                OUT=str(root),
                DATA=str(root),
                GATE_ENABLED=False,
                **{k: str(root / v) for k, v in paths.items()}
            )
        )
        self.enterContext(patch.object(sim, "industry_of", return_value="银行"))
        self.enterContext(patch.object(sim, "limit_pct_of", return_value=0.1))
        self.enterContext(
            patch.object(
                quotes,
                "fetch",
                side_effect=lambda codes: {
                    c: dict(price=10.0, prev_close=10.0, chg=0, name=c) for c in codes
                },
            )
        )
        self.enterContext(
            patch.object(quotes, "freshness_check", return_value=(True, ""))
        )
        self.st = sim.init_account()
        self.code = "sh600000"

    def test_add_to_old_lot(self):
        st, code = self.st, self.code
        self.assertTrue(sim.buy(st, code, 100, sig_date="old")[0])
        st["positions"][code]["buy_date"] = "2024-01-01"
        self.assertTrue(sim.buy(st, code, 200)[0])
        self.assertEqual(sim.snapshot(st)["positions"][0]["avail"], 100)
        self.assertTrue(sim.sell(st, code, 300)[0])
        self.assertEqual(sim.load()["positions"][code]["shares"], 200)
        self.assertFalse(sim.sell(st, code, 200)[0])

    def test_init_and_backup(self):
        sim.buy(self.st, self.code, 100)
        before = Path(sim.ACC).read_bytes()
        with patch.object(sys, "argv", ["v1_daily.py", "--init-account"]), patch.object(
            v1_daily, "log"
        ):
            self.assertEqual(v1_daily.main(), 0)
        self.assertEqual(Path(sim.ACC).read_bytes(), before)
        Path(sim.CLOSED).write_text("closed")
        sim.init_account(reset=True)
        self.assertFalse(Path(sim.CLOSED).exists())
        self.assertEqual(
            next(Path(sim.SIM).glob("backup/*/closed.csv")).read_text(), "closed"
        )

    def test_manual_limit(self):
        self.assertTrue(sim.buy(self.st, self.code, 3000)[0])
        self.assertFalse(sim.buy(self.st, self.code, 2100)[0])

    def test_infeasible(self):
        pd.DataFrame({"代码": [600000, 600001, 600002], "综合分": [3, 2, 1]}).to_csv(
            Path(sim.OUT) / "picks.csv"
        )
        self.assertTrue(sim.rebalance(self.st, position=0.6)[0])
        snap = sim.snapshot(self.st)
        self.assertEqual(snap["n_pos"], 3)
        self.assertLessEqual(snap["pos_ratio"], 15)
        self.assertLessEqual(max(r["weight"] for r in snap["positions"]), 5)

    def test_stale_stock(self):
        with patch.object(sim, "GATE_ENABLED", True):
            q = dict(price=10, chg=0, date="2026-04-10", time="09:30:00")
            self.assertFalse(
                sim._tradable_guard(self.code, "buy", q, dt.datetime(2026, 4, 10, 11))[
                    0
                ]
            )

    def test_cycle(self):
        dates = pd.bdate_range("2025-01-01", periods=21).strftime("%Y-%m-%d")
        self.assertFalse(sim.signal_due(dates[0], dates[19], dates, 20))
        self.assertTrue(sim.signal_due(dates[0], dates[20], dates, 20))

    def test_scan(self):
        with patch.object(v1_daily, "STATE", sim.SIM):
            self.assertTrue(v1_daily.startup_check(dual.CFG)[0])
            with patch.object(v1_daily, "BASE", sim.SIM):
                (Path(sim.SIM) / "example.py").write_text("import easytrader")
                self.assertFalse(v1_daily.startup_check(dual.CFG)[0])


class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = dual.demo(361)
        cls.p = dual.prepare(cls.data)
        cls.frame = dual.scores(cls.p, 300)

    def test_no_future(self):
        changed = self.data.copy()
        later = changed.date > self.p["close"].index[300]
        changed.loc[later, ["open", "high", "low", "close", "benchmark", "volume"]] *= 2
        pd.testing.assert_frame_equal(
            dual.scores(dual.prepare(changed), 300), self.frame
        )

    def test_sleeves(self):
        e = dual.portfolio(self.frame, "E", 3)
        self.assertEqual(e.side.value_counts().to_dict(), dict(Alpha=8, Beta=12))
        self.assertTrue(e.index.is_unique)
        for votes in range(4):
            g = dual.portfolio(self.frame, "G", votes)
            self.assertLessEqual(g.weight.sum(), sum(dual.V3["dynamic"][votes]) + 1e-8)
            self.assertLessEqual(g.groupby("industry").weight.sum().max(), 0.2000001)
            self.assertLessEqual(g.weight.max(), 0.0500001)

    def test_ic_and_small_pool(self):
        ic = pd.DataFrame([[0.9, 0.03, 0.03, 0.04]] * 100)
        for mod in [backtest, backtest2]:
            w = mod.ic_weights(ic, 99)
            self.assertAlmostEqual(w.sum(), 1)
            self.assertLessEqual(w.max(), 0.2500001)
            self.assertIsNone(mod.ic_weights(ic.iloc[:, :3], 99))
        w, status, _ = rw.constrained_weights({"x": 1, "y": 2}, {"x": "a", "y": "a"})
        self.assertEqual(status, "INFEASIBLE")
        self.assertLessEqual(w.max(), 0.05)

    def test_sector_cap(self):
        frame = self.frame.assign(industry="single")
        plan = dual.portfolio(frame, "E", 3)
        self.assertAlmostEqual(plan.weight.sum(), 0.2)

    def test_paths_and_costs(self):
        result = research.run(self.p, pd.Series(1.0, index=self.p["close"].index))
        self.assertEqual(set(result["stats"]), set("ABCDEFGHIJ"))
        self.assertAlmostEqual(
            sum(result["attribution"]), result["paths"]["E"][-1] - 1, places=6
        )
        self.assertLess(result["paths"]["E"][1], 1)
        self.assertGreater(result["stats"]["E"]["fees"], 0)

    def test_blocked_entry(self):
        plan = dual.portfolio(self.frame, "E", 3)
        p = dict(self.p, buyable=self.p["buyable"] & False)
        held = {}
        cash, fees, _ = research.execute(p, 301, plan, held, 1000000)
        self.assertEqual((held, cash, fees), ({}, 1000000, 0))

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            dual.prepare(pd.concat([self.data, self.data.head(1)]))

    def test_future_time(self):
        with patch.object(
            quotes,
            "fetch",
            return_value={"x": {"date": "2026-01-07", "time": "10:30:00"}},
        ):
            self.assertFalse(quotes.freshness_check(now=dt.datetime(2026, 1, 6, 10))[0])


if __name__ == "__main__":
    unittest.main()
