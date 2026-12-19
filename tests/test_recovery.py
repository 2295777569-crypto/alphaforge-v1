"""V4.3 staged recovery, timing, retention and execution checks."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import defense
import outlook
import recovery
import research
import style
from test_blend import prepare_blend


class Reversal(unittest.TestCase):
    def setUp(self):
        self.p = dict(
            market=pd.Series(0.01, index=range(40)),
            style=(None, pd.Series(np.arange(40) + 100.0)),
        )
        self.states = {t: dict(guard=True, breadth=0.5, votes=2) for t in range(20, 32)}

    def test_two_steps_and_reset(self):
        self.states[25]["breadth"] = 0.40
        self.states[26]["breadth"] = 0.39
        self.states[27]["breadth"] = 0.39
        self.states[30]["guard"] = False
        data = recovery.environments(self.p, self.states)
        self.assertEqual(
            [s["stage"] for s in data.values()],
            [10, 30, 30, 30, 60, 60, 60, 10, 10, 30, 0, 10],
        )
        self.assertEqual([t for t, v in data.items() if v["upgrade"]], [21, 24, 29])

    def test_one_index_and_future_excluded(self):
        before = recovery.environments(self.p, self.states)
        self.p["style"][1].iloc[22:] = 50.0
        after = recovery.environments(self.p, self.states)
        self.assertEqual(before[21], after[21])
        self.assertEqual(after[24]["stage"], 30)
        self.p["market"].iloc[23:] = -0.1
        self.assertEqual(recovery.environments(self.p, self.states)[24]["stage"], 10)

    def test_holes_in_confirmation_and_bad_history(self):
        self.states[21]["breadth"] = 0.49
        data = recovery.environments(self.p, self.states)
        self.assertEqual([data[t]["stage"] for t in [22, 23, 25, 26]], [10, 30, 30, 60])
        with self.assertRaises(ValueError):
            recovery.environments(self.p, {1: self.states[20]})
        self.p["market"] = self.p["market"].iloc[1:]
        with self.assertRaises(ValueError):
            recovery.environments(self.p, self.states)

    def test_rebalance_priority_and_two_point_tolerance(self):
        data = recovery.environments(self.p, self.states)
        for key in recovery.BOOKS:
            c = defense.Controller(key, data)
            self.assertEqual(c.signal(21, [1], True)["action"], "调仓")
            self.assertEqual(
                c.signal(21, [1], False)["action"],
                "补仓" if key in ("ST", "LT") else "维持",
            )
            self.assertEqual(c.signal(22, [1], False)["action"], "维持")
            self.assertEqual(
                c.signal(24, [1], False)["budget"], 0.1 if key == "LD" else 0.6
            )
            if key in recovery.STAGED:
                c.actual = 0.28
                self.assertEqual(c.signal(21, [1], False)["action"], "维持")
                c.actual = 0.4
                self.assertEqual(c.signal(21, [1], False)["action"], "减仓")

    def test_extended_retention_excludes_pending(self):
        frame = pd.DataFrame(
            dict(industry=[str(i % 8) for i in range(50)], S=np.arange(50, 0, -1))
        )
        plans = recovery.plans(outlook.Buffered(frame))
        for k, v in plans.items():
            plan = v.select({29, 30, 38, 39, 40}, {38})
            self.assertEqual(len(plan), 20)
            self.assertIn(29, plan.index)
            self.assertEqual(30 in plan.index, k in ["LD", "LT"])
            self.assertEqual(39 in plan.index, k in ["LD", "LT"])
            self.assertNotIn(38, plan.index)
            self.assertNotIn(40, plan.index)


class Trades(unittest.TestCase):
    def setUp(self):
        close = pd.DataFrame(
            10.0, index=pd.bdate_range("2026-01-01", periods=4), columns=list("abcd")
        )
        self.p = dict(
            close=close,
            volume=close.copy(),
            industry=close.astype(str),
            eligible=close.gt(0),
            sellable=close.gt(0),
            buyable=close.gt(0),
        )
        self.stops = style.Stops(close * 0.01)
        self.signal = dict(action="补仓", budget=0.60)

    def test_buy_only_previously_held_and_eligible(self):
        held = {"a": 100, "b": 100, "c": 100}
        self.stops.previous = {"a", "b", "d"}
        self.p["eligible"].loc[self.p["eligible"].index[0], "b"] = False
        cash, fees, _ = research.stop_day(
            self.p, 1, None, held, 997000, self.stops, signal=self.signal
        )
        self.assertEqual(held, dict(a=2800, b=100, c=100))
        self.assertAlmostEqual(self.signal["bought"], 0.027)
        self.assertAlmostEqual(cash + fees, 970000)

    def test_pending_stop_is_not_rebought_or_counted_as_buy(self):
        held = {"a": 100, "b": 100}
        self.stops.peaks["a"] = 15
        self.stops.observe(self.p, 0, held)
        self.p["buyable"].iloc[1, 1] = False
        research.stop_day(self.p, 1, None, held, 998000, self.stops, signal=self.signal)
        self.assertEqual(held, dict(b=100))
        self.assertEqual(self.signal["bought"], 0)

    def test_topup_never_sells_overweight_holding(self):
        held = {"a": 5000, "b": 100}
        self.stops.previous = set(held)
        research.stop_day(self.p, 1, None, held, 949000, self.stops, signal=self.signal)
        self.assertEqual(held, dict(a=5000, b=1000))

    def test_empty_slots_and_locked_extras(self):
        self.assertTrue(
            recovery.top_up({}, set(), set(), pd.Series(dtype=bool), 0.6).empty
        )
        names = list(range(25))
        plan = recovery.top_up(
            dict.fromkeys(names, 100),
            set(names),
            set(),
            pd.Series(True, index=names),
            0.6,
        )
        self.assertEqual(len(plan), 20)
        self.assertAlmostEqual(plan.weight.sum(), 0.6)

    def test_cost_scenario_uses_its_own_next_close_fills(self):
        states = {
            i: dict(guard=True, breadth=0.6, votes=3, stage=v, upgrade=i == 1)
            for i, v in enumerate([10, 30, 30])
        }
        plans = {0: pd.DataFrame(dict(weight=[0.05]), index=["a"])}

        def replay(bps):
            c = defense.Controller("ST", states)
            r = research.stress(self.p, plans, 0, 1e6, bps, self.stops.bands, c)
            return c.history, r

        history, r = replay(0)
        self.assertEqual([v["action"] for v in history], ["调仓", "补仓", "维持"])
        self.assertGreater(history[1]["bought"], 0)
        self.assertEqual(history[1]["executed"], str(self.p["close"].index[2].date()))
        self.assertGreater(replay(20)[1]["fees"], r["fees"])
        self.assertEqual(history, replay(0)[0])


class Integration(unittest.TestCase):
    def test_real_fill_count_is_serializable(self):
        events = [
            dict(stage=30, upgrade=True, action="补仓", bought=np.float64(0.02)),
            dict(stage=60, upgrade=True, action="补仓", bought=np.float64(0)),
        ]
        records = {k: dict(history=events) for k in recovery.STAGED}
        nav = {k: pd.Series([1.0, 1.01, 1.02]) for k in ("基准", "DR", *recovery.BOOKS)}
        report = json.loads(json.dumps(recovery.report(records, nav), allow_nan=False))
        self.assertEqual(report["purchases"]["ST"], {"signals": 2, "filled": 1})
        self.assertAlmostEqual(report["activeReturns"]["LT"], 0.02)

    def test_no_guard_baseline_and_report(self):
        p = prepare_blend()
        p.update(blend=True, sector_rotation=True)
        old = research.run(p)
        p["recovery"] = True
        r = research.run(p)
        for k, nav in old["paths"].items():
            self.assertEqual(nav, r["paths"][k])
        self.assertEqual(r["paths"]["DR"], r["paths"]["ST"])
        self.assertEqual(r["paths"]["LT"], r["paths"]["LD"])
        self.assertEqual(r["recovery"]["activeDays"], 0)
        self.assertIsNone(r["recovery"]["activeReturns"]["ST"])
        for k in recovery.BOOKS:
            self.assertIn(k, r["validation"]["full"]["metrics"])
            self.assertEqual(len(r["stress"][k]), 4)
        r.update(
            demo=True,
            source=dict(cache=False, excluded=0, stocks=60, days=341, rows=60 * 341),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            research.write_report(r, out)
            self.assertTrue(pd.read_csv(out / "recovery_buys.csv").empty)
            self.assertEqual(len(pd.read_csv(out / "defense.csv")), 15 * 40)
            self.assertIn("反转与分批恢复", r["briefing"])


if __name__ == "__main__":
    unittest.main()
