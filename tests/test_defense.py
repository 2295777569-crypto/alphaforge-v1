"""Offline tests for V3.9 budgets, execution constraints and replay isolation."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import defense
import dual
import quality
import research
import style


class Conditions(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2020-01-01", periods=320)
        x = np.arange(320)
        close = pd.DataFrame(dict(a=100 + x, b=500 - x, c=500 - x), index=dates)
        self.p = dict(
            close=close,
            market=pd.Series(np.sin(x) * 0.01, index=dates),
            volume=close.copy(),
            members=close.gt(0),
        )

    def test_no_future_and_current_membership(self):
        p = self.p
        a = defense.environments(p, 300)[300]
        self.assertAlmostEqual(a["breadth"], 1 / 3)
        p["close"].iloc[301:] = 1
        p["market"].iloc[301:] = 1
        self.assertEqual(a, defense.environments(p, 300)[300])
        p["members"].iloc[300, 2] = False
        b = defense.environments(p, 300)[300]
        self.assertEqual(b["votes"], a["votes"] + 1)
        p["volume"].iloc[300, 1] = 0
        self.assertEqual(defense.environments(p, 300)[300]["breadth"], 1.0)

    def test_threshold_excludes_current_volatility(self):
        a = defense.environments(self.p, 300)[300]
        self.p["market"].iloc[300] = 0.3
        b = defense.environments(self.p, 300)[300]
        self.assertEqual(a["ceiling"], b["ceiling"])
        self.assertGreater(b["volatility"], a["volatility"])

    def test_missing_breadth_or_history_fails_closed(self):
        with self.assertRaises(ValueError):
            defense.environments(self.p, 200)
        self.p["members"].iloc[304] = False
        with self.assertRaises(ValueError):
            defense.environments(self.p, 300)


class Budgets(unittest.TestCase):
    def test_all_tiers(self):
        self.assertEqual(
            [defense.budget("U", v, 0) for v in range(4)], [0.3, 0.3, 1.0, 1.0]
        )
        self.assertEqual(
            [defense.budget("V", v, 0) for v in range(4)], [0.1, 0.3, 0.65, 1.0]
        )
        self.assertEqual(
            [defense.budget("W", 3, -d) for d in [0.05999, 0.06, 0.10, 0.13]],
            [1.0, 0.5, 0.2, 0.0],
        )
        self.assertEqual(defense.budget("W", 0, -0.10), 0.10)
        self.assertEqual(defense.budget("V", 3, -0.14), 1.0)

    def test_peak_expires_without_forcing_a_purchase(self):
        control = defense.Controller("W", {1: dict(votes=3)})
        nav = [1] + [0.86] * 119
        control.actual = 0.001
        self.assertEqual(control.signal(1, nav, False)["action"], "减仓")
        recovered = control.signal(1, nav + [0.86], False)
        self.assertEqual(recovered["budget"], 1.0)
        self.assertEqual(recovered["action"], "维持")

    def test_tolerance_and_regular_review(self):
        control = defense.Controller("V", {0: dict(votes=1)})
        control.actual = 0.32
        self.assertEqual(control.signal(0, [1], False)["action"], "维持")
        control.actual = 0.321
        self.assertEqual(control.signal(0, [1], False)["action"], "减仓")
        self.assertEqual(control.signal(0, [1], True)["action"], "调仓")

    def test_shared_plan_immutable(self):
        plan = pd.DataFrame(dict(weight=[0.05, 0.04]))
        scaled = defense.target(plan, dict(budget=0.30), {}, None, 0)
        self.assertAlmostEqual(scaled.weight.sum(), 0.027)
        self.assertAlmostEqual(plan.weight.sum(), 0.09)


class Trading(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2025-01-06", periods=4)
        c = pd.DataFrame(10.0, index=dates, columns=["a", "b"])
        self.p = dict(
            close=c,
            volume=c.copy(),
            industry=c.astype(str),
            buyable=c.gt(0),
            sellable=c.gt(0),
        )
        self.stops = style.Stops(c * 0.01)
        self.signal = dict(budget=0.3, action="减仓")

    def test_trim_proportional_and_locked_sale(self):
        held = dict(a=1000, b=2000)
        self.p["sellable"].iloc[1, 0] = False
        cash, paid, turn = research.stop_day(
            self.p, 1, None, held, 0, self.stops, signal=self.signal
        )
        self.assertEqual(held, dict(a=1000, b=600))
        self.assertAlmostEqual(cash + paid, 14000)
        self.assertAlmostEqual(turn, 14000 / 60000)
        research.stop_day(
            self.p,
            2,
            None,
            held,
            cash,
            self.stops,
            signal=dict(budget=0, action="减仓"),
        )
        self.assertFalse(held)

    def test_stop_first_and_no_repurchase(self):
        held = dict(a=1000, b=200)
        self.stops.peaks["a"] = 13
        self.stops.observe(self.p, 0, held)
        research.stop_day(self.p, 1, None, held, 0, self.stops, signal=self.signal)
        self.assertEqual(held, dict(b=200))
        self.assertEqual(self.stops.events[0]["executed"], "2025-01-07")

    def test_next_close_and_separate_cost_scenarios(self):
        plans = {0: pd.DataFrame(dict(weight=[0.05]), index=["a"])}
        states = {i: dict(votes=v) for i, v in enumerate([3, 0, 3])}

        def replay(bps):
            mgr = defense.Controller("W", states)
            r = research.stress(self.p, plans, 0, 1e6, bps, self.stops.bands, mgr)
            return mgr.history, r

        history, r = replay(0)
        self.assertEqual([v["budget"] for v in history], [1.0, 0.1, 1.0])
        self.assertEqual(history[0]["before"], 0)
        self.assertEqual(history[0]["executed"], "2025-01-07")
        self.assertAlmostEqual(history[1]["before"], history[0]["actual"])
        self.assertGreater(replay(20)[1]["fees"], r["fees"])
        self.assertEqual(replay(0)[0], history)


class Integration(unittest.TestCase):
    def test_replay_and_exports(self):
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
        p["guidance"] = pd.DataFrame(
            dict(code=codes, notice=dates[298], period=dates[299], growth=rank)
        )
        base = research.run(p)
        self.assertNotIn("defense", base)
        p["defense"] = True
        r = research.run(p)
        for key, path in base["paths"].items():
            self.assertEqual(path, r["paths"][key])
        for key in "UVW":
            self.assertIn(key, r["validation"]["full"]["metrics"])
            self.assertEqual(len(r["stress"][key]), 4)
            rec = r["defense"]["books"][key]
            self.assertEqual(rec["latest"]["signal"], r["dates"][-1])
            self.assertEqual([v["signal"] for v in rec["history"]], r["dates"][:-1])
            self.assertEqual([v["executed"] for v in rec["history"]], r["dates"][1:])
        r["demo"] = True
        r["source"] = dict(
            cache=False, excluded=0, stocks=60, days=len(dates), rows=60 * len(dates)
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            research.write_report(r, out)
            self.assertEqual(len(pd.read_csv(out / "defense.csv")), 120)
            self.assertIn("回撤控制", r["briefing"])


if __name__ == "__main__":
    unittest.main()
