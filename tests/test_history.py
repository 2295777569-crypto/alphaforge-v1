"""Causal stock lists, historical sectors, removed holdings and final cash events."""

from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dual
import history
import market
import research


class TimelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.dates = pd.bdate_range("2024-01-01", periods=15)
        self.names = [f"sh{600000+i}" for i in range(31)]
        self.rows = [
            ["2023-12-29", "2023-11-01", "first", " ".join(self.names[:-1])],
            ["2024-01-05", "2024-01-02", "second", " ".join(self.names[1:])],
        ]
        self.write()
        self.industries = [
            ["2023-12-01", "2023-12-01", "first", c, "old"] for c in self.names
        ]
        self.industries.append(
            ["2024-01-03", "2024-01-09", "future", self.names[1], "new"]
        )
        self.write_sectors()

    def write(self):
        pd.DataFrame(
            self.rows, columns=["published", "effective", "source", "codes"]
        ).to_csv(self.folder / "members.csv", index=False)

    def write_sectors(self):
        pd.DataFrame(
            self.industries,
            columns=["published", "effective", "source", "code", "industry"],
        ).to_csv(self.folder / "industries.csv", index=False)

    def test_wait_for_publication_and_effective_date(self):
        members, labels, steps, _ = history.timeline(self.folder, self.dates)
        self.assertEqual(steps[1]["start"], "2024-01-08")
        self.assertEqual(steps[1]["added"], [self.names[-1]])
        self.assertEqual(steps[1]["removed"], [self.names[0]])
        self.assertFalse(members[self.names[-1]].iloc[4])
        self.assertTrue(members[self.names[-1]].iloc[5])
        self.assertEqual(labels[self.names[1]].iloc[5], "old")
        self.assertEqual(labels[self.names[1]].iloc[6], "new")

    def test_no_backfilling_unknown_sector(self):
        self.industries.pop(1)
        self.write_sectors()
        _, labels, _, _ = history.timeline(self.folder, self.dates)
        self.assertTrue(pd.isna(labels[self.names[1]].iloc[0]))

    def test_coverage_fails_closed(self):
        self.industries = self.industries[3:]
        self.write_sectors()
        with self.assertRaisesRegex(ValueError, "覆盖不足"):
            history.timeline(self.folder, self.dates)

    def test_reject_bad_lists(self):
        for bad in ("../invalid", "sh000905", "sh600001"):
            self.rows[1][3] = " ".join(self.names[1:] + [bad])
            self.write()
            with self.assertRaisesRegex(ValueError, "代码"):
                history.timeline(self.folder, self.dates)

    def test_missing_initial_and_ambiguous_snapshots(self):
        self.rows[0][0] = "2024-01-01"
        self.write()
        with self.assertRaisesRegex(ValueError, "预热"):
            history.timeline(self.folder, self.dates)
        self.rows[0][0] = "2024-01-05"
        self.write()
        with self.assertRaisesRegex(ValueError, "冲突"):
            history.timeline(self.folder, self.dates)

    def test_terminal_cash_is_lagged_and_one_time(self):
        f = self.folder / "settlements.csv"
        f.write_text(
            "published,effective,code,price,source\n2024-01-05,2024-01-04,sh600000,8.25,verified\n"
        )
        m, labels, _, exits = history.timeline(self.folder, self.dates)
        s = self.names[0]
        dates = self.dates.rename("date")
        quotes = pd.DataFrame(
            dict(open=10.0, high=10.0, low=10.0, close=10.0, volume=100.0),
            index=dates[:4],
        )
        bench = pd.Series(100.0, index=dates)
        daily, _ = market.align(quotes, bench, s, "old", True)
        out = history.apply_history(daily, m[s], labels[s], exits[s])
        self.assertEqual(out.close.iloc[4], 10.0)
        self.assertEqual(out.close.iloc[5], 8.25)
        self.assertFalse(out.sellable.iloc[4:].any())
        self.assertEqual(sum(out.settled), 1)
        p = {
            "close": out.set_index("date").close.to_frame(s),
            "settlements": {dates[5]: [s]},
        }
        shares = {s: 100}
        cash = research.settle(p, 5, shares, 5)
        self.assertEqual(cash, 830)
        self.assertEqual(shares, {})
        self.assertEqual(research.settle(p, 5, shares, cash), 830)

    def write_swap(self, new="sh600001", ratio="0.521"):
        (self.folder / "swaps.csv").write_text(
            "published,effective,source,code,successor,ratio\n"
            f"2024-01-04,2024-01-08,verified,sh600000,{new},{ratio}\n"
        )

    def test_share_conversion_waits_and_preserves_existing_shares(self):
        self.write_swap()
        _, _, _, exits = history.timeline(self.folder, self.dates)
        old, new = self.names[:2]
        volume = pd.DataFrame({new: 100}, index=self.dates)
        p = {"close": volume, "swaps": history.swap_schedule(exits, volume)}
        held = {old: 100, new: 200}
        self.assertEqual(research.settle(p, 4, held, 17), 17)
        self.assertIn(old, held)
        self.assertEqual(research.settle(p, 5, held, 17), 17)
        self.assertEqual(held, {new: 252})
        research.settle(p, 5, held, 17)
        self.assertEqual(held, {new: 252})
        volume.loc[self.dates[5], new] = 0
        with self.assertRaisesRegex(ValueError, "换股上市日"):
            history.swap_schedule(exits, volume)

    def test_reject_invalid_share_swaps(self):
        for new, ratio in [
            ("sh600000", 1),
            ("sh999999", 1),
            ("sh600001", 0),
            ("sh600001", "nan"),
        ]:
            self.write_swap(new, ratio)
            with self.assertRaises(ValueError):
                history.timeline(self.folder, self.dates)
        self.write_swap()
        (self.folder / "settlements.csv").write_text(
            "published,effective,source,code,price\n2024-01-02,2024-01-08,test,sh600000,10\n"
        )
        with self.assertRaisesRegex(ValueError, "重复"):
            history.timeline(self.folder, self.dates)

    def test_built_in_reports(self):
        dates = pd.bdate_range("2022-07-29", "2026-12-14")
        m, labels, steps, exits = history.timeline(history.BUILTIN, dates)
        self.assertEqual(len(steps), 10)
        self.assertEqual(m.shape[1], 421)
        self.assertTrue(m.sum(axis=1).eq(300).all())
        self.assertEqual(set(m.columns[m.loc["2023-09-01"]]), set(market.frozen_etf()))
        self.assertTrue(m["sh600837"].any())
        self.assertFalse(m["sh600837"].iloc[-1])
        self.assertEqual(len(exits), 3)
        self.assertEqual(exits["sh601989"].value, 0.1339)
        self.assertEqual(exits["sh601059"].day, pd.Timestamp("2026-10-29"))
        self.assertEqual(labels.loc["2023-09-01", "sh600519"], "食品饮料")


class CrossSectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = dual.demo(days=361, count=60)
        cls.df["in_pool"] = 1
        cls.first = cls.df.code.iloc[0]
        cls.df.loc[cls.df.code.eq(cls.first), "in_pool"] = 0
        cls.p = dual.prepare(cls.df)

    def test_ineligible_shadow_stock_never_changes_ranks_or_signals(self):
        restricted = dual.prepare(self.df.loc[self.df.code.ne(self.first)])
        pd.testing.assert_frame_equal(
            self.p["ic"], restricted["ic"], atol=1e-6, rtol=1e-6
        )
        pd.testing.assert_series_equal(
            self.p["timing"].votes, restricted["timing"].votes
        )
        a, b = dual.scores(self.p, 300), dual.scores(restricted, 300)
        self.assertNotIn(self.first, a.index)
        pd.testing.assert_frame_equal(a, b, atol=1e-5, rtol=1e-5)

    def test_removed_stock_can_be_sold_but_not_bought(self):
        p = self.p
        s = self.first
        held = {s: 100}
        plan = pd.DataFrame({"weight": [0.05]}, index=[s])
        research.execute(p, 301, plan, {}, 1000000.0)
        self.assertFalse(p["buyable"].iloc[301][s])
        self.assertTrue(p["sellable"].iloc[301][s])
        cash, _, _ = research.execute(p, 301, plan.iloc[:0], held, 0)
        self.assertFalse(held)
        self.assertGreater(cash, 0)

    def test_swap_reconciles_attribution_and_stress(self):
        p = self.p.copy()
        first = 320
        plan = dual.portfolio(dual.scores(p, first), "E", p["timing"].votes.iloc[first])
        old = plan.index[0]
        new = self.first
        day = p["close"].index[first + 3]
        p["swaps"] = {day: [(old, new, 0.521)]}
        result = research.run(p)
        self.assertAlmostEqual(
            sum(result["attribution"]), result["paths"]["E"][-1] - 1, places=6
        )
        self.assertTrue(any(r.get("converted") for r in result["reviews"]))
        base = research.run(self.p)
        self.assertNotEqual(
            base["stress"]["E"][1]["total"], result["stress"]["E"][1]["total"]
        )

    def test_odd_lots_do_not_trigger_fractional_lot_buys(self):
        p = self.p
        code = p["buyable"].iloc[301].loc[lambda r: r].index[0]
        held = {code: 52}
        plan = pd.DataFrame({"weight": [0.05]}, index=[code])
        research.execute(p, 301, plan, held, 1000000.0)
        self.assertGreater(held[code], 52)
        self.assertEqual(held[code] % 100, 52)

    def test_future_member_cannot_change_earlier_nav(self):
        d = self.df.copy()
        d.loc[d.date.gt(self.p["close"].index[330]), "in_pool"] = 1
        a = research.run(self.p)
        b = research.run(dual.prepare(d))
        for key in a["paths"]:
            self.assertEqual(a["paths"][key][:31], b["paths"][key][:31])

    def test_invalid_flags_and_post_settlement_reentry(self):
        with self.assertRaisesRegex(ValueError, "成分标志"):
            dual.prepare(self.df.assign(in_pool=2))
        bad = self.df.assign(settled=False)
        bad.loc[0, "settled"] = True
        with self.assertRaisesRegex(ValueError, "终止结算"):
            dual.prepare(bad)


if __name__ == "__main__":
    unittest.main()
