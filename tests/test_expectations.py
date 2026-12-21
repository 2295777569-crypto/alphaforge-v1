"""Regression tests for issuer guidance and report availability."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import expectations as e
import growth
import guidance
import market
import research
import test_growth


def notes(*rows):
    data = pd.DataFrame(rows, columns=["code", "period", "notice", "growth"])
    for c in ["period", "notice"]:
        data[c] = pd.to_datetime(data[c])
    return data.assign(lower=data.growth - 5, upper=data.growth + 5)


class Signals(unittest.TestCase):
    day = pd.Timestamp("2025-02-01")

    def test_normalization_reversed_and_one_sided(self):
        rows = [
            dict(
                SECUCODE=c + ".SZ",
                SECURITY_CODE=c,
                NOTICE_DATE="2024-02-01",
                REPORT_DATE="2023-12-31",
                PREDICT_FINANCE_CODE="004",
                ADD_AMP_LOWER=a,
                ADD_AMP_UPPER=b,
            )
            for c, a, b in [("000001", -10, -30), ("000002", None, 35)]
        ]
        r = guidance.normalize(dict(count=2, data=rows), "2024-01-01", "2025-01-01")
        self.assertEqual(r.growth.tolist(), [-20, 35])
        self.assertEqual((r.lower[0], r.upper[0]), (-30, -10))
        self.assertTrue(r[["lower", "upper"]].iloc[1].isna().all())

    def test_latest_period_and_only_earlier_comparable(self):
        d = notes(
            ("A", "2023-12-31", "2024-01-04", 5),
            ("A", "2023-12-31", "2024-01-05", 6),
            ("A", "2023-12-31", "2025-01-25", 7),
            ("A", "2024-12-31", "2025-01-20", 10),
            ("A", "2024-12-31", "2025-01-21", 15),
            ("A", "2024-12-31", "2025-02-01", 150),
            ("A", "2024-12-31", "2025-02-02", 180),
        )
        r = e.recent(d, self.day).loc["A"]
        self.assertEqual((r.mid, r.priorMid, r.delta), (15, 6, 9))

    def test_boundaries_and_unmatched_period(self):
        d = notes(
            ("A", "2024-12-31", self.day - pd.Timedelta(90, "D"), 2),
            ("B", "2024-12-31", self.day - pd.Timedelta(91, "D"), 3),
            ("A", "2023-09-30", "2024-01-01", 55),
            ("A", "2023-12-31", self.day - pd.Timedelta(551, "D"), 1),
        )
        r = e.recent(d, self.day)
        self.assertEqual(list(r.index), ["A"])
        self.assertTrue(pd.isna(r.delta.iloc[0]))
        self.assertTrue(e.recent(d, self.day + pd.Timedelta(91, "D")).empty)

    def test_no_fallback(self):
        d = notes(
            ("A", "2024-12-31", "2025-01-05", 18),
            ("A", "2024-12-31", "2025-01-10", np.nan),
        )
        self.assertTrue(pd.isna(e.recent(d, self.day).mid.iloc[0]))

    def test_report_range_and_ties(self):
        codes = list("ABCDE")
        d = notes(*[(c, "2023-12-31", "2024-01-10", 15) for c in codes])
        d.loc[4, ["lower", "upper"]] = np.nan
        frame = pd.DataFrame(
            dict(
                industry="X",
                GQ=0.5,
                asof=pd.Timestamp("2023-12-31"),
                notice=pd.Timestamp("2024-01-10"),
                reported=pd.Timestamp("2024-01-15"),
                release=pd.Timestamp("2025-01-15"),
                SJLTZ=[21, 9, 10, 20, 24],
            ),
            index=codes,
        )
        f = e.factors(frame, d, self.day)
        self.assertEqual(f.beat.iloc[:4].tolist(), [1, -1, 0, 0])
        self.assertTrue(pd.isna(f.beat.iloc[4]))
        np.testing.assert_allclose(f.PB, [0.6, 0.4, 0.5, 0.5, 0.5])
        np.testing.assert_allclose(f.PX, [0.55, 0.45, 0.5, 0.5, 0.5])
        self.assertTrue(f.PD.eq(0.5).all())

    def test_recent_rank_and_change_are_distinct(self):
        d = notes(
            ("A", "2023-12-31", "2024-01-01", 50),
            ("A", "2024-12-31", "2025-01-01", 40),
            ("B", "2023-12-31", "2024-01-01", -10),
            ("B", "2024-12-31", "2025-01-01", 20),
        )
        frame = pd.DataFrame(
            dict(
                industry="X",
                GQ=0.5,
                asof=pd.Timestamp("2023-09-30"),
                notice=pd.NaT,
                reported=pd.Timestamp("2023-10-30"),
                release=pd.Timestamp("2024-10-30"),
                SJLTZ=25,
            ),
            index=list("ABC"),
        )
        f = e.factors(frame, d, self.day)
        np.testing.assert_allclose(f.PG, [0.6, 0.4, 0.5])
        np.testing.assert_allclose(f.PD, [0.4, 0.6, 0.5])
        self.assertTrue(f.PB.eq(0.5).all())
        self.assertTrue(f.beat.isna().all())

    def test_newer_period_precedes_late_update(self):
        d = notes(
            ("A", "2023-12-31", "2024-01-10", 7),
            ("A", "2024-12-31", "2025-01-01", 18),
            ("A", "2024-09-30", "2025-01-29", 100),
        )
        self.assertEqual(e.recent(d, self.day).at["A", "delta"], 11)

    def test_exclude_late_forecast_and_revision(self):
        d = notes(
            ("A", "2023-12-31", "2024-01-08", 8), ("A", "2023-12-31", "2024-01-15", 60)
        )
        finance = pd.DataFrame(
            dict(
                code=["A"],
                asof=pd.Timestamp("2023-12-31"),
                reported=pd.Timestamp("2024-01-15"),
                release=pd.Timestamp("2025-01-15"),
                SJLTZ=15,
            )
        )
        f = growth.earnings(finance, d, self.day).assign(industry="X", GQ=1.0)
        self.assertEqual(e.factors(f, d, self.day).at["A", "beat"], 1)
        self.assertTrue(
            growth.earnings(finance.assign(release=self.day), d, self.day).empty
        )

    def test_roster_and_exclusions(self):
        def codes(folder):
            return set(
                " ".join(
                    pd.read_csv(ROOT / "data" / folder / "members.csv").codes
                ).split()
            )

        r = pd.read_csv(ROOT / "data/history1000/selection.csv")
        third = codes("history_third120")
        self.assertEqual(
            third, set(r.loc[r.seen.eq(0) & r.selected.eq(0), "code"].iloc[240:360])
        )
        for directory in [
            "history",
            "history_long",
            "history500",
            "history1000",
            "history_new120",
            "history_next120",
        ]:
            self.assertTrue(third.isdisjoint(codes(directory)))
        self.assertEqual(
            third
            - set(pd.read_csv(ROOT / "data/history_third120/industries.csv").code),
            {"sh600565", "sz000667", "sz300799"},
        )

    def test_delisting_exact_match(self):
        d = pd.DataFrame(
            {k: [6.94, 2.57] for k in market.PRICES},
            index=pd.to_datetime(["2024-04-26", "2024-07-08"]),
        ).assign(volume=10)
        market.validate(d, "sz300799", historical=True, days=2)
        for prices, ticker in [(d * 1.02, "sz300799"), (d, "sz300798")]:
            with self.assertRaises(ValueError):
                market.validate(prices, ticker, historical=True, days=2)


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
            shield=(1 + p["market"].fillna(0)).cumprod(),
            focus=p["focus"].assign(DEDUCT_BASIC_EPS=1.0, MGJYXJJE=1.0),
            growth=(caps, n.assign(lower=n.growth - 1, upper=n.growth + 1)),
        )
        cls.d = research.run(cls.p)

    def test_comparison_required(self):
        with self.assertRaisesRegex(ValueError, "NC"):
            research.run(dict(self.p, neutral=False))

    def test_timing_budget_and_costs(self):
        d = self.d
        s = d["expect"]
        self.assertEqual(s["latest"]["signal"], d["dates"][-1])
        self.assertEqual(len(s["orders"]), 15)
        for k in e.BOOKS:
            rows = [x for x in s["orders"] if x["book"] == k]
            self.assertEqual([x["executed"] for x in rows], d["dates"][1::20])
            self.assertEqual([v["bps"] for v in d["stress"][k]], [0, 5, 10, 20])
            self.assertAlmostEqual(
                sum(x["turnover"] for x in rows), d["stats"][k]["turnover"]
            )
            self.assertAlmostEqual(sum(x["fees"] for x in rows), d["stats"][k]["fees"])
            for row, state in zip(rows, d["neutral"]["history"]):
                self.assertAlmostEqual(
                    row["target"],
                    0.05 * row["count"] * (state["budget"] if k == "PY" else 1),
                )
        self.assertEqual(d["paths"]["PG"], d["paths"]["R50"])
        self.assertEqual(d["paths"]["PD"], d["paths"]["R50"])

    def test_sources_are_deduplicated(self):
        s = self.d["expect"]
        ids = {(x["signal"], c) for x in s["orders"] for c in x["codes"].split()}
        self.assertEqual(len(ids), len(s["sources"]))
        self.assertEqual(ids, {(x["signal"], x["code"]) for x in s["sources"]})

    def test_menu_and_exports(self):
        self.assertEqual(
            list(market.SCOPE)[68:76],
            [
                "expect",
                "expect500",
                "expect-cycle",
                "expect-test",
                "expect-new",
                "expect-next",
                "expect-all",
                "expect-third",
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
            self.assertIn("业绩预告与兑现", d["briefing"])
            for k in ["history", "orders", "windows", "picks", "sources"]:
                self.assertEqual(
                    len(pd.read_csv(out / ("expect_" + k + ".csv"))),
                    len(d["expect"][k]),
                )


if __name__ == "__main__":
    unittest.main()
