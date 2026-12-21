"""V5.0 point-in-time EPS coverage and portfolio allocation. See V50_PROTOCOL.md."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd

import growth
import retention

BOOKS = ("S50", "SE", "SD", "SB", "SA")
EPS = "DEDUCT_BASIC_EPS"
FIELDS = [
    "industry",
    "GQ",
    "asof",
    "release",
    *retention.FINANCIALS,
    "eps",
    "epsPeriod",
    "epsRelease",
    "borrowed",
    "qualified",
    "sleeve",
    "weight",
]


def available(frame, finance, day):
    """Apply a sign test to a single adjacent report only when Q1/Q3 EPS is absent."""
    f = frame[["industry", "GQ", "asof", "release", *retention.FINANCIALS]].copy()
    f["eps"] = f[EPS]
    f["epsPeriod"] = f["asof"].where(f[EPS].notna())
    f["epsRelease"] = f.release.where(f[EPS].notna())
    f["borrowed"] = False
    need = f[EPS].isna() & f["asof"].dt.quarter.isin([1, 3])
    if need.any():
        history = finance.loc[
            (finance.release < day)
            & finance["asof"].between(
                day - pd.DateOffset(days=600), day, inclusive="left"
            ),
            ["code", "asof", "release", EPS],
        ]
        history = (
            history.sort_values("release", kind="stable")
            .drop_duplicates(["code", "asof"], keep="last")
            .set_index(["code", "asof"])
        )
        previous = f.loc[need, "asof"] - pd.offsets.QuarterEnd()
        found = history.reindex(pd.MultiIndex.from_arrays([previous.index, previous]))
        found.index = previous.index
        ids = found.index[found[EPS].notna()]
        f.loc[ids, "eps"] = found.loc[ids, EPS]
        f.loc[ids, "epsPeriod"] = previous.loc[ids]
        f.loc[ids, "epsRelease"] = found.loc[ids, "release"]
        f.loc[ids, "borrowed"] = True
    f["qualified"] = retention.passes(f.assign(DEDUCT_BASIC_EPS=f.eps))
    return f.sort_values("GQ", ascending=False, kind="stable")


def regime(votes, guard):
    if guard:
        return "防御", 16, 0.10
    if votes < 2:
        return "偏弱", 16, 0.50
    if votes == 2:
        return "中性", 10, 0.75
    return "偏强", 4, 1.0


def priorities(index, held):
    # One-based ranks within each sleeve. Existing names outside 50 get no boost.
    rank = pd.Series(np.arange(1, len(index) + 1), index=index)
    return -rank + len(rank) * (index.isin(held) & rank.le(50))


@dataclass
class Allocation:
    ranked: pd.DataFrame
    seats: int
    budget: float
    fill: bool = True

    def select(self, held):
        f = self.ranked
        scores = f.assign(
            screen=priorities(f.index[f.qualified], held),
            core=priorities(f.index, held),
        )
        # Fill unused priority seats too. Both sleeves share the same industry cap.
        sleeves = [("screen", self.seats)]
        if self.fill:
            sleeves.append(("core", 20))
        plan = growth.select(scores, sleeves, max_names=20)
        plan = plan.loc[f.index[f.index.isin(plan.index)]].copy()
        plan["weight"] *= self.budget
        return plan


class Study:
    def __init__(self):
        self.plans = {k: {} for k in BOOKS}
        self.history = []
        self.orders = []
        self.picks = []
        self.sources = []

    def review(self, p, t, frame, risk, guard, *, last):
        day = p["close"].index[t]
        ranked = available(frame, p["focus"], day)
        mode, seats, budget = regime(risk["votes"], guard)
        info = dict(
            signal=str(day.date()),
            mode=mode,
            votes=risk["votes"],
            guard=bool(guard),
            seats=seats,
            budget=budget,
            candidates=len(ranked),
            missing=int(ranked[EPS].isna().sum()),
            borrowed=int(ranked.borrowed.sum()),
            unresolved=int(ranked.eps.isna().sum()),
            original=int(retention.passes(ranked).sum()),
            qualified=int(ranked.qualified.sum()),
        )
        targets = {
            "S50": Allocation(ranked, 20, 1.0, False),
            "SE": Allocation(ranked, 10, 1.0),
            "SD": Allocation(ranked, seats, 1.0),
            "SB": Allocation(ranked, 10, budget),
            "SA": Allocation(ranked, seats, budget),
        }
        if last:
            self.preview = targets
            self.latest = info
            return
        self.history.append(info)
        for k, rule in targets.items():
            self.plans[k][t] = rule

    def record(self, k, t, dates, plan, held, cost, turnover, exposure):
        rule = self.plans[k][t]
        day = str(dates[t].date())
        self.orders.append(
            dict(
                book=k,
                signal=day,
                executed=str(dates[t + 1].date()),
                seats=rule.seats,
                screen=int(plan.sleeve.eq("screen").sum()),
                count=len(plan),
                budget=rule.budget,
                target=float(plan.weight.sum()),
                exposure=float(exposure),
                codes=" ".join(plan.index),
                actual=" ".join(held),
                turnover=float(turnover),
                fees=float(cost),
            )
        )
        for code, row in plan.loc[plan.borrowed].iterrows():
            self.sources.append(
                dict(
                    book=k,
                    signal=day,
                    code=code,
                    sleeve=row.sleeve,
                    asof=str(row["asof"].date()),
                    epsPeriod=str(row.epsPeriod.date()),
                    epsRelease=str(row.epsRelease.date()),
                    eps=float(row.eps),
                )
            )

    def finish(self, k, held):
        plan = self.preview[k].select(held)
        rows = plan[FIELDS].assign(book=k).reset_index(names="code")
        for field in ("asof", "release", "epsPeriod", "epsRelease"):
            rows[field] = rows[field].dt.strftime("%Y-%m-%d")
        self.picks.extend(json.loads(rows.to_json(orient="records")))

    def report(self):
        return dict(
            history=self.history,
            orders=self.orders,
            latest=self.latest,
            picks=self.picks,
            sources=self.sources,
        )


def export(report, out):
    for name, data in [
        ("regime", pd.DataFrame(report["history"])),
        ("regime_orders", pd.DataFrame(report["orders"])),
        (
            "regime_sources",
            pd.DataFrame(
                report["sources"],
                columns=[
                    "book",
                    "signal",
                    "code",
                    "sleeve",
                    "asof",
                    "epsPeriod",
                    "epsRelease",
                    "eps",
                ],
            ),
        ),
        (
            "regime_latest",
            pd.DataFrame(report["picks"], columns=["book", "code", *FIELDS]).assign(
                signal=report["latest"]["signal"]
            ),
        ),
    ]:
        data.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
