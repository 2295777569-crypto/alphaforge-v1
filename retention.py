"""Earnings screens and rank buffers on GQ. See V49_PROTOCOL.md."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd

import growth

LIMITS = {"GQ": 0, "R30": 30, "R50": 50, "RP": 0, "RP30": 30, "RP50": 50}
BOOKS = tuple(LIMITS)[1:]
FINANCIALS = ["PARENT_NETPROFIT", "DEDUCT_BASIC_EPS", "MGJYXJJE"]
FIELDS = ["industry", "GQ", "place", "asof", "release", *FINANCIALS, "weight"]


def passes(frame):
    values = frame[FINANCIALS]
    positive = (np.isfinite(values) & values.gt(0)).fillna(False)
    exempt = frame.industry.isin(["银行", "非银金融"])
    return (
        positive.PARENT_NETPROFIT
        & positive.DEDUCT_BASIC_EPS
        & (exempt | positive.MGJYXJJE)
    )


@dataclass
class Buffer:
    ranked: pd.DataFrame
    limit: int
    ordinary: pd.DataFrame

    def select(self, held):
        if not self.limit or not held:
            return self.ordinary
        # Boost only for seat allocation. Order execution by original GQ rank.
        f = self.ranked
        keep = f.index.isin(held) & f.place.le(self.limit)
        ordered = f.assign(priority=keep.astype(int) * len(f) - f.place)
        plan = growth.select(ordered, [("priority", 20)])
        return plan.sort_values("place")


def rules(frame):
    ranked = frame.dropna(subset=["GQ"]).sort_values(
        "GQ", ascending=False, kind="stable"
    )
    screened = ranked.loc[passes(ranked)]
    result = {}
    for pool, keys in [
        (ranked, ("GQ", "R30", "R50")),
        (screened, ("RP", "RP30", "RP50")),
    ]:
        candidates = pool.assign(place=range(1, len(pool) + 1))
        ordinary = growth.select(candidates, [("GQ", 20)])
        for name in keys:
            result[name] = Buffer(candidates, LIMITS[name], ordinary)
    return result


class Study:
    def __init__(self):
        self.plans = {key: {} for key in LIMITS}
        self.history = []
        self.picks = []

    def review(self, t, frame, signal, *, last):
        pools = rules(frame[["industry", "GQ", "asof", "release", *FINANCIALS]])
        if last:
            self.preview = pools
            self.latest = dict(
                signal=signal,
                candidates=len(pools["GQ"].ranked),
                qualified=len(pools["RP"].ranked),
                missingEPS=int(pools["GQ"].ranked.DEDUCT_BASIC_EPS.isna().sum()),
            )
            return
        for k, rule in pools.items():
            self.plans[k][t] = rule

    def record(self, k, t, dates, before, plan, held, cost, turnover, exposure):
        rule = self.plans[k][t]
        extra = [s for s in plan.index if s not in rule.ordinary.index]
        self.history.append(
            dict(
                book=k,
                signal=str(dates[t].date()),
                executed=str(dates[t + 1].date()),
                candidates=len(self.plans["GQ"][t].ranked),
                missingEPS=int(
                    self.plans["GQ"][t].ranked.DEDUCT_BASIC_EPS.isna().sum()
                ),
                eligible=len(rule.ranked),
                previous=" ".join(before),
                codes=" ".join(plan.index),
                retained=sum(s in before for s in plan.index),
                extra=" ".join(extra),
                actual=" ".join(held),
                exposure=float(exposure),
                fees=float(cost),
                turnover=float(turnover),
            )
        )

    def finish(self, k, held):
        rule = self.preview[k]
        plan = rule.select(held)
        rows = (
            plan[FIELDS]
            .assign(
                book=k,
                held=plan.index.isin(held),
                extra=~plan.index.isin(rule.ordinary.index),
            )
            .reset_index(names="code")
        )
        for field in ["asof", "release"]:
            rows[field] = rows[field].dt.strftime("%Y-%m-%d")
        self.picks.extend(json.loads(rows.to_json(orient="records")))

    def report(self):
        return dict(history=self.history, latest=self.latest, picks=self.picks)


def export(report, out):
    pd.DataFrame(report["history"]).to_csv(
        out / "retention.csv", index=False, encoding="utf-8-sig"
    )
    frame = pd.DataFrame(
        report["picks"], columns=["book", "code", *FIELDS, "held", "extra"]
    )
    frame.assign(signal=report["latest"]["signal"]).to_csv(
        out / "retention_latest.csv", index=False, encoding="utf-8-sig"
    )
