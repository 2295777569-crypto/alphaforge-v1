"""Quality-growth sizing experiments. See V47_PROTOCOL.md."""

from itertools import groupby

import numpy as np
import pandas as pd

import sector_cycle

BOOKS = ("QH", "QV", "QT", "QS", "QA")
ALL = ("GQ", *BOOKS)
CHECK_TRIM = object()


def estimate(returns, plan):
    """Annualize trailing volatility of today's basket including residual cash."""
    if plan.empty:
        return 0.0
    sample = returns.reindex(columns=plan.index)
    if len(sample) != 60 or not np.isfinite(sample.to_numpy()).all():
        return None
    return float((sample @ plan.weight).std(ddof=1) * np.sqrt(252))


def budgets(sigma, guard):
    vol = 0.5 if sigma is None else min(1.0, 0.15 / sigma) if sigma > 0 else 1.0
    trend = 0.10 if guard else 1.0
    return dict(QH=0.5, QV=vol, QT=trend, QS=min(vol, trend), QA=min(vol, trend))


def should_trim(marker, exposure):
    return marker is CHECK_TRIM and exposure > 0.12


def underwater(nav):
    """Trading days below the running high, including an unrecovered final spell."""
    below = nav < np.maximum.accumulate(nav)
    return max((sum(1 for _ in run) for flag, run in groupby(below) if flag), default=0)


class Study:
    def __init__(self, p, start):
        self.dates = p["close"].index
        self.returns = p["ret"]
        self.flags = sector_cycle.regimes(p["market"], p["shield"])
        self.plans = {k: {} for k in BOOKS}
        self.history = []
        self.actual = {k: [] for k in ALL}
        self.trims = []
        self.start = start

    def review(self, t, plan, *, last=False):
        sigma = estimate(self.returns.iloc[t - 59 : t + 1], plan)
        state = self.flags.iloc[t]
        guard = bool(state.guard)
        weights = budgets(sigma, guard)
        row = dict(
            signal=str(self.dates[t].date()),
            guard=guard,
            mid=float(state.mid),
            large=float(state.large),
            sigma=sigma,
            count=len(plan),
            base=float(plan.weight.sum()),
            **weights
        )
        if last:
            self.latest = row
            return
        self.history.append(row)
        for k, scale in weights.items():
            self.plans[k][t] = plan.assign(weight=plan.weight * scale)

    def schedule(self):
        # Assess the 12% trigger independently in each replay, using prior holdings.
        qa = self.plans["QA"]
        for t in range(self.start, len(self.dates) - 1):
            if t not in qa and self.flags.guard.iat[t]:
                qa[t] = CHECK_TRIM

    def record_trim(self, i, before, turnover):
        self.trims.append(
            dict(
                signal=str(self.dates[i - 1].date()),
                executed=str(self.dates[i].date()),
                before=before,
                after=self.actual["QA"][-1],
                sold=float(2 * turnover),
            )
        )

    def report(self, paths, step):
        stats = {}
        for k in ALL:
            path = paths[k]
            stats[k] = dict(
                average=float(np.mean(self.actual[k])),
                realized=float(path.pct_change().std() * np.sqrt(252)),
                underwater=underwater(path.to_numpy()),
            )
        risk = self.latest
        last = self.actual["QA"][-1]
        review = (len(self.dates) - 1 - self.start) % step == 0
        action = (
            "定期调仓"
            if review
            else "减仓" if risk["guard"] and last > 0.12 else "持有"
        )
        return dict(
            history=self.history,
            latest=dict(**risk, actual=last, action=action),
            trims=self.trims,
            stats=stats,
            actual=self.actual,
            guard=self.flags.guard.iloc[self.start : -1].tolist(),
        )


def export(report, dates, out):
    daily = pd.DataFrame(report["actual"])
    daily.insert(0, "guard", report["guard"])
    daily.insert(0, "executed", dates[1:])
    daily.insert(0, "signal", dates[:-1])
    for name, frame in [
        ("shield", pd.DataFrame(report["history"])),
        ("shield_daily", daily),
        (
            "shield_trims",
            pd.DataFrame(
                report["trims"],
                columns=["signal", "executed", "before", "after", "sold"],
            ),
        ),
    ]:
        frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
