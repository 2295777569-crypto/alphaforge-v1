"""V5.1 style rotation with candidate-weighted sector quotas. See V51_PROTOCOL.md."""

from dataclasses import dataclass
import json

import pandas as pd

from dual import RISK
from regime_mix import regime

BOOKS = ("NS", "NI", "NM", "NC", "NX")
ALL = ("R50", *BOOKS)
PAIRS = {"NS": "R50", "NI": "R50", "NM": "R50", "NX": "NC"}
FIELDS = ["industry", "cap", "sizeRank", "GQ", "score", "weight"]


def signal(market, large, t):
    if t < 60 or not market.index.equals(large.index):
        raise ValueError("风格信号需要两个指数对齐的 60 个收益日")
    gaps = []
    for n in (20, 60):
        mid = (1 + market.iloc[t - n + 1 : t + 1]).prod(min_count=n)
        gaps.append(float(mid - large.iloc[t] / large.iloc[t - n]))
    direction = "偏小盘" if min(gaps) > 0 else "偏大盘" if max(gaps) < 0 else "均衡"
    return direction, *gaps


def score(frame, direction):
    f = frame[["industry", "GQ", "cap"]].copy()
    groups = f.cap.groupby(f.industry)
    count = groups.transform("count")
    f["sizeRank"] = ((groups.rank() - 1) / (count - 1).where(count >= 5)).fillna(0.5)
    size = 1 - f.sizeRank if direction == "偏小盘" else f.sizeRank
    f["score"] = f.GQ if direction == "均衡" else 0.8 * f.GQ + 0.2 * size
    return f


def quotas(counts):
    """Use exact integer differences so equal remainders break by industry name."""
    sectors = sorted(counts)
    total = sum(counts.values())
    seats = dict.fromkeys(sectors, 0)
    for _ in range(20):
        choices = [k for k in sectors if seats[k] < min(4, counts[k])]
        if not choices:
            break
        winner = max(choices, key=lambda k: 20 * counts[k] - total * seats[k])
        seats[winner] += 1
    return seats


def distance(counts, weights):
    if not weights or not sum(weights.values()) or not counts:
        return None
    total = sum(counts.values())
    value = sum(weights.values())
    return float(
        sum(
            abs(counts.get(s, 0) / total - weights.get(s, 0) / value)
            for s in counts.keys() | weights.keys()
        )
        / 2
    )


@dataclass
class Selection:
    ranked: pd.DataFrame
    limits: dict
    budget: float

    def select(self, held):
        f = self.ranked
        priority = f.index[:50][f.index[:50].isin(held)]
        used = {}
        chosen = set()
        for code in [*priority, *f.index]:
            group = f.at[code, "industry"]
            if code in chosen or used.get(group, 0) >= self.limits[group]:
                continue
            chosen.add(code)
            used[group] = used.get(group, 0) + 1
            if len(chosen) == 20:
                break
        plan = f.loc[f.index.isin(chosen)].copy()
        plan["weight"] = (
            min(0.05, RISK["max_pos_weight"], RISK["industry_cap"] / 4) * self.budget
        )
        return plan


def windows(paths, books=ALL):
    rows = []
    dates = paths["R50"].index
    for i in range(252, len(dates) - 126, 126):
        gains = {k: float(paths[k].iloc[i + 126] / paths[k].iloc[i] - 1) for k in books}
        rows.append(
            dict(start=str(dates[i].date()), end=str(dates[i + 126].date()), **gains)
        )
    return rows


class Study:
    def __init__(self):
        self.plans = {k: {} for k in BOOKS}
        self.counts = {}
        self.history = []
        self.orders = []
        self.picks = []
        self.sectors = []

    def review(self, p, t, frame, risk, guard, *, last):
        dates = p["close"].index
        day = str(dates[t].date())
        direction, g20, g60 = signal(p["market"], p["shield"], t)
        mode, _, budget = regime(risk["votes"], guard)
        f = score(frame, direction)
        raw = f.assign(score=f.GQ).sort_values("score", ascending=False, kind="stable")
        tilted = f.sort_values("score", ascending=False, kind="stable")
        counts = f.industry.value_counts().to_dict()
        limits = quotas(counts)
        cap = dict.fromkeys(counts, 4)
        choices = {
            "NS": Selection(tilted, cap, 1.0),
            "NI": Selection(raw, limits, 1.0),
            "NM": Selection(tilted, limits, 1.0),
            "NC": Selection(raw, cap, budget),
            "NX": Selection(tilted, limits, budget),
        }
        info = dict(
            signal=day,
            capDay=str(dates[t - 2].date()),
            direction=direction,
            gap20=g20,
            gap60=g60,
            mode=mode,
            budget=budget,
            candidates=len(f),
            sectors=len(counts),
            represented=sum(v > 0 for v in limits.values()),
        )
        if last:
            self.preview = choices
            self.latest = info
            return info
        self.history.append(info)
        self.counts[t] = counts
        for k in BOOKS:
            self.plans[k][t] = choices[k]
        return info

    def record(self, p, k, t, plan, held, fees, turnover, exposure):
        dates = p["close"].index
        counts = self.counts[t]
        day = str(dates[t].date())
        selected = plan.industry.value_counts().to_dict()
        actual = {}
        # Use the signal-day classification for target and actual, including locked names.
        labels = p["industry"].iloc[t]
        prices = p["close"].iloc[t + 1]
        for code, shares in held.items():
            group = labels[code]
            actual[group] = actual.get(group, 0) + float(prices[code] * shares)
        self.orders.append(
            dict(
                book=k,
                signal=day,
                executed=str(dates[t + 1].date()),
                count=len(plan),
                codes=" ".join(plan.index),
                target=float(plan.weight.sum()),
                exposure=float(exposure),
                planned=distance(counts, selected),
                actual=distance(counts, actual),
                turnover=float(turnover),
                fees=float(fees),
            )
        )
        if k in ("R50", "NM", "NX"):
            for group in sorted(counts.keys() | actual.keys()):
                self.sectors.append(
                    dict(
                        signal=day,
                        book=k,
                        industry=group,
                        candidates=counts.get(group, 0),
                        seats=selected.get(group, 0),
                        allocation=(
                            actual.get(group, 0) / sum(actual.values())
                            if actual
                            else None
                        ),
                    )
                )

    def finish(self, k, held):
        rows = (
            self.preview[k]
            .select(held)[FIELDS]
            .assign(book=k)
            .reset_index(names="code")
        )
        self.picks.extend(json.loads(rows.to_json(orient="records")))

    def report(self, paths):
        return dict(
            history=self.history,
            orders=self.orders,
            sectors=self.sectors,
            latest=self.latest,
            picks=self.picks,
            windows=windows(paths),
        )


def export(report, out):
    for name, data in [
        ("neutral", pd.DataFrame(report["history"])),
        ("neutral_orders", pd.DataFrame(report["orders"])),
        (
            "neutral_sectors",
            pd.DataFrame(
                report["sectors"],
                columns=[
                    "signal",
                    "book",
                    "industry",
                    "candidates",
                    "seats",
                    "allocation",
                ],
            ),
        ),
        (
            "neutral_windows",
            pd.DataFrame(report["windows"], columns=["start", "end", *ALL]),
        ),
        (
            "neutral_latest",
            pd.DataFrame(report["picks"], columns=["book", "code", *FIELDS]).assign(
                signal=report["latest"]["signal"], capDay=report["latest"]["capDay"]
            ),
        ),
    ]:
        data.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
