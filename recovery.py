"""V4.3 reversal confirmation and staged purchases during dual-index defense."""

import pandas as pd

from outlook import Buffered

STAGED = ("ST", "LT")
RESPONSIVE = ("RB", *STAGED)
BOOKS = (*RESPONSIVE, "LD")


def environments(p, guarded):
    """Use only closes available on each signal date. Stage zero denotes normal risk."""
    mid = (1 + p["market"]).cumprod()
    large = p["style"][1]
    if not mid.index.equals(large.index):
        raise ValueError("反转信号需要对齐的指数行情")
    mid_gap = mid / mid.rolling(20).mean() - 1
    large_gap = large / large.rolling(20).mean() - 1
    states = {}
    up = down = stage = 0
    for t, state in sorted(guarded.items()):
        m, l = float(mid_gap.iloc[t]), float(large_gap.iloc[t])
        if pd.isna(m) or pd.isna(l):
            raise ValueError("反转信号缺少 20 日均线")
        prior = stage
        if not state["guard"]:
            stage = up = down = 0
        else:
            strong = min(m, l) > 0 and state["breadth"] >= 0.50
            weak = max(m, l) < 0 or state["breadth"] < 0.40
            up = up + 1 if strong else 0
            down = down + 1 if weak else 0
            if down >= 2:
                stage = 10
            else:
                stage = max(stage, 60 if up >= 5 else 30 if up >= 2 else 10)
        states[t] = dict(
            **state,
            mid20=m,
            large20=l,
            strongDays=up,
            weakDays=down,
            stage=stage,
            upgrade=stage >= 30 and stage > prior
        )
    return states


def plans(reference):
    extended = Buffered(reference.ranked, retention=40)
    return {"RB": reference, "ST": reference, "LT": extended, "LD": extended}


def top_up(held, previous, blocked, eligible, budget):
    # Leave vacant slots in cash. A conversion or pending stop cannot add a new name.
    codes = [s for s in held if s in previous and s not in blocked and eligible.at[s]]
    # Locked positions or conversions can leave more than 20 names on the books.
    return pd.DataFrame({"weight": budget / 20}, index=codes[:20])


def report(protection, paths):
    events = protection["ST"]["history"]
    active = [s["stage"] >= 30 for s in events]
    returns = {}
    for key in ("基准", "DR", *BOOKS):
        daily = paths[key].pct_change().iloc[1:]
        returns[key] = float((1 + daily[active]).prod() - 1) if any(active) else None
    return dict(
        activeDays=sum(active),
        activeReturns=returns,
        upgrades=sum(s["upgrade"] for s in events),
        purchases={
            k: dict(
                signals=sum(v["action"] == "补仓" for v in protection[k]["history"]),
                filled=sum(
                    1 for v in protection[k]["history"] if v.get("bought", 0) > 0
                ),
            )
            for k in STAGED
        },
    )
