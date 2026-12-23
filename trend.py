"""V3.4 rotation signals and time splits. See V34_PROTOCOL.md for the fixed rules."""

import numpy as np
import pandas as pd

import blend
import sector_cycle
import recovery
import learning
import focus
import growth
import shield
import flow
import retention
import regime_mix
import neutral
import expectations
import risk_budget
from dual import RISK
from validation import periods

HORIZONS = (20, 60, 120)
HOLDOUT_START = 252
BLOCK = 126
BOOKS = ("B", "E", "I", "J", "基准")


def environment(market, breadth):
    """Take only returns observable by the signal close, including that close."""
    recent = market.tail(270)
    if len(recent) != 270 or not np.isfinite(recent).all():
        raise ValueError("市场状态需要 270 个完整的基准收益日")
    index = (1 + recent.tail(120)).cumprod()
    vol = recent.rolling(20).std() * np.sqrt(252)
    threshold = vol.iloc[-251:-1].quantile(0.8)
    checks = [
        bool(index.iloc[-1] > index.mean()),
        bool(breadth >= 0.5),
        bool(vol.iloc[-1] <= threshold),
    ]
    return dict(
        votes=sum(checks),
        checks=checks,
        budget=(1 + sum(checks)) / 4,
        breadth=float(breadth),
        trend=float(index.iloc[-1] / index.mean() - 1),
        volatility=float(vol.iloc[-1]),
        ceiling=float(threshold),
    )


def rank_candidates(close, frame):
    """Rank industry medians before applying the two individual trend filters."""
    gains = pd.DataFrame({n: close.iloc[-1] / close.iloc[-1 - n] - 1 for n in HORIZONS})
    frame = frame[["industry", "Beta"]].copy()
    frame["momentum"] = gains.rank(pct=True).mean(axis=1)
    grouped = gains[[20, 60]].groupby(frame.industry)
    medians = grouped.median().loc[grouped.size() >= 3]
    frame["sectorScore"] = frame.industry.map(medians.rank(pct=True).mean(axis=1))
    frame["score"] = (
        0.50 * frame.momentum + 0.25 * frame.sectorScore + 0.25 * frame.Beta
    )
    frame["above"] = close.iloc[-1] > close.tail(60).mean()
    for n in HORIZONS:
        frame[f"r{n}"] = gains[n]
    return frame


def rotation_plan(p, t, signal):
    """I and J have identical names. J only scales I's individual target weights."""
    window = p["close"].iloc[t - 120 : t + 1]
    valid = window.notna().all() & p["buyable"].iloc[t] & p["eligible"].iloc[t]
    pool = signal.loc[signal.index.intersection(valid[valid].index)].dropna(
        subset=["Beta", "industry"]
    )
    ranked = rank_candidates(window[pool.index], pool)
    breadth = ranked.above.mean() if len(ranked) else 0.0
    risk = environment(p["market"].iloc[: t + 1], breadth)
    strong = ranked.loc[ranked.above & (ranked.r60 > 0)].dropna(subset=["score"])
    order = strong.sort_index().sort_values("score", ascending=False, kind="stable")
    plan = order.groupby("industry", sort=False).head(4).head(20).copy()
    unit = min(0.05, RISK["max_pos_weight"], RISK["industry_cap"] / 4)
    plan["weight"] = unit
    risk.update(
        candidates=len(ranked),
        qualified=len(strong),
        selected=len(plan),
        target=float(plan.weight.sum() * risk["budget"]),
    )
    return plan, plan.assign(weight=plan.weight * risk["budget"]), risk


def segment(paths):
    n = len(paths["B"]) - 1
    metrics = {}
    for key, values in paths.items():
        nav = values / values.iloc[0]
        total = float(nav.iloc[-1] - 1)
        metrics[key] = dict(
            total=total,
            annual=(1 + total) ** (252 / n) - 1 if n >= 252 else None,
            drawdown=float((nav / nav.cummax() - 1).min()),
        )
    return dict(days=n, metrics=metrics)


def validation_report(paths):
    """Continuous portfolios. The split date is shared as NAV, never as a return."""
    books = (*BOOKS, "C", "K", "L", "M") if "M" in paths else BOOKS
    if "P" in paths:
        books += ("N", "O", "P", "Q")
    if "T" in paths:
        books += ("R", "S", "T")
    if "W" in paths:
        books += ("U", "V", "W")
    if "VL" in paths:
        books += blend.BOOKS
    if "DR" in paths:
        books += sector_cycle.BOOKS
    if "LT" in paths:
        books += recovery.BOOKS
    if "BX" in paths:
        books += risk_budget.BOOKS
    if "PY" in paths:
        books += expectations.BOOKS
    if "NX" in paths:
        books += neutral.BOOKS
    if "SA" in paths:
        books += regime_mix.BOOKS
    if "RP" in paths:
        books += retention.BOOKS
    if "PM" in paths:
        books += flow.BOOKS
    if "QA" in paths:
        books += shield.BOOKS
    if "GV" in paths:
        books += growth.BOOKS
    if "FB" in paths:
        books += focus.BOOKS
    if "MG" in paths:
        books += ("C", "H", *learning.BOOKS)
    if "Z" in paths:
        books += ("H", "X", "Y", "Z")
    series = {k: paths[k] for k in books}
    dates = series["B"].index
    observed = segment({k: v.iloc[: HOLDOUT_START + 1] for k, v in series.items()})
    report = dict(
        full=segment(series), observation=observed, test=None, blocks=[], boundary=None
    )
    if len(dates) <= HOLDOUT_START + 1:
        return report
    held_out = {k: v.iloc[HOLDOUT_START:] for k, v in series.items()}
    report.update(
        test=segment(held_out),
        blocks=periods(held_out, size=BLOCK),
        boundary=str(dates[HOLDOUT_START].date()),
    )
    return report
