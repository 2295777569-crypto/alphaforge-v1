"""Sector rotation and confirmed style tilts. See V42_PROTOCOL.md."""

import json

import numpy as np
import pandas as pd

import blend
import outlook
import style

GUARDED = ("DR", "GD")
BOOKS = ("SR", "SZ", *GUARDED)


def regimes(market, large):
    """Build the persistent state from warm-up onward, including the latest signal."""
    if not market.index.equals(large.index) or len(large) < 200:
        raise ValueError("双指数防御需要至少 200 个交易日的对齐行情")
    if (
        not np.isfinite(market.iloc[1:]).all()
        or market.iloc[1:].le(-1).any()
        or not np.isfinite(large).all()
        or large.le(0).any()
    ):
        raise ValueError("双指数行情必须完整且价格为正")
    level = pd.DataFrame(
        {
            "mid": (1 + market.iloc[1:]).cumprod().reindex(large.index, fill_value=1.0),
            "large": large,
        }
    )
    gap = level / level.rolling(200).mean() - 1
    below = gap.lt(0).all(axis=1)
    above = gap.gt(0).any(axis=1)
    switches = pd.Series(np.nan, index=level.index)
    switches.loc[below.rolling(5).sum().eq(5)] = 1
    switches.loc[above.rolling(5).sum().eq(5)] = 0
    gap["guard"] = switches.ffill().fillna(0).astype(bool)
    return gap


def environments(p, states):
    gaps = regimes(p["market"], p["style"][1])
    return {t: dict(**state, **gaps.iloc[t].to_dict()) for t, state in states.items()}


def industries(prices, groups):
    prior = prices.iloc[-6]
    gains = pd.DataFrame(
        {"r60": prior / prices.iloc[-66] - 1, "r120": prior / prices.iloc[-126] - 1}
    )
    gains["positive"] = gains.r60.gt(0)
    summary = gains.groupby(groups).agg(
        count=("r60", "size"),
        r60=("r60", "median"),
        r120=("r120", "median"),
        positive=("positive", "mean"),
    )
    summary = summary.loc[summary["count"] >= 5].copy()
    summary["strength"] = (
        summary[["r60", "r120", "positive"]].apply(outlook.percentile).mean(axis=1)
    )
    return summary.sort_values("strength", ascending=False, kind="stable")


def preference(mode, size, returns):
    small = returns.loc[size.reindex(returns.index).le(1 / 3)]
    big = returns.loc[size.reindex(returns.index).ge(2 / 3)]
    spread = (
        float(small.median() - big.median())
        if min(len(small), len(big)) >= 10
        else None
    )
    if spread is not None:
        if mode == "小盘" and spread > 0:
            return "小盘", spread
        if mode == "大盘" and spread < 0:
            return "大盘", spread
    return "中性", spread


def plans(p, t, base):
    if t < 125:
        raise ValueError("行业轮动需要 126 个收盘价")
    f = base.ranked.copy()
    window = slice(t - 125, t + 1)
    prices = p["close"].iloc[window][f.index]
    valid = (prices.gt(0) & p["volume"].iloc[window][f.index].gt(0)).all()
    prices = prices.loc[:, valid]
    sectors = industries(prices, f.industry)
    f["strength"] = f.industry.map(sectors.strength).fillna(0.5)
    f["S"] += 0.1 * (f.strength - 0.5)
    sr = outlook.Buffered(f.sort_values("S", ascending=False, kind="stable"))

    caps, large = p["style"]
    day = p["close"].index[t - 2]
    cap = caps.loc[caps["asof"].eq(day)].set_index("code").cap.reindex(f.index)
    f["sizeRank"] = blend.ranks(cap, f.industry)
    mode, short, long = style.regime(p["market"], large, t)
    pref, spread = preference(mode, f.sizeRank, prices.iloc[-1] / prices.iloc[-61] - 1)
    direction = {"中性": 0, "小盘": -1, "大盘": 1}[pref]
    f["S"] += direction * 0.1 * (f.sizeRank.fillna(0.5) - 0.5)
    sz = outlook.Buffered(f.sort_values("S", ascending=False, kind="stable"))
    info = dict(
        signal=str(prices.index[-1].date()),
        capDay=str(day.date()),
        valid=int(valid.sum()),
        sectors=len(sectors),
        leader=sectors.index[0] if len(sectors) >= 2 else None,
        short=short,
        long=long,
        spread=spread,
        mode=mode,
        preference=pref,
    )
    return {"SR": sr, "SZ": sz, "DR": sz, "GD": base}, info, sectors


def report(latest, history, paths, signals):
    books, info, sectors = latest
    picks = books["SZ"].ranked[["industry", "strength", "sizeRank", "S"]].head(30)
    mask = [s["guard"] for s in signals]
    returns = {}
    for key in ("基准", "QF", *BOOKS):
        daily = paths[key].pct_change().iloc[1:]
        returns[key] = float((1 + daily[mask]).prod() - 1) if any(mask) else None
    return dict(
        latest=info,
        history=history,
        guardDays=sum(mask),
        guardReturns=returns,
        sectors=json.loads(
            sectors.reset_index(names="industry").to_json(orient="records")
        ),
        picks=json.loads(picks.reset_index(names="code").to_json(orient="records")),
    )
