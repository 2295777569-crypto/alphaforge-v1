"""Target-level T/U blend and sequential factor tests (V41_PROTOCOL.md)."""

import json
import pandas as pd

from outlook import Buffered

BOOKS = ("TU", "QF", "CF", "VL")
FACTORS = ("recurring", "cashflow", "yieldRank")


def ranks(values, industry):
    groups = values.groupby(industry)
    n = groups.transform("count")
    return (groups.rank() - 1) / (n - 1).where(n >= 5)


def plans(p, t, reference):
    """Keep coverage separate from neutral scores and never mutate T's ranking."""
    f = reference.ranked.copy()
    dates = p["close"].index
    day = dates[t - 2]
    caps = p["style"][0]
    cap = caps.loc[caps["asof"].eq(day)].set_index("code").TOTAL_MARKET_CAP
    annual = 4 / f["asof"].dt.quarter
    equity = f.BPS.where(f.BPS > 0)
    financial = f.industry.isin(["银行", "非银金融"])
    values = (
        annual * f.DEDUCT_BASIC_EPS / equity,
        (annual * f.MGJYXJJE / equity).mask(financial),
        annual * f.PARENT_NETPROFIT / cap.reindex(f.index).where(lambda x: x > 0),
    )
    info = dict(signal=str(dates[t].date()), capDay=str(day.date()), candidates=len(f))
    books = {"TU": reference}
    for key, factor, raw in zip(BOOKS[1:], FACTORS, values):
        score = ranks(raw, f.industry)
        info[factor] = float(score.notna().mean())
        f[factor] = score
        f["S"] += 0.10 * (score.fillna(0.5) - 0.5)
        books[key] = Buffered(f.sort_values("S", ascending=False, kind="stable"))
    return books, info


def report(latest, history, paths, signals):
    books, info = latest
    picks = (
        books["VL"]
        .ranked[["industry", "asof", "release", *FACTORS, "S"]]
        .head(30)
        .copy()
    )
    for col in ("asof", "release"):
        picks[col] = picks[col].dt.strftime("%Y-%m-%d")
    weak = [s["votes"] < 2 for s in signals]
    returns = {}
    for key in ("基准", "T", "U", *BOOKS):
        daily = paths[key].pct_change().iloc[1:]
        returns[key] = float((1 + daily[weak]).prod() - 1)
    return dict(
        latest=info,
        history=history,
        weakDays=sum(weak),
        weakReturns=returns,
        picks=json.loads(picks.reset_index(names="code").to_json(orient="records")),
    )
