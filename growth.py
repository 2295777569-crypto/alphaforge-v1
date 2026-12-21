"""Earnings, relative small caps and industry leaders. See V46_PROTOCOL.md."""

import json
from math import ceil

import pandas as pd

from dual import RISK
from outlook import percentile
from sector_cycle import industries

BOOKS = ("GQ", "GA", "GX", "GS", "GL", "GM", "GW", "GV")


def earnings(finance, notices, day):
    # Select the latest available period before testing completeness. Do not
    # substitute an older valid report when the latest one is incomplete.
    known = (
        finance.loc[
            (finance.release < day)
            & finance["asof"].between(
                day - pd.DateOffset(days=600), day, inclusive="left"
            )
        ]
        .sort_values(["code", "asof", "release"])
        .drop_duplicates(["code", "asof"], keep="last")
    )
    prior = known.groupby("code")[["asof", "SJLTZ"]].shift()
    consecutive = known["asof"].eq(prior["asof"] + pd.offsets.QuarterEnd())
    latest = (
        known.assign(acceleration=(known.SJLTZ - prior.SJLTZ).where(consecutive))
        .drop_duplicates("code", keep="last")
        .set_index("code")
    )
    disclosed = notices.loc[
        notices.notice.between(day - pd.DateOffset(days=550), day, inclusive="left")
    ]
    pairs = disclosed.merge(
        latest[["asof", "reported"]].reset_index(),
        left_on=["code", "period"],
        right_on=["code", "asof"],
        how="inner",
    )
    last = (
        pairs.loc[pairs.notice < pairs.reported]
        .sort_values("notice")
        .drop_duplicates("code", keep="last")
        .set_index("code")
    )
    latest["forecast"] = last.growth
    latest["notice"] = last.notice
    latest["surprise"] = latest.SJLTZ - latest.forecast
    return latest


def rank(p, t, frame):
    caps, notices = p["growth"]
    dates = p["close"].index
    day, cap_day = dates[t], dates[t - 2]
    known = earnings(p["focus"], notices, day)
    size = caps.loc[caps["asof"].eq(cap_day)].set_index("code")[
        ["cap", "TOTAL_MARKET_CAP"]
    ]
    f = frame[["industry", "Alpha"]].join(known).join(size)
    coverage = float(f.cap.notna().mean())
    if coverage < 0.9:
        raise ValueError(f"{cap_day.date()} 流通市值覆盖不足 90%")
    small = percentile(f.cap).le(1 / 3) & f.cap.notna()
    valid = f[["YSTZ", "SJLTZ", "roe"]].notna().all(axis=1)
    f = f.loc[valid].copy()
    f["GQ"] = f[["YSTZ", "SJLTZ", "roe", "Alpha"]].apply(percentile).mean(axis=1)
    f["GA"] = 0.80 * f.GQ + 0.20 * percentile(f.acceleration)
    f["GX"] = 0.85 * f.GA + 0.15 * percentile(f.surprise)
    positive = f[["YSTZ", "SJLTZ", "PARENT_NETPROFIT", "roe"]].gt(0).all(axis=1)
    f["GS"] = f.GX.where(positive & small.reindex(f.index))

    window = slice(t - 125, t + 1)
    close = p["close"].iloc[window][frame.index]
    traded = (close.gt(0) & p["volume"].iloc[window][frame.index].gt(0)).all()
    prices = close.loc[:, traded]
    sectors = industries(prices, frame.industry)
    strong = sectors.index[: ceil(len(sectors) / 3)]
    f["strength"] = f.industry.map(sectors.strength)
    f["momentum"] = (prices.iloc[-6] / prices.iloc[-66] - 1).reindex(f.index)
    leaders = f.loc[f.industry.isin(strong) & f.momentum.notna()].copy()
    group = leaders.groupby("industry")
    leaders["GL"] = (
        0.4 * leaders.GX
        + 0.4 * group.momentum.transform(percentile)
        + 0.2 * group.TOTAL_MARKET_CAP.transform(percentile)
    )
    f["GL"] = leaders.GL.where(group.GL.rank(method="first", ascending=False) <= 4)
    info = dict(
        signal=str(day.date()),
        capDay=str(cap_day.date()),
        capCoverage=coverage,
        candidates=len(frame),
        financial=len(f),
        accelerations=int(f.acceleration.count()),
        surprises=int(f.surprise.count()),
        smallEligible=int(f.GS.count()),
        leaderEligible=int(f.GL.count()),
        sectors=len(sectors),
        strong=list(strong),
    )
    return f, info


def select(frame, sleeves, *, max_names=None):
    selected = {}
    counts = {}
    for key, limit in sleeves:
        used = 0
        ranked = frame[key].dropna().sort_values(ascending=False, kind="stable")
        for code in ranked.index:
            if max_names is not None and len(selected) >= max_names:
                break
            sector = frame.at[code, "industry"]
            if code in selected or counts.get(sector, 0) >= 4:
                continue
            selected[code] = key
            counts[sector] = counts.get(sector, 0) + 1
            used += 1
            if used == limit:
                break
    plan = frame.loc[list(selected)].copy()
    plan["sleeve"] = list(selected.values())
    plan["weight"] = min(0.05, RISK["max_pos_weight"], RISK["industry_cap"] / 4)
    return plan


def allocate(frame, votes):
    mode, small, budget = (
        ("弱市", 4, 0.10),
        ("弱市", 4, 0.35),
        ("中性", 10, 0.75),
        ("强市", 12, 1.0),
    )[votes]
    books = {k: select(frame, [(k, 20)]) for k in BOOKS[:5]}
    books["GM"] = select(frame, [("GS", 10), ("GL", 10)])
    dynamic = books["GW"] = select(frame, [("GS", small), ("GL", 20 - small)])
    books["GV"] = dynamic.assign(weight=dynamic.weight * budget)
    info = dict(
        mode=mode,
        votes=votes,
        budget=budget,
        smallSlots=small,
        leaderSlots=20 - small,
        small=int(dynamic.sleeve.eq("GS").sum()),
        leaders=int(dynamic.sleeve.eq("GL").sum()),
        target=float(books["GV"].weight.sum()),
    )
    return books, info


def rolling(
    p,
    signals,
    latest,
    risks,
    *,
    protection=None,
    participation=None,
    retention=None,
    mix=None,
    neutral=None,
    expect=None,
):
    dates = p["close"].index
    history = []
    plans = {}
    orders = []
    for t, frame in [*signals.items(), (len(dates) - 1, latest)]:
        ranked, info = rank(p, t, frame)
        books, state = allocate(ranked, risks[t]["votes"])
        info.update(state)
        if neutral is not None:
            allocation = neutral.review(
                p,
                t,
                ranked,
                risks[t],
                protection.flags.guard.iat[t],
                last=t == len(dates) - 1,
            )
            if expect is not None:
                expect.review(p, t, ranked, allocation, last=t == len(dates) - 1)
        if mix is not None:
            mix.review(
                p,
                t,
                ranked,
                risks[t],
                protection.flags.guard.iat[t],
                last=t == len(dates) - 1,
            )
        if retention is not None:
            retention.review(t, ranked, info["signal"], last=t == len(dates) - 1)
        if participation is not None:
            participation.review(p, t, ranked, last=t == len(dates) - 1)
        if protection is not None:
            protection.review(t, books["GQ"], last=t == len(dates) - 1)
        if t == len(dates) - 1:
            break
        plans[t] = books
        history.append(info)
        for k, plan in books.items():
            orders.append(
                dict(
                    signal=info["signal"],
                    book=k,
                    count=len(plan),
                    target=float(plan.weight.sum()),
                    codes=" ".join(plan.index),
                )
            )
    columns = [
        "industry",
        "sleeve",
        "weight",
        "asof",
        "reported",
        "release",
        "notice",
        "YSTZ",
        "SJLTZ",
        "roe",
        "acceleration",
        "forecast",
        "surprise",
        "GX",
        "strength",
        "momentum",
        "cap",
        "TOTAL_MARKET_CAP",
    ]
    preview = books["GV"][columns].reset_index(names="code")
    for key in ("asof", "reported", "release", "notice"):
        preview[key] = preview[key].dt.strftime("%Y-%m-%d")
    return plans, dict(
        history=history,
        latest=info,
        orders=orders,
        picks=json.loads(preview.to_json(orient="records")),
        fields=list(preview.columns),
    )


def export(report, out):
    rows = [dict(v, strong="、".join(v["strong"])) for v in report["history"]]
    for name, frame in [
        ("growth", pd.DataFrame(rows)),
        ("growth_orders", pd.DataFrame(report["orders"])),
        (
            "growth_latest",
            pd.DataFrame(report["picks"], columns=report["fields"]).assign(
                signal=report["latest"]["signal"]
            ),
        ),
    ]:
        frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
