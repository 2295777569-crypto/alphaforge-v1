"""Causal quality and margin experiments. Rules are fixed in V36_PROTOCOL.md."""

import json

import numpy as np
import pandas as pd

import blend
import sector_cycle
import style
import outlook

from dual import RISK, portfolio
from risk_weights import capped_allocation


def signal_positions(dates, step):
    return [*range(300, len(dates) - 1, step), len(dates) - 1]


def count_for(breadth):
    return 20 if breadth >= 0.60 else 30 if breadth < 0.40 else 25


def known_finance(finance, day):
    known = finance.loc[
        (finance.release < day)
        & (finance["asof"] < day)
        & (finance["asof"] >= day - pd.DateOffset(days=600))
    ]
    return (
        known.sort_values(["asof", "release"])
        .drop_duplicates("code", keep="last")
        .set_index("code")
    )


def score(p, t, frame):
    finance, flows = p["quality"]
    dates = p["close"].index
    day, flow_day = dates[t], dates[t - 2]
    latest = known_finance(finance, day)
    margin = flows.loc[flows["asof"].eq(flow_day)].set_index("code")
    f = frame[["industry", "Alpha"]].join(latest).join(margin[["flow"]])
    coverage = f[["YSTZ", "SJLTZ", "roe"]].notna().all(axis=1).mean()
    flow_coverage = f.flow.notna().mean()
    if f.empty or min(coverage, flow_coverage) < 0.7:
        raise ValueError(
            f"{day.date()} 财报覆盖 {coverage:.1%}、融资覆盖 {flow_coverage:.1%}，至少需要 70%"
        )
    ranks = f[["YSTZ", "SJLTZ", "roe", "flow"]].rank(pct=True).fillna(0.5)
    f["growth"] = (ranks.YSTZ + ranks.SJLTZ) / 2
    f["quality"] = ranks.roe
    f["margin"] = ranks.flow
    f["K"] = 0.50 * f.Alpha + 0.25 * f.growth + 0.25 * f.quality
    f["L"] = 0.8 * f.K + 0.2 * f.margin
    recent = p["close"].iloc[t - 59 : t + 1][f.index]
    breadth = float((recent.iloc[-1] > recent.mean()).mean())
    info = dict(
        signal=str(day.date()),
        flowDay=str(flow_day.date()),
        candidates=len(f),
        financial=float(coverage),
        margin=float(flow_coverage),
        breadth=breadth,
        count=count_for(breadth),
    )
    return f, info


def plans(p, t, frame):
    f, info = score(p, t, frame)
    books = {k: portfolio(f.assign(Alpha=f[k]), "C", 0) for k in ("K", "L")}
    count = info["count"]
    dynamic = f.loc[f.L.nlargest(count).index].copy()
    raw = pd.Series(1 / count, index=dynamic.index)
    dynamic["weight"] = np.minimum(
        raw,
        capped_allocation(
            raw,
            dynamic.industry,
            min(1.0, raw.sum()),
            RISK["max_pos_weight"],
            RISK["industry_cap"],
        ),
    )
    books["M"] = dynamic
    if "style" in p:
        added, info["style"] = style.tilt(p, t, f)
        books.update(added)
        books["Q"] = books["L"]
        if "guidance" in p:
            added, info["outlook"] = outlook.plans(p, t, f)
            books.update(added)
            if p.get("blend"):
                added, info["blend"] = blend.plans(p, t, books["T"])
                books.update(added)
                if p.get("sector_rotation"):
                    added, info["sectorCycle"], _ = sector_cycle.plans(
                        p, t, books["QF"]
                    )
                    books.update(added)
    info.update(selected=len(dynamic), target=float(dynamic.weight.sum()))
    return books, info


def latest_report(p, frame, history):
    books, info = plans(p, len(p["close"]) - 1, frame)
    info.pop("style", None)
    info.pop("outlook", None)
    info.pop("blend", None)
    info.pop("sectorCycle", None)
    selected = books["M"].copy()
    for k in ("asof", "release"):
        selected[k] = selected[k].dt.strftime("%Y-%m-%d")
    return dict(
        history=history,
        latest=info,
        picks=json.loads(selected.reset_index(names="code").to_json(orient="records")),
    )
