"""Close location, Chaikin money flow and sector participation. See V48_PROTOCOL.md."""

import json

import numpy as np
import pandas as pd

from growth import select
from outlook import percentile

BOOKS = ("PC", "PV", "PI", "PM")
FACTORS = ("location", "cmf", "breadth")
FIELDS = ["industry", *FACTORS, "GQ", *BOOKS]


def rank(p, t, frame):
    if t < 19:
        raise ValueError("量价指标需要 20 个交易日")
    f = frame[["industry", "GQ"]].copy()
    high, low, close, volume = (
        p[k].iloc[t - 19 : t + 1].loc[:, f.index]
        for k in ("high", "low", "close", "volume")
    )
    valid = (
        np.isfinite(high)
        & high.ge(close)
        & close.ge(low)
        & low.gt(0)
        & volume.gt(0)
        & np.isfinite(volume)
    ).all()
    spread = high - low
    daily = ((close - low) - (high - close)).div(spread.where(spread.gt(0)))
    daily = daily.mask(spread.eq(0), 0.0)
    f["location"] = daily.mean().where(valid)
    f["cmf"] = ((daily * volume).sum() / volume.sum()).where(valid)
    positive = f.cmf.dropna().gt(0).groupby(f.industry)
    sectors = positive.mean().loc[positive.size() >= 5]
    f["breadth"] = f.industry.map(sectors)
    # One vote per sector, regardless of the number of eligible constituents.
    stock = percentile(f.cmf)
    industry = f.industry.map(percentile(sectors)).fillna(0.5)
    f["PC"] = 0.8 * f.GQ + 0.2 * percentile(f.location)
    f["PV"] = 0.8 * f.GQ + 0.2 * stock
    f["PI"] = 0.8 * f.GQ + 0.2 * industry
    f["PM"] = 0.8 * f.GQ + 0.1 * (stock + industry)
    return f


def diagnose(p, t, factors):
    """Ex post only. Never provide these returns to rank() or the order plans."""
    start, end = t + 1, t + 21
    dates = p["close"].index
    if end >= len(dates):
        return None
    prices = p["close"].iloc[[start, end]]
    traded = p["volume"].iloc[[start, end]].gt(0).all()
    usable = traded & prices.gt(0).all() & np.isfinite(prices).all()
    returns = (prices.iloc[1] / prices.iloc[0] - 1).where(usable)
    row = dict(
        signal=str(dates[t].date()),
        start=str(dates[start].date()),
        end=str(dates[end].date()),
    )
    for k in FACTORS:
        pairs = factors[[k]].assign(gain=returns).dropna()
        row[k + "Count"] = len(pairs)
        row[k] = None
        if len(pairs) >= 20 and pairs.nunique().min() > 1:
            ranks = pairs.rank()
            row[k] = float(ranks[k].corr(ranks.gain))
    return row


class Study:
    def __init__(self):
        self.snapshots = {}
        self.history = []
        self.plans = {k: {} for k in BOOKS}
        self.orders = []

    def review(self, p, t, frame, *, last):
        f = rank(p, t, frame)
        signal = str(p["close"].index[t].date())
        info = dict(
            signal=signal,
            candidates=len(f),
            valid=int(f.cmf.count()),
            covered=int(f.breadth.count()),
            sectors=int(f.loc[f.breadth.notna(), "industry"].nunique()),
        )
        if last:
            self.latest = info
            self.preview = select(f, [("PM", 20)]).reset_index(names="code")
            return
        self.snapshots[t] = f[list(FACTORS)]
        self.history.append(info)
        for k in BOOKS:
            plan = select(f, [(k, 20)])
            self.plans[k][t] = plan
            self.orders.append(
                dict(
                    signal=signal,
                    book=k,
                    count=len(plan),
                    target=float(plan.weight.sum()),
                    codes=" ".join(plan.index),
                )
            )

    def report(self, p):
        diagnostics = []
        for t, factors in self.snapshots.items():
            row = diagnose(p, t, factors)
            if row is not None:
                diagnostics.append(row)
        return dict(
            history=self.history,
            orders=self.orders,
            latest=self.latest,
            picks=json.loads(self.preview.to_json(orient="records")),
            diagnostics=diagnostics,
        )


def export(report, out):
    ic = ["signal", "start", "end", *(x for k in FACTORS for x in (k + "Count", k))]
    for name, frame in [
        ("flow", pd.DataFrame(report["history"])),
        ("flow_orders", pd.DataFrame(report["orders"])),
        ("flow_ic", pd.DataFrame(report["diagnostics"], columns=ic)),
        (
            "flow_latest",
            pd.DataFrame(report["picks"], columns=["code", *FIELDS, "weight"]).assign(
                signal=report["latest"]["signal"]
            ),
        ),
    ]:
        frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
