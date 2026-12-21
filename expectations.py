"""Issuer guidance, comparable year-on-year changes and historical beats."""

import json

import pandas as pd

from neutral import Selection, windows
from outlook import percentile

BOOKS = ("PG", "PD", "PB", "PX", "PY")
ALL = ("R50", *BOOKS[:-1], "NC", "PY")
DATES = [
    "recent",
    "period",
    "prior",
    "priorPeriod",
    "asof",
    "notice",
    "reported",
    "release",
]
FIELDS = [
    "industry",
    "GQ",
    *DATES,
    "mid",
    "priorMid",
    "delta",
    "lower",
    "upper",
    "SJLTZ",
    "beat",
]


def recent(records, day):
    """Choose disclosures by date first, even when the newest value is absent."""
    rows = records.loc[
        records.notice.between(day - pd.DateOffset(days=550), day, inclusive="left")
    ].sort_values(["period", "notice"])
    current = (
        rows.loc[rows.notice >= day - pd.DateOffset(days=90)]
        .drop_duplicates("code", keep="last")[["code", "notice", "period", "growth"]]
        .rename(columns={"notice": "recent", "growth": "mid"})
    )
    current["priorPeriod"] = current.period - pd.DateOffset(years=1)
    prior = rows[["code", "period", "notice", "growth"]].rename(
        columns={"period": "priorPeriod", "notice": "prior", "growth": "priorMid"}
    )
    pairs = current.merge(prior, on=["code", "priorPeriod"])
    last = (
        pairs.loc[pairs.prior < pairs.recent]
        .sort_values("prior")
        .drop_duplicates("code", keep="last")
    )
    result = current.merge(
        last[["code", "prior", "priorMid"]], on="code", how="left"
    ).set_index("code")
    result["delta"] = result.mid - result.priorMid
    return result


def factors(frame, records, day):
    # GQ's notice already identifies the last pre-report guidance (growth.earnings).
    # Join on all three keys so later corrections and other periods cannot leak in.
    f = frame[
        ["industry", "GQ", "asof", "notice", "reported", "release", "SJLTZ"]
    ].copy()
    f = f.join(recent(records, day))
    bounds = records.set_index(["code", "period", "notice"])[["lower", "upper"]]
    keys = pd.MultiIndex.from_arrays([f.index, f["asof"], f.notice])
    f[["lower", "upper"]] = bounds.reindex(keys).to_numpy()
    valid = f[["lower", "upper", "SJLTZ"]].notna().all(axis=1)
    difference = (f.SJLTZ > f.upper).astype(int) - (f.SJLTZ < f.lower).astype(int)
    f["beat"] = difference.where(valid)
    f["PG"] = f.GQ + 0.2 * (percentile(f.mid) - 0.5)
    f["PD"] = f.GQ + 0.2 * (percentile(f.delta) - 0.5)
    f["PB"] = f.GQ + 0.1 * f.beat.fillna(0)
    f["PX"] = (f.PG + f.PB) / 2
    return f


def rows(frame, fields):
    out = frame[fields].reset_index(names="code")
    for field in DATES:
        out[field] = out[field].dt.strftime("%Y-%m-%d")
    return json.loads(out.to_json(orient="records"))


class Study:
    def __init__(self):
        self.plans = {k: {} for k in BOOKS}
        self.history = []
        self.orders = []
        self.sources = {}
        self.picks = []

    def review(self, p, t, frame, state, *, last):
        day = p["close"].index[t]
        f = factors(frame, p["growth"][1], day)
        info = dict(
            signal=str(day.date()),
            candidates=len(f),
            forecasts=int(f.mid.count()),
            pairs=int(f.delta.count()),
            matched=int(f.beat.count()),
            above=int(f.beat.eq(1).sum()),
            below=int(f.beat.eq(-1).sum()),
            mode=state["mode"],
            budget=state["budget"],
        )
        limits = dict.fromkeys(f.industry.unique(), 4)
        selections = {}
        for k in BOOKS[:-1]:
            ranked = f.assign(score=f[k]).sort_values(
                "score", ascending=False, kind="stable"
            )
            selections[k] = Selection(ranked, limits, 1.0)
        selections["PY"] = Selection(selections["PX"].ranked, limits, state["budget"])
        if last:
            self.latest = info
            self.preview = selections
            return
        self.history.append(info)
        for k in BOOKS:
            self.plans[k][t] = selections[k]

    def record(self, k, t, dates, plan, fees, turnover, exposure):
        day = str(dates[t].date())
        self.orders.append(
            dict(
                signal=day,
                executed=str(dates[t + 1].date()),
                book=k,
                codes=" ".join(plan.index),
                count=len(plan),
                target=float(plan.weight.sum()),
                exposure=float(exposure),
                fees=float(fees),
                turnover=float(turnover),
                forecasts=int(plan.mid.count()),
                pairs=int(plan.delta.count()),
                above=int(plan.beat.eq(1).sum()),
                below=int(plan.beat.eq(-1).sum()),
            )
        )
        unique = plan.loc[[c for c in plan.index if (day, c) not in self.sources]]
        if not unique.empty:
            for r in rows(unique, FIELDS):
                self.sources[day, r["code"]] = dict(signal=day, **r)

    def finish(self, k, held):
        plan = self.preview[k].select(held)
        for r in rows(plan, [*FIELDS, "score", "weight"]):
            self.picks.append(dict(book=k, signal=self.latest["signal"], **r))

    def report(self, paths):
        return dict(
            latest=self.latest,
            history=self.history,
            orders=self.orders,
            sources=list(self.sources.values()),
            picks=self.picks,
            windows=windows(paths, ALL),
        )


def export(report, out):
    for name, fields in [
        ("history", list(report["latest"])),
        (
            "orders",
            [
                "signal",
                "executed",
                "book",
                "codes",
                "count",
                "target",
                "exposure",
                "fees",
                "turnover",
                "forecasts",
                "pairs",
                "above",
                "below",
            ],
        ),
        ("sources", ["signal", "code", *FIELDS]),
        ("picks", ["book", "signal", "code", *FIELDS, "score", "weight"]),
        ("windows", ["start", "end", *ALL]),
    ]:
        pd.DataFrame(report[name], columns=fields).to_csv(
            out / ("expect_" + name + ".csv"), index=False, encoding="utf-8-sig"
        )
