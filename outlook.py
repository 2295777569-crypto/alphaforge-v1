"""V3.8 industry, issuer guidance and rank retention experiments."""

from dataclasses import dataclass
import json

import pandas as pd

from dual import portfolio


def percentile(values):
    n = values.count()
    if n < 2:
        return pd.Series(0.5, index=values.index)
    return ((values.rank() - 1) / (n - 1)).fillna(0.5)


def climate(p, t, frame):
    window = slice(t - 59, t + 1)
    close = p["close"].iloc[window][frame.index]
    valid = close.notna() & p["volume"].iloc[window][frame.index].gt(0)
    inputs = (
        frame.loc[valid.sum().eq(60), ["industry", "YSTZ", "SJLTZ"]].dropna().copy()
    )
    inputs["above"] = close.iloc[-1] > close.mean()
    sectors = inputs.groupby("industry")
    summary = sectors.agg({"YSTZ": "median", "SJLTZ": "median", "above": "mean"})
    summary = summary.loc[sectors.size() >= 5]
    ranks = summary.apply(percentile).mean(axis=1)
    return frame.industry.map(ranks).fillna(0.5), len(summary)


def change(records, day, codes):
    # Rank only stocks in today's candidate set. No same-day disclosures.
    rows = (
        records.loc[
            records.code.isin(codes)
            & records.notice.between(
                day - pd.DateOffset(days=550), day, inclusive="left"
            )
        ]
        .sort_values(["code", "notice", "period"])
        .drop_duplicates(["code", "notice"], keep="last")
    )
    prev = rows.groupby("code")[["notice", "period", "growth"]].shift()
    ok = (
        (day - rows.notice).dt.days.le(180)
        & (rows.notice - prev.notice).dt.days.le(370)
        & rows.period.ge(prev.period)
    )
    rows["delta"] = (rows.growth - prev.growth).where(ok)
    rows["previous"] = prev.notice
    return (
        rows.drop_duplicates("code", keep="last")
        .set_index("code")[["notice", "previous", "delta"]]
        .reindex(codes)
    )


@dataclass
class Buffered:
    ranked: pd.DataFrame
    retention: int = 30

    def select(self, held, pending):
        top = self.ranked.index[: self.retention]
        keep = [code for code in top if code in held and code not in pending]
        selected = (keep + [code for code in top if code not in keep])[:20]
        f = self.ranked.loc[selected]
        return portfolio(f.assign(Alpha=f.S), "C", 0)


def plans(p, t, frame):
    day = p["close"].index[t]
    f = frame.join(change(p["guidance"], day, frame.index))
    f["climate"], sectors = climate(p, t, f)
    f["R"] = 0.8 * f.L + 0.2 * f.climate
    f["S"] = f.R + 0.1 * (percentile(f.delta) - 0.5)
    books = {k: portfolio(f.assign(Alpha=f[k]), "C", 0) for k in ("R", "S")}
    books["T"] = Buffered(f.sort_values("S", ascending=False, kind="stable"))
    info = dict(
        signal=str(day.date()),
        candidates=len(f),
        sectors=sectors,
        comparable=int(f.delta.count()),
        coverage=float(f.delta.notna().mean()),
    )
    return books, info


def report(latest, history):
    books, info = latest
    picks = books["S"][
        ["industry", "climate", "previous", "notice", "delta", "R", "S", "weight"]
    ].copy()
    for col in ("notice", "previous"):
        picks[col] = picks[col].dt.strftime("%Y-%m-%d")
    return dict(
        latest=info,
        history=history,
        picks=json.loads(picks.reset_index(names="code").to_json(orient="records")),
    )
