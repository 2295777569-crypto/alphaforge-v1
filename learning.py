"""V4.4 walk-forward cross-sectional ranking. See V44_PROTOCOL.md."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from diagnostics import LOOKBACK, MIN_PERIODS, RANKS
from dual import ALPHA_FEATURES as FEATURES, STEP, portfolio

BOOKS = ("FA", "ML", "MG", "MC")
SCORES = ("E", "FA", "ML", "MG")
RIDGE = 0.01


def rank_ic(score, outcome):
    pair = pd.concat([score.reindex(outcome.index), outcome], axis=1).dropna()
    if len(pair) >= 30:
        value = pair.rank().corr().iat[0, 1]
        if np.isfinite(value):
            return float(value)
    return None


@dataclass
class Batch:
    signal: int
    end: int
    rows: int
    gram: np.ndarray
    cross: np.ndarray
    ic: dict


def features(frame):
    return frame[RANKS].set_axis(FEATURES, axis=1)


def mature(close, t, frame):
    """Build one training cross section only once both closes are known."""
    end = t + 1 + STEP
    prices = close.iloc[[t + 1, end]].reindex(columns=frame.index)
    prices = prices.loc[:, (np.isfinite(prices) & (prices > 0)).all()]
    outcome = prices.iloc[1] / prices.iloc[0] - 1
    n = len(outcome)
    if n < 30 or outcome.nunique() < 2:
        return None, None
    ranks = features(frame).loc[outcome.index]
    x = ranks.fillna(0.5).to_numpy()
    x = x - x.mean(axis=0)
    y = outcome.rank(pct=True).to_numpy()
    ic = {k: rank_ic(ranks[k], outcome) for k in FEATURES}
    return Batch(t, end, n, x.T @ x / n, x.T @ (y - y.mean()) / n, ic), outcome


def screening(batches):
    recent = pd.DataFrame([b.ic for b in batches], columns=FEATURES).tail(MIN_PERIODS)
    recent = recent.astype(float)
    mean = recent.mean().where(recent.count() == MIN_PERIODS)
    negative = (recent < 0).sum()
    disabled = mean.index[(mean <= -0.02) & (negative >= 4)].tolist()
    return (
        disabled,
        {k: None if pd.isna(v) else float(v) for k, v in mean.items()},
        negative.to_dict(),
    )


def fit(ranks, batches, active, fallback):
    """Refit on the active submatrix, giving each date equal total weight."""
    if not active:
        return fallback, {}
    ids = [FEATURES.index(k) for k in active]
    gram = np.mean([b.gram for b in batches], axis=0)[np.ix_(ids, ids)]
    rhs = np.mean([b.cross for b in batches], axis=0)[ids]
    coef = np.linalg.solve(gram + RIDGE * np.eye(len(ids)), rhs)
    scores = ranks[active].fillna(0.5) @ coef
    if scores.nunique() < 2:
        return fallback, {}
    return scores, dict(zip(active, coef.tolist()))


def decide(frame, batches, dates, t):
    day = lambda i: str(dates[i].date())
    ready = len(batches) >= MIN_PERIODS
    disabled, mean, negative = screening(batches)
    active = [k for k in FEATURES if k not in disabled]
    base = frame.Alpha
    scores = dict.fromkeys(SCORES, base)
    full, gated = {}, {}
    if ready:
        ranks = features(frame)
        if disabled and active:
            scores["FA"] = ranks[active].mean(axis=1).fillna(base)
        scores["ML"], full = fit(ranks, batches, FEATURES, base)
        scores["MG"], gated = fit(ranks, batches, active, base)
    row = dict(
        signal=day(t),
        ready=ready,
        batches=len(batches),
        rows=sum(b.rows for b in batches),
        first=day(batches[0].signal) if batches else None,
        asOf=day(batches[-1].end) if batches else None,
        disabled=disabled,
        mean=mean,
        negative=negative,
        ML=full,
        MG=gated,
    )
    return scores, row


def top_spread(score, outcome):
    """Diagnostic only. Never replace a top pick missing its subsequent return."""
    picks = score.dropna().nlargest(8).index
    realized = outcome.reindex(picks)
    if len(picks) == 8 and realized.notna().all():
        return float(realized.mean() - outcome.mean())
    return None


def rolling(p, signals, latest, *, study=None):
    close = p["close"]
    dates = close.index
    batches = deque(maxlen=LOOKBACK)
    pending = deque()
    plans, history, evaluations = {}, [], []
    last = len(dates) - 1
    for t in [*sorted(signals), last]:
        # Only completed observations may enter the fit or the IC audit.
        while pending and pending[0][0] + 1 + STEP <= t:
            prev, forecasts = pending.popleft()
            batch, outcome = mature(close, prev, signals[prev])
            if batch is None:
                continue
            batches.append(batch)
            if study is not None:
                study.observe(batch, signals[prev], outcome)
            if forecasts is not None:
                evaluations.append(
                    dict(
                        signal=str(dates[prev].date()),
                        end=str(dates[batch.end].date()),
                        rows=batch.rows,
                        **{
                            k + "Top8": top_spread(v, outcome)
                            for k, v in forecasts.items()
                        },
                        **{k: rank_ic(v, outcome) for k, v in forecasts.items()}
                    )
                )
        frame = latest if t == last else signals[t]
        scores, row = decide(frame, batches, dates, t)
        if study is not None:
            study.decide(t, frame, scores, row, t == last)
        screened = frame.assign(Alpha=scores["MG"])
        if t == last:
            picks = portfolio(screened, "E", 0)
            break
        plans[t] = {
            "FA": portfolio(frame.assign(Alpha=scores["FA"]), "E", 0),
            "ML": portfolio(frame.assign(Alpha=scores["ML"]), "E", 0),
            "MG": portfolio(screened, "E", 0),
            "MC": portfolio(screened, "C", 0),
        }
        history.append(row)
        pending.append((t, scores if row["ready"] else None))

    summary = {}
    for k in SCORES:
        values = [r[k] for r in evaluations if r[k] is not None]
        spreads = [r[k + "Top8"] for r in evaluations if r[k + "Top8"] is not None]
        summary[k] = dict(
            topCount=len(spreads),
            topMean=float(np.mean(spreads)) if spreads else None,
            n=len(values),
            mean=float(np.mean(values)) if values else None,
            positive=float(np.mean(np.array(values) > 0)) if values else None,
        )
    return plans, dict(
        history=history,
        latest=row,
        evaluation=evaluations,
        summary=summary,
        picks=picks[["industry", "side", "Alpha", "Beta", "weight"]]
        .reset_index(names="code")
        .astype(object)
        .where(lambda df: df.notna(), None)
        .to_dict("records"),
    )


def export(report, out):
    def save(name, data):
        data.to_csv(out / name, index=False, encoding="utf-8-sig")

    rows = []
    for v in report["history"]:
        for k in FEATURES:
            rows.append(
                dict(
                    signal=v["signal"],
                    first=v["first"],
                    asOf=v["asOf"],
                    batches=v["batches"],
                    rows=v["rows"],
                    ready=v["ready"],
                    factor=k,
                    meanIC=v["mean"][k],
                    negative=v["negative"][k],
                    disabled=k in v["disabled"],
                    ML=v["ML"].get(k),
                    MG=v["MG"].get(k),
                )
            )
    save("learning.csv", pd.DataFrame(rows))
    save(
        "learning_ic.csv",
        pd.DataFrame(
            report["evaluation"],
            columns=["signal", "end", "rows", *SCORES, *(k + "Top8" for k in SCORES)],
        ),
    )
    save(
        "learning_latest.csv",
        pd.DataFrame(report["picks"]).assign(signal=report["latest"]["signal"]),
    )
