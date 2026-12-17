"""V4.0 multi-factor and sleeve allocation. See V40_PROTOCOL.md."""

import json
import numpy as np
import pandas as pd

from diagnostics import LOOKBACK, MIN_PERIODS, adaptive_frame, adaptive_weights
from dual import ALPHA_FEATURES, portfolio, scores, beta_weights
from style import regime
from trend import HOLDOUT_START

BOOKS = ("X", "Y", "Z")
TILTS = {
    "小盘": ["残差20", "残差60", "行业相对", "正残差比例"],
    "大盘": ["弱市表现", "低残差波动"],
}


def weights(ic, t):
    """Downweight noisy IC series. Missing batches still age earlier evidence."""
    known = ic.loc[ic.index <= t, ALPHA_FEATURES].tail(LOOKBACK)
    decay = 0.5 ** (np.arange(len(known))[::-1] / 4)
    weighted = known.mul(decay, axis=0)
    total = weighted.sum()
    mass = known.notna().mul(decay, axis=0).sum()
    mean = total / mass.where(mass > 0)
    magnitude = weighted.abs().sum()
    agreement = total.abs() / magnitude.where(magnitude > 0)
    adjustment = (5 * mean * agreement).clip(-0.5, 0.5)
    raw = 1 + adjustment.where(known.count() >= MIN_PERIODS, 0).fillna(0)
    return raw / raw.sum()


def tilt(base, mode):
    if mode == "分歧":
        return base.copy()
    names = TILTS[mode]
    result = 0.75 * base
    result.loc[names] += 0.25 / len(names)
    return result


def plans(p, t, frame, base, state):
    mode, short, long = regime(p["market"], p["allocation"], t)
    adjusted = tilt(base, mode)
    x = adaptive_frame(frame, base)
    y = adaptive_frame(frame, adjusted)
    votes = state["votes"]
    beta = (4, 4, 12, 16)[votes]
    books = dict(
        X=portfolio(x, "H", 0),
        Y=portfolio(y, "H", 0),
        Z=portfolio(y, "H", 0, counts=(beta, 20 - beta)),
    )
    z = books["Z"]
    info = dict(
        signal=state["signal"],
        mode=mode,
        short=short,
        long=long,
        votes=votes,
        beta=beta,
        alpha=20 - beta,
        betaWeight=float(z.weight[z.side == "Beta"].sum()),
        alphaWeight=float(z.weight[z.side == "Alpha"].sum()),
        base=base.to_dict(),
        adjusted=adjusted.to_dict(),
    )
    return books, info


def rolling(p, signals, ic, states):
    result = {}
    for t, frame in signals.items():
        plans_t, info = plans(p, t, frame, weights(ic, t), states[t])
        info["executed"] = str(p["close"].index[t + 1].date())
        result[t] = plans_t, info
    return result


def report(p, frame, ic, states, history):
    t = len(p["close"]) - 1
    books, info = plans(p, t, frame, weights(ic, t), states[t])
    picks = books["Z"][["industry", "side", "Alpha", "Beta", "weight"]].reset_index(
        names="code"
    )
    return dict(
        latest=info, history=history, picks=json.loads(picks.to_json(orient="records"))
    )


def frozen_plans(p, signals, ic, states, start):
    """Freeze both learned sleeves before the unseen interval, with no warm holdings."""
    cutoff = start + HOLDOUT_START
    days = [t for t in signals if t > cutoff]
    if not days:
        raise ValueError("冻结检验缺少分界日之后的调仓信号")
    dates = p["close"].index
    base = weights(ic, cutoff)
    control = adaptive_weights(ic, cutoff)
    beta = beta_weights(p, cutoff)
    result = {k: {} for k in ("H", *BOOKS)}
    for t in days:
        frame = scores(p, t, fixed_beta=beta)
        books, _ = plans(p, t, frame, base, states[t])
        books["H"] = portfolio(adaptive_frame(frame, control), "H", 0)
        for k, book in books.items():
            result[k][t] = book
    return (
        days[0],
        result,
        dict(
            cutoff=str(dates[cutoff].date()),
            start=str(dates[days[0]].date()),
            end=str(dates[-1].date()),
            days=len(dates) - 1 - days[0],
            base=base.to_dict(),
            control=control.to_dict(),
            beta=dict(beta),
        ),
    )
