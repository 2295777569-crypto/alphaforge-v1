"""Read-only analysis for AlphaForge reports. Returns are decimals throughout."""

import numpy as np
import pandas as pd

from dual import ALPHA_FEATURES, RISK, STEP, CFG
from factors import FACTOR_META

YEAR = 252
MIN_PERIODS = 6
LOOKBACK = 12
NAMES = ALPHA_FEATURES + ["Alpha"]
RANKS = ["rank_" + k for k in ALPHA_FEATURES]


def matured_ic(close, signals):
    """At signal t use only returns ending at t+1+STEP, timestamped by that end."""
    rows = {}
    for t, frame in signals.items():
        end = t + 1 + STEP
        if end >= len(close):
            continue
        outcome = (close.iloc[end] / close.iloc[t + 1] - 1).reindex(frame.index)
        row = {}
        for name in NAMES:
            pair = pd.concat([frame[name], outcome], axis=1).dropna()
            # Rank within valid pairs, averaging ties. Flat ranks carry no IC.
            row[name] = pair.rank().corr().iat[0, 1] if len(pair) >= 30 else np.nan
        rows[end] = row
    return pd.DataFrame.from_dict(rows, orient="index", columns=NAMES).sort_index()


def adaptive_weights(ic, t):
    """Use the last twelve completed cohorts, never the incomplete forward label."""
    known = ic.loc[ic.index <= t, ALPHA_FEATURES].tail(LOOKBACK)
    mean = known.mean().where(known.count() >= MIN_PERIODS, 0.0)
    scale = 1 + (5 * mean).clip(-0.5, 0.5)
    return scale / scale.sum()


def adaptive_frame(frame, weights):
    copy = frame.copy()
    if weights.nunique() > 1:
        # Mean of valid ranks with missing features excluded, as in E.
        ranks = frame[RANKS].set_axis(ALPHA_FEATURES, axis=1)
        copy["Alpha"] = ranks.mul(weights).sum(axis=1) / ranks.notna().mul(weights).sum(
            axis=1
        )
    return copy


def factor_report(ic, t, dates):
    weights = adaptive_weights(ic, t)
    known = ic.loc[ic.index <= t].tail(LOOKBACK)
    rows = []
    for name in NAMES:
        v = known[name].dropna()
        rows.append(
            dict(
                name=name,
                n=len(v),
                mean=float(v.mean()) if len(v) else None,
                positive=float((v > 0).mean()) if len(v) else None,
                last=float(v.iloc[-1]) if len(v) else None,
                date=str(dates[v.index[-1]].date()) if len(v) else None,
                weight=weights.get(name),
            )
        )
    return rows


def annual_windows(nav, target):
    # Require a preceding and subsequent year to classify a calendar year as full.
    windows = nav.pct_change(periods=YEAR, fill_method=None).dropna()
    years = []
    daily = nav.pct_change(fill_method=None).dropna()
    for year, values in daily.groupby(daily.index.year):
        total = float((1 + values).prod() - 1)
        complete = nav.index[0].year < year < nav.index[-1].year and len(values) >= 200
        years.append(
            dict(
                year=int(year),
                days=len(values),
                total=total,
                complete=bool(complete),
                hit=bool(total >= target - 1e-12) if complete else None,
            )
        )
    return dict(
        years=years,
        windows=len(windows),
        hit=float((windows >= target - 1e-12).mean()) if len(windows) else None,
        latest=float(windows.iloc[-1]) if len(windows) else None,
    )


def selection_reasons(latest, parts):
    """Explain the actual selection score within each sleeve."""
    ranks = latest.groupby("side").cumcount() + 1
    rows = []
    for code, row in latest.iterrows():
        if row.side == "Alpha":
            values = row[RANKS].astype(float).set_axis(ALPHA_FEATURES).dropna()
            why = "、".join(f"{k} {v:.0%}" for k, v in values.nlargest(2).items())
        else:
            values = pd.Series(parts[code]).dropna()
            why = "、".join(
                f"{FACTOR_META[k][2]} {v:+.3f}" for k, v in values.nlargest(2).items()
            )
        rows.append(dict(rank=int(ranks[code]), score=float(row[row.side]), reason=why))
    return rows


def rotation(p):
    """Lag membership one day, then equally weight available constituent returns."""
    ret = p["ret"].tail(60)
    industry = p["industry"].tail(61).shift().iloc[1:]
    eligible = p["eligible"].tail(61).iloc[:-1].to_numpy()
    obs = pd.DataFrame(
        dict(
            day=np.repeat(np.arange(len(ret)), ret.shape[1]),
            industry=industry.to_numpy().ravel(),
            r=ret.to_numpy().ravel(),
        )
    )
    g = obs.loc[eligible.ravel()].groupby(["day", "industry"]).r
    daily = g.mean().where(g.count() >= 3).unstack().reindex(range(len(ret)))
    market = (1 + p["market"].tail(20)).prod() - 1

    def compound(d):
        return (1 + d).prod(min_count=len(d)) - 1

    now = compound(daily.tail(20))
    prior = compound(daily.iloc[-40:-20])
    change = prior.rank(ascending=False, method="min") - now.rank(
        ascending=False, method="min"
    )
    frame = pd.DataFrame(
        dict(
            recent=now,
            previous=prior,
            change=change,
            excess=now - market,
            sixty=compound(daily),
            count=g.count().unstack().reindex(range(len(ret))).iloc[-1],
        )
    )
    return frame.dropna(subset=["recent"]).sort_values("recent", ascending=False)


def risk_profile(p, weights):
    """Current weights as a fixed-mix historical proxy. No future returns."""
    w = weights[weights > 0].astype(float)
    hist = p["ret"].iloc[-60:][w.index]
    groups = p["industry"].iloc[-1].reindex(w.index)
    sector = w.groupby(groups.to_numpy()).sum()
    complete = hist.notna().all().all() and len(hist) == 60
    out = dict(
        cash=max(0.0, 1.0 - float(w.sum())),
        count=len(w),
        largest=float(w.max()) if len(w) else 0.0,
        sector=float(sector.max()) if len(w) else 0.0,
        sectorName=sector.idxmax() if len(w) else None,
        health=None,
        checks={},
        vol=None,
        drawdown=None,
        recent=None,
        pair=None,
        rows=[],
    )
    if not len(w):
        return out
    corr = hist.corr(min_periods=60)
    corr = corr.mask(np.eye(len(w), dtype=bool))
    variance_share = pd.Series(np.nan, index=w.index)
    if complete:
        daily = hist @ w
        wealth = np.r_[1.0, (1 + daily.to_numpy()).cumprod()]
        out.update(
            vol=float(daily.std() * np.sqrt(YEAR)),
            recent=float((1 + daily.tail(20)).prod() - 1),
            drawdown=float((wealth / np.maximum.accumulate(wealth) - 1).min()),
        )
        marginal = w * (hist.cov() @ w)
        if marginal.sum() > 1e-14:
            variance_share = marginal / marginal.sum()
    for code, weight in w.items():
        sims = corr[code].dropna()
        r = hist[code]
        out["rows"].append(
            dict(
                code=code,
                industry=groups[code],
                weight=float(weight),
                risk=(
                    float(variance_share[code])
                    if pd.notna(variance_share[code])
                    else None
                ),
                vol=float(r.std() * np.sqrt(YEAR)) if r.notna().all() else None,
                peer=sims.idxmax() if len(sims) else None,
                corr=float(sims.max()) if len(sims) else None,
            )
        )
    out["rows"].sort(
        key=lambda r: r["risk"] if r["risk"] is not None else -np.inf, reverse=True
    )
    valid = [r for r in out["rows"] if r["corr"] is not None]
    if valid:
        pair = max(valid, key=lambda r: r["corr"])
        out["pair"] = [pair["code"], pair["peer"], pair["corr"]]
    checks = {
        "单股上限": out["largest"] <= RISK["max_pos_weight"] + 1e-9,
        "行业上限": out["sector"] <= RISK["industry_cap"] + 1e-9,
        "相关性": out["pair"][2] <= 0.80 if valid and len(valid) == len(w) else None,
        "回撤": (
            out["drawdown"] > CFG["v1"]["risk"]["drawdown_alert"] if complete else None
        ),
    }
    out["checks"] = checks
    if None not in checks.values():
        out["health"] = 25 * sum(checks.values())
    return out


def rebalance_review(prices, snapshots, swaps=None):
    """Compare actual E fills vs leaving the previous holdings unchanged."""
    rows = []
    for i, old, cash, new, remaining, fee in snapshots:
        end = min(len(prices) - 1, i + STEP)
        if not old or end <= i:
            continue
        window = prices.iloc[i : end + 1]

        def values(positions, balance):
            if not positions:
                return np.full(len(window), balance)
            return (
                window[list(positions)].to_numpy() @ np.array(list(positions.values()))
                + balance
            )

        before, after = values(old, cash), values(new, remaining)
        # A static basket cannot represent a share conversion within the window.
        converted = any(
            old_code in old or old_code in new
            for day, events in (swaps or {}).items()
            if window.index[0] < day <= window.index[-1]
            for old_code, _, _ in events
        )
        if converted or not np.isfinite(before).all() or not np.isfinite(after).all():
            rows.append(
                dict(
                    date=str(window.index[0].date()),
                    days=end - i,
                    fee=fee,
                    missing=True,
                    converted=converted,
                )
            )
            continue
        equity = before[0]

        def outcome(series):
            nav = np.r_[1.0, series / equity]
            return dict(
                total=float(nav[-1] - 1),
                drawdown=float((nav / np.maximum.accumulate(nav) - 1).min()),
            )

        rows.append(
            dict(
                date=str(window.index[0].date()),
                days=end - i,
                fee=fee,
                before=outcome(before),
                after=outcome(after),
                missing=False,
            )
        )
    return rows[::-1]
