"""Read-only V3 research. All signal functions use data available by the close of T."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import backtest
import backtest2
import factors
import evaluate
from risk_weights import capped_allocation

ROOT = Path(__file__).resolve().parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf8"))
V3 = yaml.safe_load((ROOT / "v3_config.yaml").read_text(encoding="utf8"))
STEP = CFG["backtest"]["rebalance_days"]
RISK = CFG["strategy"]
RF = V3["annual_rf"] / 252


def demo(days=541, count=80):
    rng = np.random.default_rng(33)
    dates = pd.bdate_range("2022-01-03", periods=days)
    market = rng.normal(0.00025, 0.011, days)
    sector = np.arange(count) % 10
    common = rng.normal(0, 0.006, (days, 10))[:, sector]
    ret = (
        market[:, None] * rng.uniform(0.5, 1.4, count)
        + common
        + rng.normal(0, 0.014, (days, count))
    )
    close = 15 * (1 + ret).cumprod(axis=0)
    op = close * rng.uniform(0.99, 1.01, close.shape)
    return pd.DataFrame(
        dict(
            date=dates.repeat(count),
            code=np.tile([f"DEMO{i:03}" for i in range(count)], days),
            industry=np.tile([f"行业{i+1}" for i in sector], days),
            benchmark=np.repeat(1000 * np.cumprod(1 + market), count),
            open=op.ravel(),
            close=close.ravel(),
            high=np.maximum(op, close).ravel() * 1.01,
            low=np.minimum(op, close).ravel() * 0.99,
            volume=rng.integers(8e6, 30e6, count * days),
            eligible=1,
            buyable=1,
            sellable=1,
        )
    )


def prepare(data, *, include_ranges=False):
    required = {
        "date",
        "code",
        "industry",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "benchmark",
        "eligible",
        "buyable",
        "sellable",
    }
    if "in_pool" in data:
        required.add("in_pool")
    if "settled" in data:
        required.add("settled")
    missing = required.difference(data.columns)
    if missing:
        raise ValueError("行情缺列 " + "、".join(sorted(missing)))
    d = data.copy()
    for col in ("code", "industry"):
        d[col] = d[col].astype("string").str.strip()
        if d[col].isna().any() or d[col].eq("").any():
            raise ValueError(f"{col} 不可为空")
        d[col] = d[col].astype(str)
    for col in required - {"code", "industry", "date"}:
        d[col] = pd.to_numeric(d[col], errors="raise")
    d["date"] = pd.to_datetime(d.date, errors="raise")
    if not d.date.eq(d.date.dt.normalize()).all():
        raise ValueError("date 必须为日线日期，不含盘中时间")
    if (d.high < d[["open", "close", "low"]].max(axis=1)).any() or (
        d.low > d[["open", "close"]].min(axis=1)
    ).any():
        raise ValueError("最高价或最低价与开收盘价冲突")
    d = d.sort_values(["date", "code"])
    numeric = ["open", "high", "low", "close", "volume", "benchmark"]
    flags = ["eligible", "buyable", "sellable"]
    if "in_pool" in d:
        if not d.in_pool.isin([0, 1]).all():
            raise ValueError("历史成分标志只能为 0 或 1")
        # A removed stock must remain priced and sellable, never newly bought.
        for key in ("eligible", "buyable"):
            d[key] = d[key].where(d.in_pool.eq(1), 0 if d[key].dtype != bool else False)
    settlements = {}
    if "settled" in d:
        events = d.loc[d.settled.eq(1)]
        terminal = d.groupby("code").settled.cummax().eq(1)
        if (
            not d.settled.isin([0, 1]).all()
            or events.code.duplicated().any()
            or d.loc[terminal, ["volume", *flags]].ne(0).any().any()
        ):
            raise ValueError("终止结算后不可继续交易或重复结算")
        settlements = events.groupby("date").code.agg(list).to_dict()
    if (
        d[["date", "code", "industry"]].isna().any().any()
        or d.duplicated(["date", "code"]).any()
        or not np.isfinite(d[numeric]).all().all()
        or (d[[k for k in numeric if k != "volume"]] <= 0).any().any()
        or (d.volume < 0).any()
        or ((d.volume == 0) & (d.buyable.eq(1) | d.sellable.eq(1))).any()
        or not d[flags].isin([0, 1]).all().all()
        or d.groupby("date").benchmark.nunique().max() != 1
    ):
        raise ValueError("行情、行业、交易标志或基准数据异常")

    def wide(key):
        return d.pivot(index="date", columns="code", values=key)

    close = wide("close")
    if len(close) < 322 or close.shape[1] < 30:
        raise ValueError("至少需要 322 个记录日、30 只股票")
    bench = d.groupby("date").benchmark.first()
    ret = close.pct_change(fill_method=None)
    # Leave one out: a stock cannot explain itself via the sector index.
    obs = d[["date", "code", "industry"]].copy()
    obs["r"] = ret.to_numpy()[
        close.index.get_indexer(d.date), close.columns.get_indexer(d.code)
    ]
    members = wide("in_pool").eq(1) if "in_pool" in d else None
    if members is not None:
        # Non-members may build their own trailing returns, never the peer index.
        obs.loc[d.in_pool.eq(0), "r"] = np.nan
    g = obs.groupby(["date", "industry"]).r
    if members is None:
        n = g.transform("count") - 1
        obs["peer"] = (g.transform("sum") - obs.r) / n.where(n >= 2)
    else:
        n = g.transform("count") - obs.r.notna().astype(int)
        obs["peer"] = (g.transform("sum") - obs.r.fillna(0)) / n.where(n >= 2)
    peer = obs.pivot(index="date", columns="code", values="peer")
    # No current share capital or current market-cap buckets applied to the past.
    del obs, g, n
    fac = factors.build(d, None, bench, members=members)
    if members is not None:
        fac = {key: value.where(members) for key, value in fac.items()}
    names = CFG["v1"]["factors_frozen"]

    # All 36 factors use the same forward return matrix. Rank it once.
    def ranks(values):
        if members is not None:
            # Average ties so adding an all-masked future symbol cannot reorder ties.
            return values.where(members).rank(axis=1).to_numpy()
        return evaluate.rank_rows(values.to_numpy())

    forward_rank = ranks(factors.forward_returns(close, [10])[10])
    ic = pd.DataFrame(
        {name: evaluate.rowcorr(ranks(fac[name]), forward_rank) for name in names},
        index=close.index,
    )
    del forward_rank
    _, timing = backtest2.market_state(close, CFG, members=members)
    return dict(
        close=close,
        market=bench.pct_change(fill_method=None),
        ret=ret,
        peer=peer,
        volume=wide("volume"),
        **({k: wide(k) for k in ("high", "low")} if include_ranges else {}),
        industry=wide("industry"),
        ic=ic,
        fac=fac,
        timing=timing,
        members=members,
        settlements=settlements,
        **{k: wide(k).eq(1) for k in flags},
    )


ALPHA_FEATURES = [
    "残差20",
    "残差60",
    "回归截距",
    "行业相对",
    "弱市表现",
    "正残差比例",
    "量价协同",
    "低残差波动",
]


def alpha_signals(p, t):
    """Fit excess returns on market and industry spread, with an intercept."""
    window = slice(t - 119, t + 1)
    m = p["market"].iloc[window].to_numpy()
    r = p["ret"].iloc[window]
    peers = p["peer"].iloc[window]
    vol = p["volume"].iloc[window]
    records = {}
    if p.get("members") is not None:
        r = r.loc[:, p["members"].iloc[t]]
    for code in r:
        y = r[code].to_numpy()
        sector = peers[code].to_numpy() - m
        if not np.isfinite(y + sector + m).all():
            continue
        x = np.column_stack([np.ones(len(m)), m - RF, sector])
        coef, _, rank, _ = np.linalg.lstsq(x, y - RF, rcond=None)
        if rank < 3:
            continue
        resid = y - RF - x @ coef
        v = vol[code].to_numpy()
        down = (y - m)[m < 0]
        records[code] = [
            resid[-20:].sum(),
            resid[-60:].sum(),
            coef[0] * 252,
            (y - m - sector)[-60:].sum(),
            down.mean() if len(down) else 0,
            (resid[-60:] > 0).mean(),
            np.mean(resid[-20:] * (v[-20:] / v.mean() - 1)),
            -resid.std(),
            coef[1],
            coef[2],
        ]
    if not records:
        raise ValueError(f"{r.index[-1]} 缺少足够的行业或基准数据，无法估计 Alpha")
    frame = pd.DataFrame.from_dict(
        records, orient="index", columns=ALPHA_FEATURES + ["beta", "sector"]
    )
    ranks = frame[ALPHA_FEATURES].rank(pct=True)
    frame["Alpha"] = ranks.mean(axis=1)
    # Preserve the exact pre-filter percentiles for diagnostics and adaptive scoring.
    frame[ranks.add_prefix("rank_").columns] = ranks.to_numpy()
    return frame


def beta_weights(p, t):
    opts = CFG["composite"]
    w = backtest.ic_weights(p["ic"], t, 250, opts["top_k_factors"], opts["max_weight"])
    if w is None:
        raise ValueError("有效 IC 因子不足，无法满足上限")
    return w


def scores(p, t, *, contributions=None, fixed_beta=None):
    frame = alpha_signals(p, t)
    w = beta_weights(p, t) if fixed_beta is None else fixed_beta
    parts = {
        k: factors.winsorize_zscore(p["fac"][k].iloc[[t]]).iloc[0] * v
        for k, v in w.items()
    }
    parts = pd.DataFrame(parts)
    if contributions is not None:
        contributions.update(parts.to_dict(orient="index"))
    frame["Beta"] = parts.sum(axis=1, min_count=3).rank(pct=True)
    frame["industry"] = p["industry"].iloc[t]
    amount = (p["volume"].iloc[t - 19 : t + 1] * p["close"].iloc[t - 19 : t + 1]).mean()
    ok = (
        p["eligible"].iloc[t]
        & (amount >= float(RISK["amt_floor"]))
        & (p["ret"].iloc[t] < 0.095)
    )
    eligible = frame.loc[frame.index.intersection(ok[ok].index)]
    if eligible.empty:
        raise ValueError("无可用候选股票，请核对金额单位与 eligible")
    return eligible


def portfolio(frame, name, votes, *, counts=None):
    if counts is None:
        counts = V3["portfolios"][name]
    elif (
        name == "G"
        or len(counts) != 2
        or sum(counts) != 20
        or any(type(n) is not int or n < 0 for n in counts)
    ):
        raise ValueError("双组合名额必须为合计 20 的两个非负整数，且不可覆盖 G")
    budgets = V3["dynamic"][int(votes)] if name == "G" else [n / 20 for n in counts]
    selected = {}
    for side, n, budget in zip(["Alpha", "Beta"], reversed(counts), reversed(budgets)):
        if not n or not budget:
            continue
        ranked = frame[side].drop(index=list(selected)).dropna().nlargest(n)
        for code in ranked.index:
            selected[code] = (side, budget / n)
    plan = frame.loc[list(selected)].copy()
    plan["side"] = [s for s, _ in selected.values()]
    raw = pd.Series({k: v for k, (_, v) in selected.items()}, dtype=float)
    plan["weight"] = (
        capped_allocation(
            raw,
            plan.industry,
            min(1.0, raw.sum()),
            RISK["max_pos_weight"],
            RISK["industry_cap"],
        )
        if selected
        else 0.0
    )
    # Never transfer an unfilled sleeve's budget to another sleeve.
    plan["weight"] = np.minimum(plan.weight, raw)
    return plan
