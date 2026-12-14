"""Local data bridge and fixed-period comparisons for V3 research."""

import numpy as np
import pandas as pd


def cache_history(folder, days=1061, as_of=None):
    """Use only explicitly requested, locally generated pickle files."""
    files = ["daily.pkl", "index.pkl", "stock_info.pkl"]
    missing = [name for name in files if not (folder / name).is_file()]
    if missing:
        raise ValueError(
            "缺少本地缓存 "
            + "、".join(missing)
            + "。请先运行 fetch.py 及 fetch_industry.py"
        )
    bench = pd.read_pickle(folder / "index.pkl").get("zz500")
    if not isinstance(bench, pd.Series) or not bench.index.is_unique:
        raise ValueError("index.pkl 缺少有效的 zz500 基准序列")
    bench.index = pd.to_datetime(bench.index)
    info = pd.read_pickle(folder / "stock_info.pkl")
    if not {"code", "industry", "limit_pct"}.issubset(info):
        raise ValueError("股票主表缺少代码、行业或涨跌幅限制，请更新行业缓存")
    info = info.set_index(info.code.astype(str).str[-6:].str.zfill(6))
    if not info.index.is_unique:
        raise ValueError("股票主表存在重复代码")
    d = pd.read_pickle(folder / "daily.pkl")
    d["date"] = pd.to_datetime(d.date)
    dates = pd.DatetimeIndex(d.date.unique()).sort_values()
    if as_of:
        dates = dates[dates <= pd.Timestamp(as_of)]
    dates = dates[-days:]
    if len(dates) < 322 or not dates.isin(bench.index).all():
        raise ValueError("至少需要 322 个行情日，且中证 500 基准必须完整覆盖")
    d = d.loc[
        d.date.isin(dates), ["date", "code", "open", "high", "low", "close", "volume"]
    ].copy()
    d.sort_values(["code", "date"], inplace=True, ignore_index=True)
    codes = d.code.astype(str).str[-6:].str.zfill(6)
    d["industry"] = codes.map(info.industry)
    limits = pd.to_numeric(codes.map(info.limit_pct), errors="coerce")
    valid = (
        d.industry.fillna("").str.strip().ne("")
        & d.industry.ne("未知")
        & limits.between(0.01, 0.50)
    )
    excluded = int(d.loc[~valid, "code"].nunique())
    d = d.loc[valid].copy()
    if d.code.nunique() < 30:
        raise ValueError("有效行业与涨跌幅信息覆盖不足 30 只股票")
    d["benchmark"] = d.date.map(bench)
    grouped = d.groupby("code")
    move = grouped.close.pct_change(fill_method=None)
    active = d.volume.gt(0)
    d["eligible"] = (active & (grouped.cumcount() >= 249)).astype(int)
    limit = limits.loc[valid] - 0.002
    d["buyable"] = (active & (move < limit)).astype(int)
    d["sellable"] = (active & (move > -limit)).astype(int)
    return d, excluded


def periods(paths, size=60):
    """Non-overlapping sets of returns; periods share only the boundary NAV."""
    dates = paths["E"].index
    rows = []
    for i in range(0, len(dates) - 1, size):
        j = min(i + size, len(dates) - 1)
        gains = {k: float(v.iloc[j] / v.iloc[i] - 1) for k, v in paths.items()}
        rows.append(
            dict(
                start=str(dates[i].date()),
                end=str(dates[j].date()),
                days=j - i,
                returns=gains,
                complete=j - i == size,
            )
        )
    return rows
