# -*- coding: utf-8 -*-
"""
AlphaForge | Layer 3: 因子检验层（numpy 向量化实现）
------------------------------------------------------------
对每个因子做业界标准检验：
  1. 横截面 Spearman Rank IC 序列 → IC均值 / IC_IR / 胜率 / t值
  2. 五分层收益 → 单调性 / Q5-Q1 多空价差
有效性门槛（config.evaluate）：IC>0.02 且 IR>0.30 且胜率>52%

性能说明：pandas 的 rank(axis=1) 是逐行 Python 循环，5000 列 × 800 行要十几秒；
这里改成 numpy argsort 向量化，同样规模 <0.3s。
"""
import numpy as np
import pandas as pd
from scipy import stats

import factors as FA

EPS = 1e-12


def rank_rows(a):
    """按行做秩变换（NaN 保持 NaN）。秩的平移不改变相关系数，故不必精确到 1..n。"""
    nan_mask = ~np.isfinite(a)
    a2 = np.where(nan_mask, np.inf, a)
    order = a2.argsort(axis=1)
    ranks = np.empty(order.shape, dtype=np.float32)
    ar = np.arange(a.shape[1], dtype=np.float32)
    ranks[np.arange(a.shape[0])[:, None], order] = ar
    ranks[nan_mask] = np.nan
    return ranks


def rowcorr(A, B, min_n=30):
    """两矩阵逐行 Pearson（已 rank 化即等价 Spearman），NaN 感知"""
    m = np.isfinite(A) & np.isfinite(B)
    n = m.sum(axis=1)
    A2 = np.where(m, A, 0.0)
    B2 = np.where(m, B, 0.0)
    mA = A2.sum(axis=1) / np.maximum(n, 1)
    mB = B2.sum(axis=1) / np.maximum(n, 1)
    A2 = np.where(m, A2 - mA[:, None], 0.0)
    B2 = np.where(m, B2 - mB[:, None], 0.0)
    num = (A2 * B2).sum(axis=1)
    den = np.sqrt((A2 * A2).sum(axis=1) * (B2 * B2).sum(axis=1))
    r = num / np.maximum(den, 1e-12)
    return np.where((n >= min_n) & (den > 0), r, np.nan)


class Matrix:
    """把 DataFrame 缓存的 numpy 视图，避免重复 .values 转换"""
    __slots__ = ("df", "v")

    def __init__(self, df):
        self.df = df
        self.v = np.asarray(df.values, dtype=np.float32)


def ic_series(fac, fwd, min_n=30):
    a = fac.values if hasattr(fac, "values") else fac
    b = fwd.values if hasattr(fwd, "values") else fwd
    r = rowcorr(rank_rows(a), rank_rows(b), min_n)
    idx = fac.index if hasattr(fac, "index") else pd.RangeIndex(len(r))
    return pd.Series(r, index=idx)


def quantile_returns(fac, fwd, q=5, min_n=30):
    """按因子值分 q 组，返回各组平均前向收益"""
    fa = np.asarray(fac.values, dtype=np.float32)
    fb = np.asarray(fwd.values, dtype=np.float32)
    rk = rank_rows(fa)
    n = np.isfinite(rk).sum(axis=1, keepdims=True)
    pct = rk / np.maximum(n, 1)
    bucket = np.ceil(pct * q)
    bucket = np.clip(bucket, 1, q)
    cols = {}
    for g in range(1, q + 1):
        sel = (bucket == g) & np.isfinite(fb)
        with np.errstate(invalid="ignore"):
            s = np.where(sel, fb, np.nan)
            cnt = np.isfinite(s).sum(axis=1)
            m = np.nanmean(np.where(cnt[:, None] > 0, s, np.nan), axis=1)
        cols[g] = np.where(n[:, 0] >= min_n, m, np.nan)
    out = pd.DataFrame(cols, index=fac.index)
    mono = np.nan
    try:
        prof = out.mean(axis=0).values
        if np.isfinite(prof).sum() >= 3:
            mono = stats.spearmanr(np.arange(1, q + 1), prof).statistic
    except Exception:
        pass
    return out, mono


def evaluate_all(F, close, cfg):
    ecfg = cfg["evaluate"]
    periods = ecfg["forward_periods"]
    q = ecfg["quantiles"]
    fwd = FA.forward_returns(close, periods)
    fwd_v = {n: np.asarray(fwd[n].values, dtype=np.float32) for n in periods}

    rows, curves = [], {}
    for name, fac in F.items():
        fv = np.asarray(fac.values, dtype=np.float32)
        fr = rank_rows(fv)
        rec = {"factor": name, "cn": FA.FACTOR_META[name][2],
               "group": FA.FACTOR_META[name][3], "pit_safe": FA.PIT_SAFE[name]}
        for n in periods:
            ic = rowcorr(fr, rank_rows(fwd_v[n]))
            ic = ic[np.isfinite(ic)]
            if len(ic) < 30:
                rec.update({f"ic_{n}": np.nan, f"ir_{n}": np.nan,
                            f"win_{n}": np.nan, f"t_{n}": np.nan})
                continue
            m, s = float(ic.mean()), float(ic.std())
            rec[f"ic_{n}"] = round(m, 4)
            rec[f"ir_{n}"] = round(m / (s + EPS), 3)
            rec[f"win_{n}"] = round(float((ic > 0).mean() * 100), 1)
            rec[f"t_{n}"] = round(m / (s + EPS) * np.sqrt(len(ic)), 2)
            rec[f"n_ic_{n}"] = int(len(ic))
        mid = periods[len(periods) // 2]
        qret, mono = quantile_returns(fac, fwd[mid], q)
        rec["mono"] = round(float(mono), 2) if np.isfinite(mono) else np.nan
        rec["q5_q1"] = round(float(qret[q].mean() - qret[1].mean()) * 100, 2)
        curves[name] = qret
        rows.append(rec)

    res = pd.DataFrame(rows)
    mid = periods[len(periods) // 2]
    ic_c, ir_c = ecfg["min_ic"], ecfg["min_ir"]
    res["grade"] = np.where(
        (res[f"ic_{mid}"] >= ic_c) & (res[f"ir_{mid}"] >= ir_c) & (res[f"win_{mid}"] >= 52), "A-可用",
        np.where((res[f"ic_{mid}"] >= ic_c * 0.5) & (res[f"ir_{mid}"] >= ir_c * 0.6), "B-观察", "C-无效"))
    res = res.sort_values(f"ic_{mid}", ascending=False).reset_index(drop=True)
    return res, curves, fwd
