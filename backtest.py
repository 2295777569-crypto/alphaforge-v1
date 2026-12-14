# -*- coding: utf-8 -*-
"""
AlphaForge | Layer 4: 组合与回测层
------------------------------------------------------------
核心：walk-forward IC 加权合成 + 定期调仓回测（含交易成本）

防止"回测很美实盘很惨"的三道保险：
  1. 权重只能用 t 时点之前的 IC（滚动 250 日），不看未来
  2. 只用 PIT_SAFE 因子（PE/PB 这类当前截面值不许进回测）
  3. 建仓前剔除 T 日已涨停标的（涨跌停买不进是真实约束）
"""
import numpy as np
import pandas as pd

import factors as FA
from risk_weights import factor_weights, capped_allocation
from evaluate import ic_series as _ic_series

EPS = 1e-12
PREHEAT = 300          # 预热交易日：因子满窗 + IC 有历史可学
amt_floor = 5e7        # 20日日均成交额下限（5000万），让回测贴近可执行


def build_ic_matrix(F, fwd, names):
    """一次性预计算每个因子的日度 IC 序列（第 t 行只用 T 日截面 + T+1..T+11 收益）"""
    return pd.DataFrame({n: _ic_series(F[n], fwd) for n in names})


# IC 矩阵每一行 j 的口径（见 build_ic_matrix / factors.forward_returns）：
#   ic_df[j] = corr( factor[j 截面], close[j + IC_FWD_PERIOD + 1] / close[j + 1] - 1 )
# 第 j 行用到 close[j+1 .. j+IC_FWD_PERIOD+1]。决策日 t 收盘后只有 close[0..t]，
# 合法最大行号 j <= t - IC_FWD_PERIOD - 1，右开切片 iloc[start : t_idx - IC_FWD_PERIOD]。
IC_FWD_PERIOD = 10


def ic_weights(ic_df, t_idx, lookback=250, top_k=12, max_w=0.25, fwd_period=IC_FWD_PERIOD):
    """滚动 IC 均值权重。

    【P1 修复 · 2026-10-21】旧实现 iloc[lo:t_idx] 最大行号 t_idx-1 用到
    close[t_idx+fwd_period]（决策日之后 10 个交易日收盘价）—— 未来函数。
    新实现右开边界 t_idx-fwd_period，最大行号 t_idx-fwd_period-1，
    最晚收盘价 = close[t_idx]，即决策日当天（收盘后可得）。
    """
    end = t_idx - fwd_period
    if end <= 0:
        return None
    lo = max(0, t_idx - lookback)
    if end - lo < 40:
        return None
    m = ic_df.iloc[lo:end].mean()
    m = m[m > 0].dropna()
    if len(m) < 2:
        return None
    s = m.sort_values(ascending=False).head(top_k)
    return factor_weights(s, max_w)


def neutralized_block(F, names, size_df, vol_df, ncfg, sl):
    """对回测窗口内的因子批量中性化，返回 {name: z_df}"""
    ns = ncfg.get("by_size_bucket", 5)
    nv = ncfg.get("by_vol_bucket", 5)
    out = {}
    for n in names:
        out[n] = FA.neutralize(F[n].iloc[sl], size_df.iloc[sl], vol_df.iloc[sl], ns, nv)
    return out


def score_at(Z, w, i):
    parts = [Z[n].iloc[i] * wt for n, wt in w.items() if n in Z]
    if not parts:
        return pd.Series(dtype="float64")
    return pd.concat(parts, axis=1).sum(axis=1, min_count=max(2, len(parts) // 2))


def run(F, close, ret, cfg, names=None, verbose=True, amount=None):
    bcfg, ccfg, ncfg = cfg["backtest"], cfg["composite"], cfg.get("neutralize", {})
    names = names or [k for k in F if FA.PIT_SAFE[k]]
    names = [n for n in names if n in F and FA.PIT_SAFE[n]]

    size_df = F.get("size") if F.get("size") is not None else close * np.nan
    vol_df = F.get("vol_20") if F.get("vol_20") is not None else close * np.nan

    dates = close.index
    step, cost, top_n = bcfg["rebalance_days"], bcfg["cost_bps"] / 1e4, bcfg["top_n"]
    if len(dates) <= PREHEAT + step + 5:
        raise RuntimeError(f"样本不足：{len(dates)} 交易日 < {PREHEAT+step+5}")

    if verbose:
        print(f"      预计算 {len(names)} 个因子的 IC 序列 ...", flush=True)
    fwd10 = FA.forward_returns(close, [10])[10]
    ic_df = build_ic_matrix(F, fwd10, names)

    if verbose:
        print("      批量中性化 ...", flush=True)
    sl = slice(PREHEAT, None)
    Z = neutralized_block(F, names, size_df, vol_df, ncfg, sl)

    nav, trades = [], []
    nav_val, prev_set = 1.0, set()
    reb_pts = list(range(PREHEAT, len(dates) - 2, step))
    n_ok = 0
    for t in reb_pts:
        w = ic_weights(ic_df, t, 250, ccfg["top_k_factors"], ccfg["max_weight"])
        if w is None:
            continue
        w = {k: v for k, v in w.items() if k in Z}
        if len(w) < 2:
            continue
        i = t - PREHEAT
        score = score_at(Z, w, i).dropna()
        if len(score) < top_n * 2:
            continue

        # 可交易性约束（全部用 T 日及之前信息）：涨停买不进 + 成交额过低交易冲击过大
        day_ret = (close.iloc[t] / close.iloc[t - 1] - 1)
        ok = day_ret[day_ret < 0.095]
        score = score[score.index.isin(ok.index)]
        if amount is not None:
            liq = amount.iloc[max(0, t - 19):t + 1].mean()
            score = score[score.index.isin(liq[liq >= amt_floor].index)]
        if len(score) < top_n:
            continue
        if len(score) < top_n:
            continue

        picks = list(score.nlargest(top_n).index)
        new_set = set(picks)
        turn = len(new_set - prev_set) / max(len(new_set), 1)
        fee = turn * 2 * cost
        prev_set = new_set

        # 【F1 · 2026-10-21】执行口径对齐标签：T 日信号 → T+1 收盘建仓，
        # 持仓收益从 d=t+2 起算（与 factors.forward_returns 的
        # close[T+1+period]/close[T+1]-1 口径一致）。旧代码 t+1 把信号日
        # 当天收益计入持仓 → 偏乐观（不可实现）。
        seg = ret.iloc[t + 2: min(t + 2 + step, len(dates))][picks].fillna(0.0)
        if seg.empty:
            continue
        port_r = seg.mean(axis=1).copy()
        port_r.iloc[0] -= fee
        for d, r in port_r.items():
            nav_val *= (1 + r)
            nav.append((d, nav_val))
        n_ok += 1
        trades.append({"date": str(dates[t].date()), "n_hold": len(picks),
                       "turnover": round(turn, 3), "fee_bps": round(fee * 1e4, 1),
                       "weights": "; ".join(f"{k}:{v:.3f}" for k, v in w.items()),
                       "picks": ",".join(picks)})

    if not nav:
        raise RuntimeError("回测无有效区间")
    curve = pd.Series(dict(nav)).sort_index()
    curve = curve[~curve.index.duplicated(keep="last")]

    eq_all = (1 + ret.mean(axis=1).fillna(0)).cumprod()
    eq_all = eq_all.reindex(curve.index).ffill()
    eq_all = eq_all / eq_all.iloc[0]

    perf = _perf(curve, eq_all, n_ok)
    h = len(curve) // 2
    if h > 40:
        perf["h1"] = _perf(curve.iloc[:h], eq_all.iloc[:h])
        perf["h2"] = _perf(curve.iloc[h:], eq_all.iloc[h:])
        perf["h1_range"] = f"{curve.index[0].date()}~{curve.index[h].date()}"
        perf["h2_range"] = f"{curve.index[h].date()}~{curve.index[-1].date()}"
    return curve, eq_all, perf, pd.DataFrame(trades), ic_df


def _perf(curve, bench, n_reb=None):
    n = len(curve)
    if n < 5:
        return {}
    r = curve.pct_change().dropna()
    ann = (curve.iloc[-1] / curve.iloc[0]) ** (252 / n) - 1
    vol = r.std() * np.sqrt(252)
    sharpe = (r.mean() * 252 - 0.02) / (vol + EPS)
    dd = (curve / curve.cummax() - 1).min()
    bn = (bench.iloc[-1] / bench.iloc[0]) ** (252 / n) - 1
    br = bench.pct_change().reindex(r.index).fillna(0)
    excess = r - br
    ir = excess.mean() * 252 / (excess.std() * np.sqrt(252) + EPS)
    return {
        "days": n, "rebalances": int(n_reb or 0),
        "start": str(curve.index[0].date()), "end": str(curve.index[-1].date()),
        "total_ret": round(float(curve.iloc[-1] - 1) * 100, 2),
        "annual_ret": round(float(ann) * 100, 2),
        "annual_vol": round(float(vol) * 100, 2),
        "sharpe": round(float(sharpe), 2),
        "max_dd": round(float(dd) * 100, 2),
        "calmar": round(float(ann / abs(dd + EPS)), 2),
        "win_rate_daily": round(float((r > 0).mean()) * 100, 1),
        "bench_annual": round(float(bn) * 100, 2),
        "bench_max_dd": round(float((bench / bench.cummax() - 1).min()) * 100, 2),
        "excess_annual": round(float(ann - bn) * 100, 2),
        "info_ratio": round(float(ir), 2),
    }
