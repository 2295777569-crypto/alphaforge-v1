# -*- coding: utf-8 -*-
"""
AlphaForge | Layer 4b: 组合引擎 v2（相对 v1 的三处实质升级）
------------------------------------------------------------
v1 的问题：等权 + 永满仓 + 每期硬换仓
  → 换手白送手续费；风格切换时段（前半程）全程挨打无还手之力。

v2 三项改进，全部只用 T 日及之前的公开信息，无前视：
  1) 择时层：全市场等权指数的「趋势 + 斜率 + 波动状态」三条件投票，
     决定目标仓位 20%/40%/70%/100%。弱市自动降仓，不是靠运气躲过回撤。
  2) 加权层：波动率倒数加权（近似风险平价），单票上限封顶，避免高波动票
     吃掉全部风险预算。
  3) 换手层：排名缓冲带（原持仓仍在前 top_n×1.6 内就留着），把无谓换手
     砍掉一半以上；成本按 0.5×Σ|Δw| 精确计提双边费用。
另加：持仓期单票止损（击穿 -stop_loss 后退出该票，剩余时间转现金）。
"""
import numpy as np
import pandas as pd

import factors as FA
from evaluate import ic_series as _ic_series

EPS = 1e-12
PREHEAT = 300


def build_ic_matrix(F, fwd, names):
    return pd.DataFrame({n: _ic_series(F[n], fwd) for n in names})


# IC 矩阵每一行 j 的口径（见 build_ic_matrix / factors.forward_returns）：
#   ic_df[j] = corr( factor[j 截面], close[j + IC_FWD_PERIOD + 1] / close[j + 1] - 1 )
# 即第 j 行用到了 **j+1 .. j+IC_FWD_PERIOD+1** 共 IC_FWD_PERIOD+1 个收盘价。
# 决策日 t（收盘后）手里只有 close[0..t]，因此合法可用的最大行号 j_max 满足
#   j + IC_FWD_PERIOD + 1 <= t    =>   j <= t - IC_FWD_PERIOD - 1
# 右开切片写作 iloc[start : t_idx - IC_FWD_PERIOD]（最大行号 = t_idx-IC_FWD_PERIOD-1）。
IC_FWD_PERIOD = 10


def ic_weights(ic_df, t_idx, lookback=250, top_k=12, max_w=0.25, fwd_period=IC_FWD_PERIOD):
    """滚动 IC 均值权重。

    【P1 修复 · 2026-10-21 同步回主线】
      旧实现取 iloc[lo:t_idx]，最大行号 t_idx-1 用到 close[t_idx+fwd_period]，
      即决策日之后 10 个交易日的收盘价 —— 属于未来函数（线性臂前视）。
      P1 的 A/B 实验（audit/phase6_p1_ic）只在隔离副本 code_after 上修复，
      未同步回本文件，导致 quant_fixed 线性臂长期携带同一前视。
      新实现取 iloc[lo:t_idx-fwd_period]，最大可用行号 = t_idx-fwd_period-1，
      对应最晚收盘价 = close[t_idx]，正好是决策日当天（收盘后可得）。
    """
    end = t_idx - fwd_period          # 右开边界；t_idx < fwd_period 时为 <=0
    if end <= 0:
        return None
    lo = max(0, t_idx - lookback)
    if end - lo < 40:                # 样本不足（旧口径的 t_idx-lo<40 同步右移）
        return None
    m = ic_df.iloc[lo:end].mean()
    m = m[m > 0].dropna()
    if len(m) < 2:
        return None
    s = m.sort_values(ascending=False).head(top_k)
    w = s / s.sum()
    w = w.clip(upper=max_w)
    return w / w.sum()


def neutralized_block(F, names, size_df, vol_df, ncfg, sl):
    ns, nv = ncfg.get("by_size_bucket", 5), ncfg.get("by_vol_bucket", 5)
    return {n: FA.neutralize(F[n].iloc[sl], size_df.iloc[sl], vol_df.iloc[sl], ns, nv)
            for n in names}


def market_state(close, cfg):
    """全市场等权指数的状态投票 → 目标仓位序列（0~1）
    三票：① 站上 MA60 ② MA60 在 MA120 之上 ③ 20日波动未进历史高分位
    预热期（前 250 日）默认满仓，不给早期样本喂假信号。
    """
    tc = cfg.get("strategy", {}).get("timing", {})
    if not tc.get("enabled", True):
        return pd.Series(1.0, index=close.index), pd.DataFrame(index=close.index)

    ma_f, ma_s = tc.get("ma_fast", 60), tc.get("ma_slow", 120)
    pmap = tc.get("position_map", {0: 0.2, 1: 0.4, 2: 0.7, 3: 1.0})

    ew = (1 + close.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
    ma20 = ew.rolling(20).mean()
    v1 = (ew > ew.rolling(ma_f).mean())
    v2 = (ew.rolling(ma_f).mean() > ew.rolling(ma_s).mean())
    vol = ew.pct_change().rolling(20).std() * np.sqrt(252)
    thr = vol.rolling(250, min_periods=120).quantile(tc.get("vol_pct", 0.85))
    v3 = (vol <= thr)

    votes = v1.astype(int) + v2.astype(int) + v3.astype(int)
    pos = votes.map({int(k): float(v) for k, v in pmap.items()}).astype(float)
    pos = pos.where(pos.notna(), 1.0)
    # 预热段 → 满仓
    pos.iloc[:tc.get("warmup", 260)] = 1.0
    ma_s_val = ew.rolling(ma_s).mean()
    diag = pd.DataFrame({"ew": ew.round(4), "ma_f": ew.rolling(ma_f).mean().round(4),
                         "ma_s": ma_s_val.round(4),
                         "votes": votes, "pos": pos.round(2),
                         "v_ma": v1, "v_slope": v2, "v_vol": v3,
                         "vol": (vol * 100).round(1), "vol_thr": (thr * 100).round(1)})
    return pos, diag


def vol_parity_weights(picks, vol_row, max_pos_w=0.08):
    """波动率倒数加权 + 单票上限"""
    v = vol_row.reindex(picks).astype(float)
    if v.isna().all() or (v <= 0).all():
        w = pd.Series(1.0 / len(picks), index=picks)
        return w
    v = v.fillna(v.median()).clip(lower=v.quantile(0.05))
    raw = 1.0 / v
    raw = raw.clip(upper=raw.median() * 3.0)   # 挡住极端低波票
    w = raw / raw.sum()
    # 单票封顶后按比例回补，迭代两次足够收敛
    for _ in range(3):
        over = w > max_pos_w
        if not over.any():
            break
        w[over] = max_pos_w
        rest = ~over
        w[rest] = w[rest] / w[rest].sum() * (1 - w[over].sum())
    return w / w.sum()


def run(F, close, ret, cfg, names=None, verbose=True, amount=None, score_df=None,
        blend_df=None, blend_w=0.5):
    bcfg, ccfg, ncfg = cfg["backtest"], cfg["composite"], cfg.get("neutralize", {})
    scfg = cfg.get("strategy", {})
    names = names or [k for k in F if FA.PIT_SAFE[k]]
    names = [n for n in names if n in F and FA.PIT_SAFE[n]]

    size_df = F.get("size") if F.get("size") is not None else close * np.nan
    vol_df = F.get("vol_20") if F.get("vol_20") is not None else close * np.nan
    dates = close.index
    step, cost, top_n = bcfg["rebalance_days"], bcfg["cost_bps"] / 1e4, bcfg["top_n"]
    buffer_k = scfg.get("buffer_k", 1.6)
    stop = scfg.get("stop_loss", 0.0)          # 0 = 关闭
    max_pos_w = scfg.get("max_pos_weight", 0.08)
    weighting = scfg.get("weighting", "vol_parity")   # equal | vol_parity
    amt_floor = scfg.get("amt_floor", 5e7)

    if len(dates) <= PREHEAT + step + 5:
        raise RuntimeError(f"样本不足：{len(dates)}")

    if verbose:
        print("      v2: 预计算 IC 序列 ...", flush=True)
    fwd10 = FA.forward_returns(close, [10])[10]
    ic_df = build_ic_matrix(F, fwd10, names)
    if verbose:
        print("      v2: 批量中性化 ...", flush=True)
    sl = slice(PREHEAT, None)
    Z = neutralized_block(F, names, size_df, vol_df, ncfg, sl)

    pos_series, state_diag = market_state(close, cfg)
    vol_raw = F.get("vol_20")

    nav, trades = [], []
    nav_val, prev_w = 1.0, {}
    reb_pts = list(range(PREHEAT, len(dates) - 2, step))
    n_ok, n_switch, stop_hits = 0, 0, 0

    for t in reb_pts:
        w = ic_weights(ic_df, t, 250, ccfg["top_k_factors"], ccfg["max_weight"])
        if w is None:
            continue
        w = {k: v for k, v in w.items() if k in Z}
        if len(w) < 2:
            continue
        if score_df is not None:
            # 外部打分（ML 模型）：直接取该日截面，跳过 IC 加权合成
            if dates[t] not in score_df.index:
                continue
            score = score_df.loc[dates[t]].dropna()
        else:
            i = t - PREHEAT
            parts = [Z[n].iloc[i] * wt for n, wt in w.items()]
            score = pd.concat(parts, axis=1).sum(axis=1, min_count=max(2, len(parts) // 2)).dropna()
        if len(score) < top_n * 2:
            continue

        if blend_df is not None and dates[t] in blend_df.index:
            # 与另一套打分按截面秩等权融合：两个弱相关预测器互补，降低单一风格依赖
            b = blend_df.loc[dates[t]].dropna()
            common = score.index.intersection(b.index)
            if len(common) < top_n * 2:
                continue
            score = ((1 - blend_w) * score.reindex(common).rank(pct=True) +
                     blend_w * b.reindex(common).rank(pct=True))

        day_ret = (close.iloc[t] / close.iloc[t - 1] - 1)
        score = score[score.index.isin(day_ret[day_ret < 0.095].index)]
        if amount is not None:
            liq = amount.iloc[max(0, t - 19):t + 1].mean()
            score = score[score.index.isin(liq[liq >= amt_floor].index)]
        if len(score) < top_n:
            continue

        # ---- 换手缓冲：原持仓排名仍在前 top_n×k 内则保留 ----
        rank = score.rank(ascending=False)
        keep = [c for c in prev_w if rank.get(c, 1e9) <= top_n * buffer_k]
        keep = sorted(keep, key=lambda c: rank[c])[:top_n]
        cand = [c for c in score.nlargest(top_n).index if c not in keep]
        picks = keep + cand[: top_n - len(keep)]
        if len(picks) < top_n:
            continue

        # ---- 加权 ----
        if weighting == "vol_parity" and vol_raw is not None:
            base_w = vol_parity_weights(picks, vol_raw.iloc[t], max_pos_w)
        else:
            base_w = pd.Series(1.0 / len(picks), index=picks)

        # ---- 择时：仓位 ----
        pos = float(pos_series.iloc[t])
        tgt_w = (base_w * pos).to_dict()

        union = set(tgt_w) | set(prev_w)
        turnover = 0.5 * sum(abs(tgt_w.get(c, 0) - prev_w.get(c, 0)) for c in union)
        fee = turnover * 2 * cost
        if turnover > 0.02:
            n_switch += 1

        # ---- 逐日推进（含持仓期止损）----
        # 【F1 · 2026-10-21】执行口径对齐标签：T 日信号 → T+1 收盘建仓，
        # 持仓收益从 d=t+2 起算（ret[d]=close[d]/close[d-1]-1）。
        # 标签是 close[T+1+period]/close[T+1]-1，旧代码 entry=close[t] 且
        # range(t+1,…) 把信号日当天收益计入持仓，与标签口径不符 → 偏乐观。
        entry = close.iloc[t + 1][picks].astype(float)
        alive = {c: True for c in picks}
        seg_end = min(t + 2 + step, len(dates))
        for d in range(t + 2, seg_end):
            r = ret.iloc[d][picks].fillna(0.0)
            wd = {c: tgt_w.get(c, 0.0) for c in picks if alive[c]}
            if not wd:
                port_r = 0.0
            else:
                port_r = float(sum(wd[c] * r[c] for c in wd))
            if d == t + 2:
                port_r -= fee
            nav_val *= (1 + port_r)
            nav.append((dates[d], nav_val))
            if stop > 0:
                px = close.iloc[d][picks].astype(float)
                for c in picks:
                    if alive[c] and px[c] / entry[c] - 1 < -stop:
                        alive[c] = False
                        stop_hits += 1
        prev_w = tgt_w
        n_ok += 1
        trades.append({"date": str(dates[t].date()), "pos": round(pos, 2),
                       "n_hold": len(picks), "turnover": round(turnover, 3),
                       "fee_bps": round(fee * 1e4, 1),
                       "weights": "; ".join(f"{k}:{v:.3f}" for k, v in sorted(w.items(), key=lambda x: -x[1])),
                       "picks": ",".join(picks)})

    if not nav:
        raise RuntimeError("v2 回测无有效区间")
    curve = pd.Series(dict(nav)).sort_index()
    curve = curve[~curve.index.duplicated(keep="last")]

    eq_all = (1 + ret.mean(axis=1).fillna(0)).cumprod()
    eq_all = eq_all.reindex(curve.index).ffill()
    eq_all = eq_all / eq_all.iloc[0]

    perf = _perf(curve, eq_all, n_ok)
    perf["avg_position"] = round(float(pos_series.reindex(curve.index).mean()) * 100, 1)
    perf["avg_turnover"] = round(float(pd.DataFrame(trades)["turnover"].mean()) * 100, 1)
    perf["stop_hits"] = stop_hits
    h = len(curve) // 2
    if h > 40:
        perf["h1"] = _perf(curve.iloc[:h], eq_all.iloc[:h])
        perf["h2"] = _perf(curve.iloc[h:], eq_all.iloc[h:])
        perf["h1_range"] = f"{curve.index[0].date()}~{curve.index[h].date()}"
        perf["h2_range"] = f"{curve.index[h].date()}~{curve.index[-1].date()}"
    return curve, eq_all, perf, pd.DataFrame(trades), ic_df, state_diag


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
    ex = r - br
    ir = ex.mean() * 252 / (ex.std() * np.sqrt(252) + EPS)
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
