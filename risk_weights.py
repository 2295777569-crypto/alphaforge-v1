# -*- coding: utf-8 -*-
"""
Phase 6 / 阶段B —— 【组合层】行业与单票权重约束

与「因子层中性化」是两回事：
  - 因子层（factors.neutralize_by_industry）：削弱**因子值**的行业暴露。
  - 组合层（本模块）：限制**最终持仓权重**在各行业的占比。
两者必须分别施加、分别检验；不得因因子做过行业内 Z-score 就认定组合已行业中性。

核心算法：迭代式「封顶 -> 回补」
  1) 单票封顶    w_i = min(w_i, max_stock)
  2) 行业封顶    行业组和 > max_ind 时，组内按当前权重比例缩至 max_ind
  3) 计算缺口    deficit = 1 - sum(w)
  4) 回补        只分配给「未单票触顶 且 所属行业未触顶」的股票，按 base_w 比例
  5) 循环        直到收敛；若无可接收方 -> INFEASIBLE（**显式报告，绝不强行合规**）

为什么不能直接"截断了事"或"平均加回"：
  行业从 35% 截到 20% 后，若不做回补，组合总权重只有 85%（凭空持有 15% 现金）；
  若把 15% 平均加回，可能把其他行业顶穿 20% 或单票顶穿 5%。
  因此必须迭代回补，且回补对象必须排除已触顶者。

容差说明：
  max_stock / max_ind 是**正式约束**（默认 5% / 20%）。
  EPS_TOL 仅用于浮点比较（1e-9），**不是**可调配置，也不等于验收容差。
"""
import numpy as np
import pandas as pd

EPS_TOL = 1e-9          # 仅浮点比较用，非配置容差
NO_INDUSTRY = "未知"


def _as_series(x, index):
    s = pd.Series(x) if not isinstance(x, pd.Series) else x.copy()
    return s.reindex(index)


def feasibility_capacity(industry, max_stock=0.05, max_ind=0.20):
    """理论上可容纳的最大总权重 = Σ_行业 min(行业上限, 行业内股票数 × 单票上限)。

    该值 < 1 即结构性不可行：无论怎么分配都凑不满 100%。
    返回 (capacity, per_industry_cap_df)
    """
    ind = _as_series(industry, industry.index).fillna(NO_INDUSTRY).astype(str)
    ind = ind.replace({"": NO_INDUSTRY, "nan": NO_INDUSTRY})
    cnt = ind.value_counts()
    cap = np.minimum(max_ind, cnt * max_stock)
    return float(cap.sum()), cap


def constrained_weights(base_w, industry, max_stock=0.05, max_ind=0.20,
                        tol=EPS_TOL, max_iter=50, verbose=False):
    """在 base_w 基础上施加 单票 / 行业 权重上限，迭代回补至满仓。

    :param base_w:   Series，初始权重（如波动平价权重），index=股票代码
    :param industry: Series/dict，股票代码 -> 行业标签；缺失视为 "未知"（独立桶，同样受上限约束）
    :return: (w, status, info)
             status ∈ {"OK", "INFEASIBLE", "NOT_CONVERGED"}
             info   包含 iterations / cash_residual / reason / max_stock_w / max_industry_w
    """
    base_w = pd.Series(base_w, dtype=float)
    base_w = base_w.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0)
    idx = base_w.index
    ind = _as_series(industry, idx).fillna(NO_INDUSTRY).astype(str)
    ind = ind.replace({"": NO_INDUSTRY, "nan": NO_INDUSTRY})

    def _info(w, it, status, reason, cash=0.0):
        gs = w.groupby(ind).sum()
        return {
            "status": status,
            "iterations": it,
            "reason": reason,
            "cash_residual": float(max(cash, 0.0)),
            "max_stock_w": float(w.max()) if len(w) else np.nan,
            "max_industry_w": float(gs.max()) if len(gs) else np.nan,
            "max_industry_name": (gs.idxmax() if len(gs) else None),
            "n_industry": int(ind.nunique()),
        }

    total_base = base_w.sum()
    if len(idx) == 0 or total_base <= 0:
        return base_w, "INFEASIBLE", _info(base_w, 0, "INFEASIBLE", "初始权重为空或总和<=0")

    w = base_w / total_base

    # ---- 结构性可行性预检 ----
    capacity, _ = feasibility_capacity(ind, max_stock, max_ind)
    if capacity < 1.0 - tol:
        w = capped_allocation(base_w, ind, 1, max_stock, max_ind)
        return w, "INFEASIBLE", _info(
            w, 0, "INFEASIBLE",
            f"结构性不可行：可容纳最大总权重 {capacity:.4f} < 1.0"
            f"（行业数或每行业股票数不足，无法在约束下凑满 100%）",
            cash=1.0 - float(w.sum()))

    for it in range(1, max_iter + 1):
        # 1) 单票封顶
        w = w.clip(upper=max_stock)

        # 2) 行业封顶（组内按比例缩至 max_ind）
        gs = w.groupby(ind).transform("sum")
        over = gs > max_ind + tol
        if over.any():
            w = w.where(~over, w * (max_ind / gs))

        # 3) 缺口
        total = float(w.sum())
        deficit = 1.0 - total
        if abs(deficit) <= tol:
            return w, "OK", _info(w, it, "OK", "")
        if deficit < -tol:                       # 数值上超出，整体缩回
            w = w / total
            continue

        # 4) 回补：只给「未单票触顶 且 所属行业未触顶」者，按 base_w 比例
        gs = w.groupby(ind).transform("sum")
        free = (w < max_stock - tol) & (gs < max_ind - tol)
        pool_base = base_w[free]
        pb_sum = float(pool_base.sum())
        if (not free.any()) or pb_sum <= 0:
            return w, "INFEASIBLE", _info(
                w, it, "INFEASIBLE",
                "无可用回补对象：所有股票均已触顶（单票上限或所属行业上限）",
                cash=deficit)
        w = w.where(~free, w + deficit * (pool_base / pb_sum))
        if verbose:
            print(f"    iter {it}: deficit={deficit:.6f} free={int(free.sum())}")

    w = capped_allocation(base_w, ind, 1, max_stock, max_ind)
    return w, "NOT_CONVERGED", _info(
        w, max_iter, "NOT_CONVERGED",
        f"达到最大迭代次数 {max_iter} 仍未收敛", cash=1.0 - float(w.sum()))


def expand_candidates(picks, score, industry, max_ind=0.20, max_stock=0.05,
                      top_n=30):
    """二级补救（不可行时调用）：把「超配行业」中排名最末的票，
    换成「欠配行业」中排名最前、且尚未入选的票，为约束求解腾出空间。

    :param picks:    当前入选股票列表
    :param score:    Series，全部候选股票的得分（越大越优先）
    :param industry: Series/dict，股票 -> 行业
    :return: (new_picks, swapped)  swapped=False 表示无从调换
    """
    picks = list(picks)
    ind = _as_series(industry, score.index).fillna(NO_INDUSTRY).astype(str)
    ind = ind.replace({"": NO_INDUSTRY, "nan": NO_INDUSTRY})

    w_eq = pd.Series(1.0 / len(picks), index=pd.Index(picks)) if picks else pd.Series(dtype=float)
    if not len(w_eq):
        return picks, False
    gs = w_eq.groupby(ind.reindex(picks)).sum()
    over_inds = set(gs[gs > max_ind + EPS_TOL].index)

    cand_pool = score.drop(index=[c for c in picks if c in score.index], errors="ignore")
    cand_pool = cand_pool.dropna().sort_values(ascending=False)
    cand_ind = ind.reindex(cand_pool.index)

    new_picks = list(picks)
    swapped = False
    # 超配行业里排名最末的先被换出
    rank_in_pick = score.reindex(picks).sort_values(ascending=False)
    for out_c in reversed(list(rank_in_pick.index)):
        if ind.get(out_c) not in over_inds:
            continue
        for in_c in cand_pool.index:
            if cand_ind.get(in_c) in over_inds:
                continue        # 换进来的不能又是超配行业
            new_picks = [c for c in new_picks if c != out_c] + [in_c]
            swapped = True
            break
        if swapped:
            break
    return new_picks[:top_n], swapped


def capped_allocation(raw, groups, target, stock_cap, group_cap):
    """Allocate proportionally within absolute limits. Unallocatable cash stays idle."""
    raw = pd.Series(raw, dtype=float)
    if (not raw.index.is_unique or not np.isfinite(raw).all() or (raw < 0).any()
            or not 0 <= target <= 1 or not 0 < stock_cap <= 1 or not 0 < group_cap <= 1):
        raise ValueError("无效权重或上限")
    group = pd.Series(groups).reindex(raw.index).fillna(NO_INDUSTRY)
    w = raw * 0
    for _ in range(len(raw) + 1):
        remaining = target - w.sum()
        room = group_cap - w.groupby(group).transform("sum")
        active = raw.where((stock_cap - w > EPS_TOL) & (room > EPS_TOL), 0)
        if remaining <= EPS_TOL or active.sum() <= 0:
            break
        delta = active / active.sum() * remaining
        delta = delta.clip(upper=stock_cap - w)
        need = delta.groupby(group).transform("sum")
        w += delta * (room / need.replace(0, np.nan)).clip(0, 1).fillna(0)
    return w


def factor_weights(scores, cap):
    if len(scores) * cap < 1 - EPS_TOL:
        return None
    return capped_allocation(scores, dict.fromkeys(scores.index, "all"), 1, cap, 1)
