# -*- coding: utf-8 -*-
"""
AlphaForge | Layer 5: 编排 + 今日选股
------------------------------------------------------------
python run_all.py            全流程：检验 → 回测 → 今日选股
产物 output/
  factor_eval.csv     因子有效性总表（IC/IR/胜率/分层单调性/评级）
  ic_decay.csv        不同前向周期的 IC 衰减
  quantile_*.csv      各因子五分层收益曲线
  factor_corr.csv     因子相关性矩阵（冗余诊断）
  nav.csv             组合净值 vs 全市场等权
  trades.csv          每期调仓明细（含当期因子权重）
  picks.csv           今日 Top N 选股清单
  summary.json        HTML 报告的数据源
"""
import os, json, argparse, time
import numpy as np
import pandas as pd
import yaml

import factors as FA
import evaluate as EV
import backtest as BT

BASE = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = os.path.join(BASE, "data"), os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)


def load_cfg():
    return yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))


def code6(sym):
    return sym[2:] if len(sym) > 6 else sym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-backtest", action="store_true")
    ap.add_argument("--engine", default=None, choices=["linear"],
                    help="V1.0 冻结版只支持 linear（ml/blend 已移除）")
    a = ap.parse_args()
    cfg = load_cfg()
    t0 = time.time()

    print("[1/5] 载入数据 ...", flush=True)
    daily = pd.read_pickle(os.path.join(DATA, "daily.pkl"))
    uni = pd.read_pickle(os.path.join(DATA, "universe.pkl"))
    idxd = pd.read_pickle(os.path.join(DATA, "index.pkl"))
    meta = json.load(open(os.path.join(DATA, "meta.json"), encoding="utf-8"))

    bench = idxd.get("zz500")

    # 流动性过滤：基于全量数据的近20日日均成交额（必须在筛选前算）
    amt_full = daily.pivot(index="date", columns="code", values="amount").astype("float32").sort_index()
    liq = amt_full.tail(20).mean()
    keep = liq[liq > cfg["data"]["min_amount_20d"] * 1e4].index
    print(f"      流动性过滤后 {len(keep)} 只")

    # 【F13 数据对齐修复】close/ret/amt 必须与因子矩阵 F 使用同一份 keep 筛选后的 daily。
    # 原实现用全量 daily 造 close（8585 交易日）却用 keep 子集造 F（仅 3413 交易日，
    # 因流动性好的票数据覆盖年数较短），导致 evaluate/backtest 因子与收益矩阵行数对不上崩溃。
    # 该 bug 在 quant/ 原版同结构存在，只是此前从未端到端跑过。修复后维度一致（均为 3413）。
    dd = daily[daily["code"].isin(keep)]
    close = dd.pivot(index="date", columns="code", values="close").astype("float32").sort_index()
    ret = close.pct_change(fill_method=None).clip(-0.21, 0.21)
    amt = dd.pivot(index="date", columns="code", values="amount").astype("float32").sort_index()
    print(f"      {close.shape[1]} 只 × {close.shape[0]} 交易日 "
          f"({close.index[0].date()} ~ {close.index[-1].date()})")

    uni = uni[uni["symbol"].isin(keep)]

    print("[2/5] 计算因子 ...", flush=True)
    F = FA.build(dd, uni, bench)
    print(f"      {len(F)} 个因子")

    print("[3/5] 因子有效性检验 ...", flush=True)
    res, curves, fwd = EV.evaluate_all(F, close, cfg)
    res.to_csv(os.path.join(OUT, "factor_eval.csv"), index=False, encoding="utf-8-sig")
    print(res[["factor", "cn", "group", "ic_20", "ir_20", "win_20", "mono", "q5_q1", "grade"]]
          .head(12).to_string(index=False))

    # IC 衰减
    decay = res[["factor", "cn"]].copy()
    for n in cfg["evaluate"]["forward_periods"]:
        decay[f"ic_{n}d"] = res[f"ic_{n}"]
    decay.to_csv(os.path.join(OUT, "ic_decay.csv"), index=False, encoding="utf-8-sig")

    # 分层曲线（挑 6 个 A 级）
    a_list = res[res["grade"] == "A-可用"]["factor"].tolist()
    pick_q = a_list[:6] if a_list else res["factor"].head(6).tolist()
    for f in pick_q:
        if f in curves:
            curves[f].to_csv(os.path.join(OUT, f"quantile_{f}.csv"), encoding="utf-8-sig")

    # 因子相关（z 分后最后一日截面，看冗余）
    last_i = -1
    zs = {}
    for f in [k for k in F if FA.PIT_SAFE[k]]:
        z = FA.winsorize_zscore(F[f].iloc[[last_i]])
        zs[f] = z.iloc[0]
    corr = pd.DataFrame(zs).corr()
    corr.to_csv(os.path.join(OUT, "factor_corr.csv"), encoding="utf-8-sig")

    # ---------------- 回测 ----------------
    # 【F7a · V1.0 冻结】因子清单以 config.factors_frozen 为准（冻结不漂移）；
    # 未配置时回退到当日分级结果。分级仍计算并落盘 factor_eval.csv 供对照，
    # 但**不参与选股**——防止"数据一更新，因子集悄悄变了"。
    perf = {}
    frozen = cfg.get("factors_frozen") or []
    graded = [f for f in res["factor"]
              if res.loc[res.factor == f, "grade"].iloc[0] in ("A-可用", "B-观察")]
    if frozen:
        missing = [f for f in frozen if f not in set(res["factor"])]
        if missing:
            raise SystemExit(f"[F7a] 冻结因子不在因子库: {missing}（拒绝降级运行）")
        use = [f for f in frozen if f in set(graded)]
        print(f"      [F7a] 冻结清单 {len(frozen)} 个，其中当日仍达 A/B 级 {len(use)} 个"
              f"（分级仅供参考，不参与选股）", flush=True)
    else:
        use = graded
    if not a.skip_backtest and len(use) >= 3:
        print(f"[4/5] 回测（{len(use)} 个候选因子）...", flush=True)
        curve, eq_all, perf, trades, ic_df = BT.run(F, close, ret, cfg, names=use, amount=amt[keep])
        nav = pd.DataFrame({"strategy": curve, "universe_ew": eq_all}).dropna()
        nav.to_csv(os.path.join(OUT, "nav.csv"), encoding="utf-8-sig")
        trades.to_csv(os.path.join(OUT, "trades.csv"), index=False, encoding="utf-8-sig")
        if bench is not None:
            b = bench.reindex(curve.index).ffill()
            perf["zz500_ret_in_window"] = round(float(b.iloc[-1] / b.iloc[0] - 1) * 100, 2)
        print("      " + json.dumps(perf, ensure_ascii=False))
    else:
        print("[4/5] 跳过回测")
        ic_df = None

    # ---------------- 今日选股 ----------------
    print("[5/5] 今日选股 ...", flush=True)
    # 【F7a】选股因子 = 冻结清单 ∩ PIT_SAFE（财务等无 vintage 因子永远排除）
    names = [f for f in (frozen if frozen else res["factor"]) if FA.PIT_SAFE.get(f)]
    if ic_df is None:
        ic_df = BT.build_ic_matrix(F, fwd[10], [f for f in F if FA.PIT_SAFE[f]])
    w = BT.ic_weights(ic_df, len(close) - 1, 250, cfg["composite"]["top_k_factors"],
                      cfg["composite"]["max_weight"])
    w = {k: v for k, v in w.items() if k in names} if w is not None else {}

    # 打分权重 100% 来自通过 IC/IR 门槛的价量因子。
    # PE/PB 的 IC 在本样本里是负的（成长/高估值占优），把没通过检验的因子塞进打分
    # 等于自我否定，所以它们只用作可交易性硬过滤，不参与打分。
    print(f"      打分权重: " + ", ".join(f"{k}={v:.3f}" for k, v in sorted(w.items(), key=lambda x: -x[1])))

    Z = {}
    for f in w:
        Z[f] = FA.winsorize_zscore(F[f].iloc[[-1]]).iloc[0]
    contrib = pd.DataFrame({f: Z[f] * wt for f, wt in w.items()})
    score = contrib.sum(axis=1, min_count=3).dropna()

    # ---- 【F7b · V1.0 冻结】引擎硬钉 linear ----
    # V1.0 唯一主策略 = 线性 IC 加权。ml/blend 分支已从冻结版**整体删除**：
    # 不允许"线性异常自动切 ML"，也不允许配置文件把引擎换成 ML。
    # 若外部传入 --engine 非 linear，直接报错退出（不降级、不静默回退）。
    engine = a.engine or cfg.get("pick_engine", "linear")
    if engine != "linear":
        raise SystemExit(
            f"[F7b] V1.0 冻结版只支持 engine=linear，收到 {engine!r}。"
            f"ML 不是 V1.0 主策略，拒绝运行。")
    ml_note = "线性IC加权（V1.0 唯一引擎）"
    print(f"      打分来源：{ml_note}", flush=True)

    # ---- 可交易性硬约束 ----
    pf = cfg.get("pick_filter", {})
    u = uni.set_index("symbol")
    ok_mask = pd.Series(True, index=score.index)
    if pf.get("min_mktcap_yi"):
        mc = u["mktcap"].reindex(score.index) / 1e8
        ok_mask &= (mc >= pf["min_mktcap_yi"]).fillna(False)
        print(f"      市值>={pf['min_mktcap_yi']}亿: 剩 {int(ok_mask.sum())}")
    if pf.get("min_amount_wan"):
        av = amt.tail(20).mean().reindex(score.index) / 1e4
        ok_mask &= (av >= pf["min_amount_wan"]).fillna(False)
        print(f"      日均成交>={pf['min_amount_wan']}万: 剩 {int(ok_mask.sum())}")
    if pf.get("exclude_loss"):
        pe = u["per"].reindex(score.index)
        ok_mask &= (pe > 0).fillna(False)
        print(f"      PE>0: 剩 {int(ok_mask.sum())}")
    day_ret = (close.iloc[-1] / close.iloc[-2] - 1) * 100
    # T 日涨停 → 次日大概率一字/高开买不进，保守剔除（只用 T 日信息，无前视）
    ok_mask &= (day_ret.reindex(score.index) < 9.5).fillna(False)
    print(f"      剔除当日涨停: 剩 {int(ok_mask.sum())}")

    score = score[ok_mask]
    top = score.nlargest(cfg["output"]["today_top_n"])

    rows = []
    for rk, (sym, sc) in enumerate(top.items(), 1):
        c = contrib.loc[sym].dropna().sort_values(ascending=False)
        pos = [f"{k}({v:+.2f})" for k, v in c.head(3).items()]
        neg = [f"{k}({v:+.2f})" for k, v in c.tail(2).items()]
        rows.append({
            "rank": rk, "代码": code6(sym), "名称": u.loc[sym, "name"] if sym in u.index else "",
            "现价": round(float(close.iloc[-1][sym]), 2),
            "当日涨跌%": round(float(day_ret.get(sym, np.nan)), 2),
            "总市值亿": round(float(u.loc[sym, "mktcap"]) / 1e8, 1) if sym in u.index else np.nan,
            "PE": round(float(u.loc[sym, "per"]), 1) if sym in u.index and pd.notna(u.loc[sym, "per"]) else np.nan,
            "PB": round(float(u.loc[sym, "pb"]), 2) if sym in u.index and pd.notna(u.loc[sym, "pb"]) else np.nan,
            "换手%": round(float(u.loc[sym, "turnoverratio"]), 2) if sym in u.index else np.nan,
            "综合分": round(float(sc), 3),
            "分位%": round(float((score < sc).mean() * 100), 1),
            "主要加分": " ".join(pos),
            "主要减分": " ".join(neg),
        })
    picks = pd.DataFrame(rows)
    picks.to_csv(os.path.join(OUT, "picks.csv"), index=False, encoding="utf-8-sig")
    print(picks[["rank", "代码", "名称", "现价", "当日涨跌%", "综合分", "主要加分"]].to_string(index=False))

    # ---------------- 汇总 ----------------
    signal_date = str(close.index[-1].date())
    summary = {
        "meta": meta,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        # ---- 信号日 / 数据截止日 / 执行提示（下游 schedule、sim 靠这几个键判断新鲜度）----
        "data_end": signal_date,
        "signal_date": signal_date,
        "data_freshness": meta.get("freshness"),
        "exec_hint": "次一交易日 09:30–15:00 执行（收盘后不能按收盘价成交）",
        "universe": {"n_stocks": int(close.shape[1]), "n_days": int(close.shape[0]),
                     "start": str(close.index[0].date()), "end": signal_date},
        "perf": perf,
        "n_factors": len(F),
        "n_A": int((res["grade"] == "A-可用").sum()),
        "n_B": int((res["grade"] == "B-观察").sum()),
        "n_C": int((res["grade"] == "C-无效").sum()),
        "top_factors": res.head(15)[["factor", "cn", "group", "ic_5", "ic_10", "ic_20",
                                     "ir_20", "win_20", "mono", "q5_q1", "grade"]]
                        .replace({np.nan: None}).to_dict("records"),
        "picks": picks.replace({np.nan: None}).to_dict("records"),
        "weights": {k: round(float(v), 4) for k, v in w.items()},
        "engine": ml_note or "线性IC加权",
        "quantile_files": {f: f"quantile_{f}.csv" for f in pick_q if f in curves},
        "corr_factors": list(corr.columns),
        "corr_matrix": np.round(corr.values, 2).tolist(),
    }
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    print(f"\n耗时 {time.time()-t0:.1f}s | 产物 -> {OUT}")


if __name__ == "__main__":
    main()
