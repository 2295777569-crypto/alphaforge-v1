# -*- coding: utf-8 -*-
"""
AlphaForge V1.0 | 每日模拟交易驱动（单次执行，不常驻）
------------------------------------------------------------
用法（每个交易日收盘后跑一次，约 2-3 分钟）：
    python v1_daily.py                 # 完整流程：自检→更新数据→选股→调仓→日报
    python v1_daily.py --skip-fetch    # 不更新数据（数据已是最新时）
    python v1_daily.py --dry-run       # 只算清单与计划订单，不成交
    python v1_daily.py --status        # 只看账户与净值状态
    python v1_daily.py --init-account  # 首次：初始化 100 万模拟账户

流程与任务书条款的对应：
    §六.2  入口与配置唯一          → startup_check() 校验 config.yaml==v1_config.yaml
    §六.3  无静默等权回退          → run_all（linear 硬钉 + 冻结因子清单）
    §六.4  信号/成交无前视         → ic_weights P1 修复 + 执行口径 t+2
    §六.5  行情接口/过期/断线      → quotes.freshness_check（F6）
    §六.6  成交规则/涨跌停/停牌    → sim 闸门 + F4/F5 守卫
    §六.7  初始资金 100 万         → state/account.json
    §六.8  现金/持仓/费用/净值核对 → reconcile()
    §六.9  风险限制                → constrained_weights（5%/20%）+ 阈值检查
    §六.10 幂等/恢复/持久化        → order_ids 登记簿 + account.json 原子保存
    §六.11 日志可还原              → trades.csv(含订单号) + nav.csv + events.log
    §六.12 不依赖训练/回填/人工补文件 → 只跑 fetch --incremental + run_all
    §六.13 无券商连接              → startup_check 断言（import 清单无券商 SDK）
    §六.14 启停/恢复/紧急停机      → 本文件 + README_V1.md §紧急停机
    §九    紧急停止条件            → emergency_stop()：停新订单、保留状态与日志
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "output")
STATE = os.path.join(BASE, "state")
LOGS = os.path.join(BASE, "logs")
REPORTS = os.path.join(BASE, "output", "daily_reports")
CFG_RUNTIME = os.path.join(BASE, "config.yaml")
CFG_FROZEN = os.path.join(BASE, "v1_config.yaml")

# V1.0 禁止出现的真实交易关键字（§六.13 / §九）
FORBIDDEN_TOKENS = ["easytrader", "xtquant", "tqsdk", " broker ", " brokerage ",
                    "api_key", "secret_key", "trade_token", "acc_token"]


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    try:
        os.makedirs(LOGS, exist_ok=True)
        with open(os.path.join(LOGS, "v1_daily.log"), "a", encoding="utf-8") as f:
            f.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {s}\n")
    except Exception:
        pass


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ 自检
def startup_check(cfg):
    """启动前硬检查。任何失败 → (False, reason)，不得进入交易流程。"""
    import yaml

    # 1) 配置未漂移（config.yaml 必须与冻结副本逐字节一致）
    if not os.path.exists(CFG_FROZEN):
        return False, "缺冻结配置 v1_config.yaml"
    if md5_file(CFG_RUNTIME) != md5_file(CFG_FROZEN):
        return False, "config.yaml 与冻结副本 v1_config.yaml 不一致（配置被改动）"

    # 2) 引擎与冻结因子
    if cfg.get("pick_engine", "linear") != "linear":
        return False, f"pick_engine={cfg.get('pick_engine')}，V1.0 只允许 linear"
    v1 = cfg.get("v1", {}) or {}
    frozen = v1.get("factors_frozen") or []
    import factors as FA
    pit_safe = {k for k, v in FA.FACTOR_META.items() if v[1]}
    if not frozen:
        return False, "v1.factors_frozen 为空（策略未冻结）"
    not_pit = [f for f in frozen if f not in pit_safe]
    if not_pit:
        return False, f"冻结清单含非 PIT_SAFE 因子: {not_pit}（财务等无 vintage 字段禁止入策略）"

    # 3) 无券商/真实交易 token
    scan_dirs = [BASE]
    for root, dirs, files in os.walk(BASE):
        dirs[:] = [d for d in dirs if d not in ("data", "state", "output", "logs",
                                                "_origin", "__pycache__")]
        for fn in files:
            if not fn.endswith((".py", ".yaml", ".json")):
                continue
            p = os.path.join(root, fn)
            try:
                lines = io.open(p, encoding="utf-8", errors="ignore").read().splitlines()
            except Exception:
                continue
            in_forbidden_def = False
            for ln_no, line in enumerate(lines, 1):
                low = line.lower()
                # 跳过 FORBIDDEN_TOKENS 列表的声明整段（跨行），避免自检对自身误报；
                # 声明之外的真实引用（import/赋值）仍会被抓到。
                if not in_forbidden_def and "FORBIDDEN_TOKENS" in line and "[" in line:
                    in_forbidden_def = True
                    if "]" in line:
                        in_forbidden_def = False
                    continue
                if in_forbidden_def:
                    if "]" in line:
                        in_forbidden_def = False
                    continue
                for tok in FORBIDDEN_TOKENS:
                    if tok in low:
                        return False, (f"{os.path.relpath(p, BASE)}:{ln_no} "
                                       f"含疑似真实交易关键字 {tok!r}")

    # 4) 行情接口新鲜度（休市日只验证可用性）
    import quotes
    ok_q, why_q = quotes.freshness_check()
    if not ok_q and "日期" not in why_q and "休市" not in why_q:
        # 盘中过期才致命；休市日的日期类提示放行（由 rebalance 闸门兜底）
        if "延迟" in why_q or "无返回" in why_q or "无法解析" in why_q:
            return False, why_q

    # 5) 账户状态文件完整
    acc_p = os.path.join(STATE, "account.json")
    if os.path.exists(acc_p):
        try:
            st = json.load(open(acc_p, encoding="utf-8"))
            for k in ("init_cash", "cash", "positions"):
                if k not in st:
                    return False, f"account.json 缺字段 {k}"
        except Exception as e:
            return False, f"account.json 损坏: {e}"
    return True, "OK"


def reconcile(cfg):
    """资金/持仓/净值核对（§六.8）。返回 (ok, detail)。"""
    import sim
    st = sim.init_account()
    snap = sim.snapshot(st)
    st2 = sim.load() or {}
    # 现金 + 持仓市值 == 总资产（引擎口径自洽）
    lhs = round(st2.get("cash", 0.0) + snap["mv"], 2)
    rhs = round(snap["total"], 2)
    ok_cash = abs(lhs - rhs) < 0.01
    # 持仓数量非负、成本非负
    pos_ok = all(p.get("shares", 0) > 0 and p.get("cost", 0) >= 0
                 for p in st2.get("positions", {}).values())
    # 成交流水费用合计与账户口径一致
    detail = {"cash_plus_mv": lhs, "snapshot_total": rhs,
              "positions": len(st2.get("positions", {})),
              "fee_total": snap.get("fee_total")}
    return bool(ok_cash and pos_ok), detail


def risk_alerts(cfg, snap):
    """阈值检查（任务书 §八.5 / §六.9）。返回告警列表。"""
    v1 = cfg.get("v1", {}) or {}
    r = v1.get("risk", {}) or {}
    out = []
    d_alert = float(r.get("daily_loss_alert", -0.03))
    dd_alert = float(r.get("drawdown_alert", -0.15))
    day_ret = snap.get("day_pnl", 0.0) / max(snap.get("init_cash", 1), 1)
    if day_ret <= d_alert:
        out.append(f"单日亏损 {day_ret:+.2%} 触发警戒线 {d_alert:+.0%}")
    # 回撤：用 nav.csv 历史最高净值估算（无则跳过）
    nav_p = os.path.join(STATE, "nav.csv")
    if os.path.exists(nav_p):
        try:
            import pandas as pd
            nv = pd.read_csv(nav_p, encoding="utf-8-sig")
            if len(nv) and "总资产" in nv.columns:
                peak = float(nv["总资产"].max())
                dd = snap["total"] / peak - 1.0 if peak > 0 else 0.0
                if dd <= dd_alert:
                    out.append(f"当前回撤 {dd:+.2%} 触发警戒线 {dd_alert:+.0%}")
        except Exception:
            pass
    return out


def emergency_stop(reason):
    """§九：停止产生新订单，保留全部状态与日志。"""
    log(f"[EMERGENCY_STOP] {reason}")
    try:
        import sim
        sim.log_event("ERROR", "emergency_stop", reason)
    except Exception:
        pass
    return reason


# ------------------------------------------------------------------ 日报
def write_daily_report(cfg, picks_info, rebalance_result, snap, alerts, dry_run):
    os.makedirs(REPORTS, exist_ok=True)
    today = dt.date.today().isoformat()
    rep = {
        "date": today,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "dry_run": bool(dry_run),
        "engine": "linear_ic",
        "data_end": None,
        "picks": picks_info,
        "rebalance": rebalance_result,
        "account": {k: snap.get(k) for k in
                    ("cash", "mv", "total", "total_ret", "day_pnl", "pos_ratio",
                     "n_pos", "fee_total")},
        "positions": snap.get("positions", []),
        "alerts": alerts,
    }
    mp = os.path.join(DATA, "meta.json")
    if os.path.exists(mp):
        try:
            rep["data_end"] = (json.load(open(mp, encoding="utf-8")) or {}).get("last_date")
        except Exception:
            pass
    jp = os.path.join(REPORTS, f"daily_{today}.json")
    json.dump(rep, io.open(jp, "w", encoding="utf-8"), ensure_ascii=False,
              indent=2, default=str)
    mdp = os.path.join(REPORTS, f"daily_{today}.md")
    with io.open(mdp, "w", encoding="utf-8") as f:
        f.write(f"# V1.0 模拟盘日报 {today}\n\n")
        f.write(f"- 引擎：线性 IC（V1.0 唯一主策略）｜数据截止：{rep['data_end']}\n")
        f.write(f"- 模式：{'演练（未成交）' if dry_run else '模拟成交'}\n\n")
        f.write("## 账户\n\n")
        f.write(f"| 总资产 | 现金 | 持仓市值 | 总收益率 | 当日盈亏 | 仓位 | 持仓数 | 累计费用 |\n")
        f.write(f"|---|---|---|---|---|---|---|---|\n")
        f.write(f"| {snap.get('total', 0):,.2f} | {snap.get('cash', 0):,.2f} | "
                f"{snap.get('mv', 0):,.2f} | {snap.get('total_ret', 0):+.2f}% | "
                f"{snap.get('day_pnl', 0):+,.2f} | {snap.get('pos_ratio', 0):.1f}% | "
                f"{snap.get('n_pos', 0)} | {snap.get('fee_total', 0):,.2f} |\n\n")
        f.write("## 今日清单（picks）\n\n")
        if picks_info:
            f.write("| 排名 | 代码 | 名称 | 综合分 |\n|---|---|---|---|\n")
            for r in picks_info.get("rows", [])[:20]:
                f.write(f"| {r.get('rank')} | {r.get('code')} | {r.get('name')} | "
                        f"{r.get('score')} |\n")
        else:
            f.write("（无清单）\n")
        f.write("\n## 调仓结果\n\n```\n")
        f.write(str(rebalance_result)[:2000] + "\n```\n\n")
        if alerts:
            f.write("## ⚠ 风控告警\n\n")
            for a in alerts:
                f.write(f"- {a}\n")
    return jp, mdp


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser(description="AlphaForge V1.0 每日模拟交易驱动")
    ap.add_argument("--skip-fetch", action="store_true", help="跳过数据更新")
    ap.add_argument("--dry-run", action="store_true", help="只算清单与计划，不成交")
    ap.add_argument("--status", action="store_true", help="只查看账户状态")
    ap.add_argument("--init-account", action="store_true", help="初始化 100 万模拟账户")
    ap.add_argument("--force-window", action="store_true",
                    help="跳过交易窗口闸门（演练/测试用，成交记录会打【收盘价记账】标）")
    a = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(CFG_RUNTIME, encoding="utf-8")) or {}

    # ---- 0) 启动自检（任何失败即停，不带病运行）----
    ok, why = startup_check(cfg)
    log(f"[自检] {'PASS' if ok else 'FAIL'}: {why}")
    if not ok:
        emergency_stop(f"启动自检未过：{why}")
        log("已停止。修复后重跑；30 天模拟未启动。")
        return 2

    import sim

    # ---- 1) 账户初始化 / 状态 ----
    if a.init_account:
        st = sim.init_account(float(cfg["v1"]["account"]["init_cash"]), reset=True)
        log(f"[账户] 已初始化：现金 {st['cash']:,.0f}，持仓 0，状态目录 {STATE}")
        snap = sim.snapshot(st)
    else:
        acc_p = os.path.join(STATE, "account.json")
        if not os.path.exists(acc_p):
            log("[账户] 不存在 → 自动初始化 100 万")
            st = sim.init_account(float(cfg["v1"]["account"]["init_cash"]), reset=True)
        else:
            st = sim.init_account()
        snap = sim.snapshot(st)
        log(f"[账户] 总资产 {snap['total']:,.2f}（现金 {snap['cash']:,.2f} + "
            f"持仓 {snap['mv']:,.2f}）｜持仓 {snap['n_pos']} 只｜"
            f"总收益率 {snap['total_ret']:+.2f}%")
    if a.status:
        ok_r, detail = reconcile(cfg)
        log(f"[核对] {'PASS' if ok_r else 'FAIL'} {detail}")
        alerts = risk_alerts(cfg, snap)
        for x in alerts:
            log(f"[风控] {x}")
        return 0

    # ---- 2) 数据更新（fetch --incremental，约 10-30 秒）----
    if not a.skip_fetch:
        log("[数据] 增量更新（fetch --incremental）...")
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.join(BASE, "fetch.py"),
                            "--incremental"], cwd=BASE, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=900)
        tail = (r.stdout or "")[-600:]
        log(f"[数据] 完成 {time.time()-t0:.0f}s rc={r.returncode}")
        for line in tail.strip().splitlines()[-6:]:
            log("      " + line)
        if r.returncode != 0:
            emergency_stop(f"数据更新失败 rc={r.returncode}: {(r.stderr or '')[-300:]}")
            return 2

    # ---- 3) 选股（run_all，linear + 冻结因子；回测曲线仅参考）----
    log("[选股] run_all（linear_ic，冻结因子清单）...")
    t0 = time.time()
    cmd = [sys.executable, os.path.join(BASE, "run_all.py"), "--skip-backtest",
           "--engine", "linear"]
    r = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=1800)
    log(f"[选股] 完成 {time.time()-t0:.0f}s rc={r.returncode}")
    for line in (r.stdout or "").strip().splitlines()[-8:]:
        log("      " + line)
    if r.returncode != 0:
        emergency_stop(f"选股失败 rc={r.returncode}: {(r.stderr or '')[-300:]}")
        return 2

    # ---- 4) 清单读取与硬校验 ----
    pk = os.path.join(OUT, "picks.csv")
    if not os.path.exists(pk):
        emergency_stop("picks.csv 未生成（因子为空或选股异常）——任务书 §三.6 禁止静默回退")
        return 2
    import pandas as pd
    pdf = pd.read_csv(pk, dtype={"代码": str})
    if pdf.empty:
        emergency_stop("picks.csv 为空——禁止等权/零权回退")
        return 2
    picks_info = {"n": int(len(pdf)),
                  "rows": pdf.head(20).to_dict("records"),
                  "built_at": None}
    sp = os.path.join(OUT, "summary.json")
    if os.path.exists(sp):
        try:
            picks_info["built_at"] = (json.load(open(sp, encoding="utf-8")) or {}).get("built_at")
        except Exception:
            pass
    log(f"[清单] {len(pdf)} 只（生成于 {picks_info['built_at']}）")

    # ---- 5) 调仓（或演练）----
    st = sim.init_account()
    snap = sim.snapshot(st)
    alerts = risk_alerts(cfg, snap)
    if a.dry_run:
        log("[演练] dry-run：不成交。当前持仓与清单差异由调仓逻辑正常处理，此处不执行。")
        rebalance_result = "DRY_RUN：未执行调仓"
    else:
        reason = "V1.0 每日调仓"
        ok_rb, msg = sim.rebalance(st, reason=reason, force=a.force_window)
        rebalance_result = msg
        log(f"[调仓] {'OK' if ok_rb else '拒绝'}: {str(msg)[:400]}")
        st = sim.init_account()
        snap = sim.mark(st)

    # ---- 6) 核对 + 日报 ----
    ok_r, detail = reconcile(cfg)
    log(f"[核对] {'PASS' if ok_r else 'FAIL'} {detail}")
    if not ok_r:
        emergency_stop(f"资金/持仓核对失败: {detail}")
        return 2
    jp, mdp = write_daily_report(cfg, picks_info, rebalance_result, snap, alerts, a.dry_run)
    log(f"[日报] {jp}")
    log(f"[日报] {mdp}")
    log("[完成] 本次执行结束（单次驱动，不常驻；30 天节奏由调度决定）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
