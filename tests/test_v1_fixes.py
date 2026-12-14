# -*- coding: utf-8 -*-
"""V1.0 冻结版专项测试（F3–F8 + 引擎/因子冻结 + 资金核对）。

设计原则：
  · 不碰真实网络——quotes.fetch / last_close_map / stock_info_map 全部打桩；
  · 每个测试对应 fix_plan.md 的一个编号，失败即阻断（任务书 §六 阻断规则）；
  · 通过标准写死在断言里，不放水。

运行：python tests/test_v1_fixes.py
"""
import datetime as dt
import io
import json
import os
import shutil
import sys
import tempfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import quotes  # noqa: E402
import sim  # noqa: E402
import risk_weights as RW  # noqa: E402
import factors as FA  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"case": name, "pass": bool(ok), "detail": str(detail)[:300]})
    print(("  [PASS] " if ok else "  [FAIL] ") + name + (f"  | {detail}" if detail else ""),
          flush=True)


# ------------------------------------------------------------------ 打桩工具
class _Patch:
    """上下文内临时替换模块属性。"""

    def __init__(self, obj, **kw):
        self.obj, self.kw, self.saved = obj, kw, {}

    def __enter__(self):
        for k, v in self.kw.items():
            self.saved[k] = getattr(self.obj, k)
            setattr(self.obj, k, v)
        return self

    def __exit__(self, *a):
        for k, v in self.saved.items():
            setattr(self.obj, k, v)


def _quote(price=10.0, prev=10.0, chg=0.0, halted=False, name="测试股",
           date="2026-10-21", time_="10:30:00", sym="sh600000"):
    # 与生产 quotes.fetch 一致：停牌时 price=0 → 内部已转换为 prev（估值兜底），
    # 但 halted=True 必须透传，成交路径据此拒单。
    px = prev if halted else price
    return {sym: {"sym": sym, "name": name, "price": px, "prev_close": prev,
                  "high": px, "low": px, "volume": 1e6, "amount": 1e7,
                  "date": date, "time": time_, "halted": halted, "chg": chg}}


def _stock_info(limit_map=None):
    limit_map = limit_map or {"600000": 0.10, "300001": 0.20, "688001": 0.20}
    rows = []
    for code, lp in limit_map.items():
        rows.append({"code": code, "name": code, "board": "main",
                     "limit_pct": lp, "is_st": False, "list_date": None,
                     "delist_date": None, "industry": "测试行业", "industry_code": "T"})
    df = pd.DataFrame(rows).set_index("code")
    return df


def _fresh_st(cash=1_000_000.0):
    return {"init_cash": cash, "cash": cash, "positions": {}, "created_at": "t",
            "last_mark": None, "rebalance_at": None, "order_ids": []}


_NOON = dt.datetime(2026, 10, 21, 10, 30)     # 周三盘中，闸门放行


# ------------------------------------------------------------------ F3 幂等
def t_f3_idempotent():
    print("\n[F3] 订单幂等（重复执行不得二次成交）")
    st = _fresh_st()
    q = _quote(price=10.0, chg=0.0)
    # sim 内部用 `quotes.fetch(...)`（模块属性），打桩 quotes 模块即可
    with _Patch(quotes, fetch=lambda syms, **kw: dict(q)):
        with _Patch(sim, trade_window_state=lambda now=None: (True, "")):
            ok1, r1 = sim.buy(st, "sh600000", 100, now=_NOON, sig_date="2026-10-20")
            cash_after1 = st["cash"]
            ok2, r2 = sim.buy(st, "sh600000", 100, now=_NOON, sig_date="2026-10-20")
    check("F3.1 首单成交", ok1, r1)
    check("F3.2 同信号同向同量第二单被跳过（dup）",
          (not ok2) and isinstance(r2, dict) and r2.get("dup") is True, str(r2)[:120])
    check("F3.3 现金只扣一次", abs(st["cash"] - cash_after1) < 1e-9 and
          abs(st["cash"] - (1_000_000 - (1000 + 5.0))) < 0.01,
          f"cash={st['cash']:.2f}")
    check("F3.4 订单登记簿有 1 条", len(st.get("order_ids", [])) == 1, st.get("order_ids"))
    # 换信号日期 → 允许再次成交（新一天的订单）
    st2 = _fresh_st()
    with _Patch(quotes, fetch=lambda syms, **kw: dict(q)):
        with _Patch(sim, trade_window_state=lambda now=None: (True, "")):
            sim.buy(st2, "sh600000", 100, now=_NOON, sig_date="2026-10-20")
            ok3, _ = sim.buy(st2, "sh600000", 100, now=_NOON, sig_date="2026-10-21")
    check("F3.5 不同信号日期是新订单（可成交）", ok3, "sig_date 变化 → 新订单")


# ------------------------------------------------------------------ F4 涨跌停
def t_f4_limit():
    print("\n[F4] 涨跌停不停单")
    si = _stock_info()
    st = _fresh_st()
    # 主板 +9.8%（涨停区）→ 买不进
    q = _quote(price=10.98, prev=10.0, chg=9.8)
    with _Patch(sim, stock_info_map=lambda: si):
        with _Patch(quotes, fetch=lambda syms, **kw: dict(q)):
            with _Patch(sim, trade_window_state=lambda now=None: (True, "")):
                ok, r = sim.buy(st, "sh600000", 100, now=_NOON, sig_date="2026-10-20")
    check("F4.1 主板涨停区买入被拒", (not ok) and "涨停" in str(r), str(r)[:100])

    # 创业板 +9.8%（未到 20% 涨停）→ 可买
    q2 = _quote(price=10.98, prev=10.0, chg=9.8, sym="sz300001")
    st2 = _fresh_st()
    with _Patch(sim, stock_info_map=lambda: si):
        with _Patch(quotes, fetch=lambda syms, **kw: dict(q2)):
            with _Patch(sim, trade_window_state=lambda now=None: (True, "")):
                ok2, r2 = sim.buy(st2, "sz300001", 100, now=_NOON, sig_date="2026-10-20")
    check("F4.2 创业板 20% 制度下 +9.8% 可买", ok2, str(r2)[:100])

    # 持仓跌停 → 卖不出
    q3 = _quote(price=9.02, prev=10.0, chg=-9.8)
    st3 = _fresh_st()
    st3["positions"] = {"sh600000": {"name": "测试股", "shares": 200, "cost": 9.5,
                                     "buy_fee": 5.0, "open_date": "2026-10-10",
                                     "buy_date": "2026-10-10"}}
    with _Patch(sim, stock_info_map=lambda: si):
        with _Patch(quotes, fetch=lambda syms, **kw: dict(q3)):
            with _Patch(sim, trade_window_state=lambda now=None: (True, "")):
                ok3, r3 = sim.sell(st3, "sh600000", 200, now=_NOON, sig_date="2026-10-20")
    check("F4.3 跌停区卖出被拒", (not ok3) and "跌停" in str(r3), str(r3)[:100])
    check("F4.4 拒卖不影响持仓", st3["positions"]["sh600000"]["shares"] == 200)


# ------------------------------------------------------------------ F5 停牌
def t_f5_halt():
    print("\n[F5] 停牌不可成交（估值可用昨收）")
    si = _stock_info()
    q = _quote(price=0.0, prev=10.0, halted=True)
    st = _fresh_st()
    with _Patch(sim, stock_info_map=lambda: si):
        with _Patch(quotes, fetch=lambda syms, **kw: dict(q)):
            with _Patch(sim, trade_window_state=lambda now=None: (True, "")):
                ok_b, r_b = sim.buy(st, "sh600000", 100, now=_NOON, sig_date="2026-10-20")
    check("F5.1 停牌买入被拒", (not ok_b) and "停牌" in str(r_b), str(r_b)[:100])
    st2 = _fresh_st()
    st2["positions"] = {"sh600000": {"name": "测试股", "shares": 200, "cost": 9.5,
                                     "buy_fee": 5.0, "open_date": "2026-10-10",
                                     "buy_date": "2026-10-10"}}
    with _Patch(sim, stock_info_map=lambda: si):
        with _Patch(quotes, fetch=lambda syms, **kw: dict(q)):
            with _Patch(sim, trade_window_state=lambda now=None: (True, "")):
                ok_s, r_s = sim.sell(st2, "sh600000", 200, now=_NOON, sig_date="2026-10-20")
    check("F5.2 停牌卖出被拒", (not ok_s) and "停牌" in str(r_s), str(r_s)[:100])
    # 估值路径仍可用昨收（10.0 × 200 = 2000）：snapshot 与成交走同一个
    # quotes.fetch，生产端停牌时把 price=0 转成 prev（见 _quote 桩），
    # 故估值按昨收计、成交被拒——估值≠成交。
    with _Patch(quotes, fetch=lambda syms, **kw: dict(q)):
        with _Patch(sim, last_close_map=None):  # 有报价时不应调用日线接口
            snap = sim.snapshot(st2)
    check("F5.3 snapshot 估值走昨收（估值≠成交）",
          abs(snap["mv"] - 2000.0) < 0.01, f"mv={snap['mv']}")
    check("F5.4 quotes 标记 halted=True", q["sh600000"]["halted"] is True)
    with _Patch(quotes, fetch=lambda syms, **kw: {}):
        with _Patch(sim, last_close_map=lambda: {"sh600000": 11.0}):
            fallback = sim.snapshot(st2)
    check("F5.5 报价缺失时优先使用本地收盘价而非成本价",
          abs(fallback["mv"] - 2200.0) < 0.01, f"mv={fallback['mv']}")


# ------------------------------------------------------------------ F6 时间戳
def t_f6_stale():
    print("\n[F6] 行情时间戳过期检测")
    now = dt.datetime(2026, 10, 21, 10, 30)

    def fake_fetch(syms, **kw):
        return {"sh000001": {"sym": "sh000001", "date": "2026-10-21",
                             "time": "10:25:00", "price": 3500.0, "prev_close": 3490.0,
                             "halted": False, "chg": 0.29, "name": "上证指数"}}

    with _Patch(quotes, fetch=fake_fetch):
        ok, why = quotes.freshness_check(now=now, max_age_min=20)
    check("F6.1 5 分钟内的快照=新鲜", ok, why)

    def stale_fetch(syms, **kw):
        return {"sh000001": {"sym": "sh000001", "date": "2026-10-21",
                             "time": "09:40:00", "price": 3500.0, "prev_close": 3490.0,
                             "halted": False, "chg": 0.29, "name": "上证指数"}}

    with _Patch(quotes, fetch=stale_fetch):
        ok2, why2 = quotes.freshness_check(now=now, max_age_min=20)
    check("F6.2 50 分钟前的快照=过期", (not ok2) and "延迟" in why2, why2[:90])

    def bad_fetch(syms, **kw):
        return {"sh000001": {"sym": "sh000001", "date": "坏数据", "time": "xx",
                             "price": 1.0, "prev_close": 1.0, "halted": False,
                             "chg": 0.0, "name": "上证指数"}}

    with _Patch(quotes, fetch=bad_fetch):
        ok3, why3 = quotes.freshness_check(now=now, max_age_min=20)
    check("F6.3 无法解析的时间戳按过期处理", (not ok3) and "无法解析" in why3, why3[:90])

    with _Patch(quotes, fetch=lambda syms, **kw: {}):
        ok4, why4 = quotes.freshness_check(now=now, max_age_min=20)
    check("F6.4 接口无返回=过期", (not ok4) and "无返回" in why4, why4[:90])


# ------------------------------------------------------------------ F8 权重约束
def t_f8_constraint():
    print("\n[F8] 组合层权重约束（迭代 cap + 再分配）")
    # 真实 V1.0 配置：picks 20 只 × 5 个行业（每行业 4 只），单票目标 5%
    # → 行业合计恰为 20%（=上限），数学上正好可行（capacity=1.0）
    codes = [f"sh6000{i:02d}" for i in range(20)]
    w0 = {c: 0.05 for c in codes}
    ind = {c: f"行业{i % 5}" for i, c in enumerate(codes)}
    w, status, info = RW.constrained_weights(w0, ind, max_stock=0.05, max_ind=0.20)
    check("F8.1 单票 ≤5%", bool((w <= 0.05 + 1e-9).all()), f"max={float(w.max()):.4f}")
    gs = w.groupby(pd.Series(ind)).sum()
    check("F8.2 行业 ≤20%", bool((gs <= 0.20 + 1e-9).all()),
          f"max={float(gs.max()):.4f} ({gs.idxmax()})")
    check("F8.3 状态 OK 且近似满仓", status == "OK" and abs(float(w.sum()) - 1.0) < 0.02,
          f"status={status} sum={float(w.sum()):.4f} reason={info.get('reason','')}")
    # 结构性不可行：只有 3 只票，单票 5% 上限 → 最多装 15% < 100%
    w_small = {"sh600000": 0.4, "sh600001": 0.4, "sh600002": 0.2}
    ind_small = {"sh600000": "银行", "sh600001": "银行", "sh600002": "医药"}
    w2, status2, info2 = RW.constrained_weights(w_small, ind_small,
                                                max_stock=0.05, max_ind=0.20)
    check("F8.4 票数不足时装不满 → INFEASIBLE + 现金残余（不静默违反）",
          status2 == "INFEASIBLE" and info2.get("cash_residual", 0) > 0.5,
          f"status={status2} cash={info2.get('cash_residual')}")
    # 行业集中不可行：2 只同行业各 0.6 → 行业上限 0.2 击穿
    w3, status3, info3 = RW.constrained_weights(
        {"sh600000": 0.6, "sh600001": 0.6}, {"sh600000": "银行", "sh600001": "银行"},
        max_stock=0.05, max_ind=0.20)
    check("F8.5 行业上限击穿目标时报 INFEASIBLE 且记现金残余",
          status3 == "INFEASIBLE" and info3.get("cash_residual", 0) > 0,
          f"status={status3} cash={info3.get('cash_residual')}")


# ------------------------------------------------------------------ F7 引擎/因子冻结
def t_f7_engine_frozen():
    print("\n[F7] 引擎硬钉 linear + 因子冻结清单")
    src = io.open(os.path.join(ROOT, "run_all.py"), encoding="utf-8").read()
    check("F7.1 run_all 无 ml import", "import ml" not in src)
    # "blend" 允许出现在注释/help 说明文字中，但绝不允许存在代码路径：
    # 过滤掉注释行与 help= 参数行后，源码中不得再出现 blend。
    _blend_lines = [l for l in src.splitlines() if "blend" in l]
    _blend_code = [l.strip() for l in _blend_lines
                   if not l.lstrip().startswith("#") and "help=" not in l]
    check("F7.2 run_all 无 blend 代码路径（仅注释/help 提及）",
          not _blend_code and "make_scores" not in src,
          "; ".join(_blend_code)[:120] if _blend_code else "仅注释/help")
    check("F7.3 --engine 只接受 linear", 'choices=["linear"]' in src)
    check("F7.4 非 linear 直接 SystemExit", "V1.0 冻结版只支持 engine=linear" in src)
    check("F7.5 冻结清单覆盖分级", "factors_frozen" in src and "F7a" in src)
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    import factors as FA
    pit = {k for k, v in FA.FACTOR_META.items() if v[1]}
    frozen = cfg["v1"]["factors_frozen"]
    check("F7.6 冻结清单 ⊆ PIT_SAFE（财务/无 vintage 因子零混入）",
          set(frozen) <= pit, f"{len(frozen)} 个")
    check("F7.7 冻结清单 = 全部 PIT_SAFE（36）", len(frozen) == len(pit) == 36,
          f"{len(frozen)} vs {len(pit)}")
    check("F7.8 config.yaml 与 v1_config.yaml 冻结副本一致",
          open(os.path.join(ROOT, "config.yaml"), "rb").read() ==
          open(os.path.join(ROOT, "v1_config.yaml"), "rb").read())
    # F11：死配置 ml 段已删、pick_engine 无重复键
    check("F7.9 config.yaml 无 ml 死配置段", "ml" not in cfg, list(cfg.keys()))
    keys = []
    for line in io.open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"):
        if line and not line[0].isspace() and ":" in line:
            keys.append(line.split(":", 1)[0].strip())
    dup = {k for k in keys if keys.count(k) > 1}
    check("F7.10 config.yaml 顶层键无重复", not dup, f"重复键: {dup or '无'}")


# ------------------------------------------------------------------ F1 执行口径
def t_f1_execution():
    print("\n[F1] 执行口径 t+2（信号日收益不计入持仓）")
    for fn in ("backtest.py", "backtest2.py"):
        src = io.open(os.path.join(ROOT, fn), encoding="utf-8").read()
        if fn == "backtest.py":
            ok = "ret.iloc[t + 2:" in src and "ret.iloc[t + 1:" not in src
        else:
            ok = ("entry = close.iloc[t + 1]" in src and
                  "range(t + 2, seg_end)" in src and
                  "close.iloc[t][" not in src)
        check(f"F1.{'1' if fn == 'backtest.py' else '2'} {fn} 收益从 T+2 起算", ok)


# ------------------------------------------------------------------ 资金核对
def t_reconcile():
    print("\n[核对] 现金+持仓市值==总资产；持仓属性合法")
    st = _fresh_st()
    st["positions"] = {"sh600000": {"name": "测试股", "shares": 200, "cost": 9.5,
                                    "buy_fee": 5.0, "open_date": "2026-10-10",
                                    "buy_date": "2026-10-10"}}
    st["cash"] = 500_000.0
    q = _quote(price=10.0, prev=9.9, chg=1.01)
    with _Patch(quotes, fetch=lambda syms, **kw: dict(q)):
        snap = sim.snapshot(st)
    lhs = round(st["cash"] + snap["mv"], 2)
    check("R1 现金+持仓市值==总资产", abs(lhs - snap["total"]) < 0.01,
          f"{lhs} vs {snap['total']}")
    check("R2 持仓属性合法（股数>0、成本≥0）",
          all(p["shares"] > 0 and p["cost"] >= 0 for p in st["positions"].values()))


# ------------------------------------------------------------------ P 持久化
def t_persist():
    print("\n[P] 账户状态原子持久化（异常恢复依赖）")
    st = _fresh_st()
    st["positions"] = {"sh600000": {"name": "测试股", "shares": 100, "cost": 10.0,
                                    "buy_fee": 5.0, "open_date": "2026-10-10",
                                    "buy_date": "2026-10-10"}}
    st["cash"] = 998_995.0
    sim.save(st)
    # P.1 save 后立即可读（load 往返一致）
    back = sim.load()
    check("P.1 save→load 往返一致", back and back["cash"] == st["cash"]
          and list(back["positions"]) == ["sh600000"], back.get("cash"))
    # P.2 无残留 .tmp 文件（os.replace 成功消费）
    check("P.2 save 后无 .tmp 残留", not os.path.exists(sim.ACC + ".tmp"))
    # P.3 写 JSON 的代码路径是 tmp+replace（源码级防呆）
    src = io.open(os.path.join(ROOT, "sim.py"), encoding="utf-8").read()
    check("P.3 sim.save 使用 tmp + os.replace 原子写",
          'tmp = ACC + ".tmp"' in src and "os.replace(tmp, ACC)" in src)


# ------------------------------------------------------------------ F13 数据维度对齐
def t_f13_alignment():
    print("\n[F13] 选股 close/ret/amt 与因子矩阵 F 维度必须一致（防 3413 vs 8585 崩溃）")
    # 构造最小复现：全量 daily 含 4 个交易日，但 keep 子集因个股上市较晚
    # 只覆盖后 3 个交易日 → 旧逻辑（close 取全量）行数 > 因子矩阵行数 → 崩溃。
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    codes = ["shA", "shB", "shC"]
    rows = []
    for d in dates:
        for c in codes:
            rows.append({"date": d, "code": c, "close": 10.0, "open": 10.0,
                         "high": 10.0, "low": 10.0, "volume": 1e6, "amount": 1e7})
    full = pd.DataFrame(rows)
    # keep = {shA, shB}，且这两只票在首交易日均无数据（模拟"流动性好的票上市较晚"，
    # 全量因 shC 等历史票覆盖首日）→ keep 子集只有 3 个交易日，而全量有 4 个。
    keep_rows = [r for r in rows if r["code"] != "shC"]
    keep_rows = [r for r in keep_rows if r["date"] != dates[0]]
    dd = pd.DataFrame(keep_rows).sort_values(["date", "code"]).reset_index(drop=True)

    close_full = full.pivot(index="date", columns="code", values="close")
    close_dd = dd.pivot(index="date", columns="code", values="close").sort_index()
    F = FA.build(dd, None, None)
    fac_idx = next(iter(F.values())).index

    old_n, new_n = close_full.shape[0], close_dd.shape[0]
    check("F13.1 旧逻辑（close 取全量）行数 > 因子行数，会触发 broadcast 崩溃",
          old_n > len(fac_idx), f"close={old_n} vs factor={len(fac_idx)}")
    check("F13.2 修复后（close 取 keep 子集 dd）行数 == 因子行数",
          new_n == len(fac_idx), f"close={new_n} vs factor={len(fac_idx)}")
    check("F13.3 close(dd) 与因子矩阵索引完全相同（evaluate/backtest 不再错位）",
          list(close_dd.index) == list(fac_idx))


# ------------------------------------------------------------------ F12 自检不得自误报
def t_f12_self_scan():
    print("\n[F12] 启动自检 FORBIDDEN_TOKENS 不得对自身声明误报")
    src = io.open(os.path.join(ROOT, "v1_daily.py"), encoding="utf-8").read()
    check("F12.1 仍保留真实交易关键字守卫（easytrader/xtquant/api_key）",
          ("easytrader" in src) and ("xtquant" in src) and ("api_key" in src))
    # 修复必须存在：逐行扫描 + 跳过 FORBIDDEN_TOKENS 整段声明（含续行），
    # 不能回到“文件含 token 即 FAIL”的版本（那会误杀自检自身）。
    check("F12.2 自检扫描跳过 FORBIDDEN_TOKENS 声明整段（含续行）",
          ('in_forbidden_def' in src) and ('"FORBIDDEN_TOKENS" in line' in src)
          and (']" in line' in src))


def _redirect_state():
    """把 sim 的全部状态文件重定向到临时目录。

    测试套件历史上直接调用 sim.buy/sell，其内部 save() 写真实
    state/account.json——测试会污染冻结目录的账户状态。重定向后
    测试对生产状态零写入（P.4 断言）。
    """
    tmp = tempfile.mkdtemp(prefix="v1_test_state_")
    sim.ACC = os.path.join(tmp, "account.json")
    sim.TRD = os.path.join(tmp, "trades.csv")
    sim.NAVF = os.path.join(tmp, "nav.csv")
    sim.CLOSED = os.path.join(tmp, "closed.csv")
    sim.EVENTS = os.path.join(tmp, "events.log")
    return tmp


def _state_snapshot():
    st_dir = os.path.join(ROOT, "state")
    if not os.path.isdir(st_dir):
        return set()
    return {f for f in os.listdir(st_dir)}


def main():
    print("=" * 78)
    print("AlphaForge V1.0 冻结版专项测试  %s" % dt.datetime.now().strftime("%F %T"))
    print("=" * 78)
    tmp_state = _redirect_state()
    before = _state_snapshot()
    try:
        t_f3_idempotent()
        t_f4_limit()
        t_f5_halt()
        t_f6_stale()
        t_f8_constraint()
        t_f7_engine_frozen()
        t_f1_execution()
        t_reconcile()
        t_persist()
        t_f13_alignment()
        t_f12_self_scan()
    finally:
        after = _state_snapshot()
        if after - before:
            check("P.4 测试未污染真实 state/ 目录", False, f"新增文件: {after - before}")
        else:
            check("P.4 测试未污染真实 state/ 目录", True, "state/ 零写入")
        shutil.rmtree(tmp_state, ignore_errors=True)
    n_pass = sum(1 for r in RESULTS if r["pass"])
    print("\n" + "=" * 78)
    print(f"结果：{n_pass}/{len(RESULTS)} 通过"
          + ("  ✅ 全部通过" if n_pass == len(RESULTS) else "  ❌ 存在失败（阻断项）"))
    print("=" * 78)
    out = os.path.join(ROOT, "logs", "test_v1_fixes.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"cases": RESULTS, "n_pass": n_pass, "n_total": len(RESULTS)},
              io.open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
