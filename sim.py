# -*- coding: utf-8 -*-
"""
AlphaForge | 模拟盘账户引擎
------------------------------------------------------------
真实规则，不是记账游戏：
  · 100 股整手买卖
  · 佣金万 2.5（最低 5 元）+ 卖出印花税万 5
  · T+1（当日买入不可卖）
  · 成交价 = 盘中实时价；收盘后 = 当日收盘价
状态存 sim/account.json，流水 sim/trades.csv，净值 sim/nav.csv

用法：
  python sim.py init --cash 1000000     重置账户
  python sim.py status                  看持仓与盈亏
  python sim.py rebalance               按 picks.csv + 大盘状态调仓
  python sim.py buy 600519 200          买入 200 股
  python sim.py sell 600519 100         卖出 100 股
  python sim.py mark                    用最新价记一次净值
  python sim.py closed                  看已清仓记录（每笔赚/赔多少）
  python sim.py trades                  看全部成交流水
------------------------------------------------------------
盈亏口径（2026-10-20 补齐）：
  · 浮动盈亏 = 当前持仓市值 - 持仓成本（未落袋）
  · 已实现盈亏 = 卖出时的净额 - 该批持仓成本（已落袋，扣双边费用）
  · 总资产 = 现金 + 持仓市值；总盈亏 = 总资产 - 初始资金
  · 三者关系：总盈亏 = 已实现盈亏 + 当前浮动盈亏 - 历史累计费用差额
    卖出本身不改变总资产（市值转现金），只改变盈亏的"存在形式"
------------------------------------------------------------
"""
import os, sys, json, csv, time, argparse, datetime as dt
import pandas as pd

import quotes
import math
import risk_weights as RW
from costs import COMM_RATE, COMM_MIN, STAMP_RATE, fee_of

BASE = os.path.dirname(os.path.abspath(__file__))
# 【V1.0 冻结 · 2026-10-21】独立状态目录：与 quant/sim 完全隔离，
# 独立配置、独立账户、独立日志，回滚不碰旧版证据。
SIM = os.path.join(BASE, "state")
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "output")
LOGS = os.path.join(BASE, "logs")
ACC = os.path.join(SIM, "account.json")
TRD = os.path.join(SIM, "trades.csv")
NAVF = os.path.join(SIM, "nav.csv")
CLOSED = os.path.join(SIM, "closed.csv")   # 已平仓回合台账
EVENTS = os.path.join(LOGS, "events.log")  # 紧急停止/风控事件日志

TRD_FIELDS = ["时间", "订单号", "代码", "名称", "方向", "股数", "价格", "金额", "费用", "原因",
              "持仓成本价", "实现盈亏", "实现盈亏%", "持股天数"]
CLS_FIELDS = ["平仓时间", "代码", "名称", "股数", "建仓时间", "买入均价", "卖出均价",
              "买入金额", "卖出金额", "买入费用", "卖出费用", "毛盈亏", "净盈亏",
              "收益率%", "持股天数", "平仓原因"]

for _d in (SIM, LOGS):
    os.makedirs(_d, exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---- 交易窗口闸门 ----
# 为什么要拦：收盘后拿到的"实时价"就是当日收盘价，盘前拿到的是昨收——
# 两者都是「已知且无法再成交」的价格，按它记账等于纸上成交（不可实现的假设）。
# 因子标签预测的是 [T+1, T+N+1]（建仓价 T+1 收盘），所以清单只能在次一交易日
# 09:30–15:00 的盘中执行，才与标签口径一致。
CLOSE_HM, OPEN_HM = 1500, 930
GATE_ENABLED = True                 # 总开关：置 False 可整体回滚
FORCE_TAG = "【收盘价记账】"

# 【V1.0 · F5】停牌与行情过期标记（由 quotes.fetch 提供）
#   halted=True  → 该票当前停牌，**不可按昨收成交**（估值可用，成交不可）
# 【V1.0 · F4】逐股涨跌停阈值来自 stock_info.limit_pct（主板 10%/双创 20%/ST 5%/北交所 30%）
_LIMIT_BUF = 0.3                    # 保守缓冲：距涨停板不足 0.3pp 即视为买不进


def log_event(level, kind, msg):
    """事件日志：紧急停止/风控/拒单原因，供事后审计（append-only）。"""
    try:
        with open(EVENTS, "a", encoding="utf-8") as f:
            f.write(f"{now_str()} [{level}] {kind} {msg}\n")
    except Exception:
        pass


_STOCK_INFO = None


def stock_info_map():
    """逐股静态属性：limit_pct / industry。V1.0 独立数据目录。"""
    global _STOCK_INFO
    if _STOCK_INFO is None:
        p = os.path.join(DATA, "stock_info.pkl")
        if os.path.exists(p):
            si = pd.read_pickle(p)
            si = si.set_index(si["code"].astype(str).str[-6:].str.zfill(6))
            _STOCK_INFO = si
        else:
            _STOCK_INFO = pd.DataFrame(columns=["code", "limit_pct", "industry"])
    return _STOCK_INFO


def limit_pct_of(sym):
    """该票涨跌停幅度；缺失按主板 10% 保守处理。"""
    si = stock_info_map()
    c = code6(sym)
    if c in si.index:
        try:
            v = float(si.loc[c, "limit_pct"])
            if v > 0:
                return v
        except Exception:
            pass
    return 0.10


def industry_of(sym):
    si = stock_info_map()
    c = code6(sym)
    if c in si.index:
        v = si.loc[c, "industry"] if "industry" in si.columns else None
        if isinstance(v, str) and v and v != "nan":
            return v
    return "未知"


def _v1_cfg():
    """V1.0 策略配置（config.yaml = v1_config.yaml 的运行时副本，启动时校验一致）。"""
    import yaml
    p = os.path.join(BASE, "config.yaml")
    try:
        with open(p, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _tradable_guard(sym, side, q, now=None):
    """F4/F5 成交前保守校验。返回 (ok, reason)。

    · 停牌（halted）→ 不可成交（估值才允许用昨收）
    · 买入：现价涨幅 ≥ 涨停幅度-缓冲 → 买不进
    · 卖出：现价跌幅 ≥ 跌停幅度-缓冲 → 卖不出
    """
    if q is None:
        return False, "取不到实时行情，拒绝按陈旧价格成交（F5 保守规则）"
    if not math.isfinite(q.get("price") or 0) or not math.isfinite(q.get("chg") or 0):
        return False, "行情数值异常"
    if q.get("halted"):
        return False, "该股停牌中，不可成交（F5：停牌不许按昨收记账）"
    if GATE_ENABLED:
        clock = now or dt.datetime.now()
        try:
            stamp = dt.datetime.fromisoformat(q["date"] + " " + q["time"])
            age = (clock - stamp).total_seconds()
        except (TypeError, ValueError, KeyError):
            return False, "个股行情时间戳无效"
        if stamp.date() != clock.date() or not -60 <= age <= quotes.MAX_QUOTE_AGE_MIN * 60:
            return False, "个股行情时间异常或过期"
    lp = limit_pct_of(sym) * 100.0
    chg = q.get("chg")
    if chg is None:
        return False, "行情缺涨跌幅字段，拒绝成交（F4 保守规则）"
    if side == "buy" and chg >= lp - _LIMIT_BUF:
        return False, f"当前 +{chg:.2f}% 已达涨停区（上限 {lp:.0f}%），买不进（F4）"
    if side == "sell" and chg <= -(lp - _LIMIT_BUF):
        return False, f"当前 {chg:.2f}% 已达跌停区（下限 -{lp:.0f}%），卖不出（F4）"
    return True, ""


def trade_window_state(now=None):
    """当前是否允许按实时价成交。纯函数，可注入时钟做单测。返回 (allowed, reason)"""
    if not GATE_ENABLED:
        return True, ""
    n = now or dt.datetime.now()
    if n.weekday() >= 5:
        return False, (f"今天休市（{n:%m-%d} 周{'一二三四五六日'[n.weekday()]}）："
                       f"行情是上一交易日收盘价，不能按此成交")
    hm = n.hour * 100 + n.minute
    if hm < OPEN_HM:
        return False, (f"开盘前（{n:%H:%M}）：行情返回的是昨收价，不能按此成交。"
                       f"请在 09:30–15:00 之间执行")
    if hm >= CLOSE_HM:
        return False, (f"已收盘（{n:%H:%M}）：当前价就是今日收盘价，无法再成交。"
                       f"清单应在次一交易日 09:30–15:00 执行；"
                       f"确需按收盘价记账请加 --force（会打 {FORCE_TAG} 标记）")
    return True, ""


# ------------------------------------------------------------------ 工具
def now_str():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def code6(sym):
    return sym[2:] if len(sym) > 6 else sym



_LAST_CLOSE = None


def last_close_map():
    """本地日线最后一日收盘价，行情接口拿不到时兜底"""
    global _LAST_CLOSE
    if _LAST_CLOSE is None:
        d = pd.read_pickle(os.path.join(DATA, "daily.pkl"))
        _LAST_CLOSE = d.sort_values("date").groupby("code")["close"].last().to_dict()
    return _LAST_CLOSE


def load():
    if not os.path.exists(ACC):
        return None
    with open(ACC, encoding="utf-8") as f:
        return json.load(f)


def save(st):
    """原子持久化：先写 .tmp 再 os.replace，避免进程中断留下半个 JSON。

    F8b（V1.0 冻结版新增）：异常恢复依赖 account.json 始终可解析，
    直接覆写在崩溃瞬间可能产生截断文件，导致 load() 失败、账户状态丢失。
    """
    os.makedirs(SIM, exist_ok=True)
    tmp = ACC + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, ACC)          # 同盘原子替换，要么旧要么新


def init_account(cash=1_000_000.0, reset=False):
    if os.path.exists(ACC) and not reset:
        return load()
    st = {"init_cash": float(cash), "cash": float(cash), "positions": {},
          "created_at": now_str(), "last_mark": None, "rebalance_at": None,
          "order_ids": []}          # F3：幂等订单登记簿
    if reset:
        import shutil
        files = [p for p in (ACC, TRD, NAVF, CLOSED) if os.path.exists(p)]
        if files:
            backup = os.path.join(SIM, "backup", dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
            os.makedirs(backup)
            for path in files:
                shutil.copy2(path, backup)
    save(st)
    for p in (TRD, NAVF, CLOSED):
        if os.path.exists(p) and reset:
            os.remove(p)
    return st


def _migrate_trades():
    """旧版 trades.csv（9 列）补齐新字段。

    F10（V1.0 冻结版修复）：必须按**列名**对齐，不能按位置 zip——
    新表在 2 号位插入了"订单号"，旧格式没有该列，按位置映射会把
    代码写进订单号、名称写进代码……整列错位（静默数据污染）。
    """
    if not os.path.exists(TRD):
        return
    with open(TRD, encoding="utf-8-sig") as f:
        raw = f.read().strip().splitlines()
    if not raw:
        return
    head = [h.strip() for h in raw[0].split(",")]
    if set(TRD_FIELDS) <= set(head):
        return                      # 已是新格式（含 14 列全字段）
    rows = []
    for line in raw[1:]:
        cells = [c.strip() for c in line.split(",")]
        rec_old = dict(zip(head, cells))
        rows.append({k: rec_old.get(k, "") for k in TRD_FIELDS})
    with open(TRD, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=TRD_FIELDS)
        w.writeheader()
        w.writerows(rows)


def log_trade(rec):
    _migrate_trades()
    new = not os.path.exists(TRD)
    rec = {k: rec.get(k, "") for k in TRD_FIELDS}
    with open(TRD, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=TRD_FIELDS)
        if new:
            w.writeheader()
        w.writerow(rec)


def log_close(rec):
    """记一笔完整的买卖回合（清仓时写）"""
    new = not os.path.exists(CLOSED)
    rec = {k: rec.get(k, "") for k in CLS_FIELDS}
    with open(CLOSED, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CLS_FIELDS)
        if new:
            w.writeheader()
        w.writerow(rec)


def realized_summary():
    """已落袋盈亏总览（从 closed.csv 汇总）"""
    z = {"n": 0, "win": 0, "gross": 0.0, "net": 0.0, "fee": 0.0, "cost": 0.0,
         "days": 0.0, "best": None, "worst": None, "rows": []}
    if not os.path.exists(CLOSED):
        return z
    df = pd.read_csv(CLOSED, encoding="utf-8-sig", dtype={"代码": str})
    if df.empty:
        return z
    df["净盈亏"] = pd.to_numeric(df["净盈亏"], errors="coerce").fillna(0.0)
    df["毛盈亏"] = pd.to_numeric(df["毛盈亏"], errors="coerce").fillna(0.0)
    df["买入金额"] = pd.to_numeric(df["买入金额"], errors="coerce").fillna(0.0)
    fee = (pd.to_numeric(df.get("买入费用"), errors="coerce").fillna(0.0)
           + pd.to_numeric(df.get("卖出费用"), errors="coerce").fillna(0.0))
    z.update({
        "n": int(len(df)), "win": int((df["净盈亏"] > 0).sum()),
        "gross": round(float(df["毛盈亏"].sum()), 2),
        "net": round(float(df["净盈亏"].sum()), 2),
        "fee": round(float(fee.sum()), 2),
        "cost": round(float(df["买入金额"].sum()), 2),
        "days": round(float(pd.to_numeric(df["持股天数"], errors="coerce").fillna(0).mean()), 1),
        "rows": df.to_dict("records"),
    })
    if len(df):
        b = df.loc[df["净盈亏"].idxmax()]
        w = df.loc[df["净盈亏"].idxmin()]
        z["best"] = (b["名称"], round(float(b["净盈亏"]), 2), round(float(b["收益率%"]), 2))
        z["worst"] = (w["名称"], round(float(w["净盈亏"]), 2), round(float(w["收益率%"]), 2))
    return z


def cum_fee():
    """历史累计交易费用"""
    if not os.path.exists(TRD):
        return 0.0
    df = pd.read_csv(TRD, encoding="utf-8-sig", dtype={"代码": str})
    if df.empty or "费用" not in df:
        return 0.0
    return round(float(pd.to_numeric(df["费用"], errors="coerce").fillna(0).sum()), 2)


# ------------------------------------------------------------------ 估值
def available(p, today):
    locked = p.get("locked_shares", p["shares"]) if p.get("buy_date") == today else 0
    return max(0, p["shares"] - locked)


def snapshot(st):
    """实时估值 → 账户全景"""
    syms = list(st["positions"])
    q = quotes.fetch(syms) if syms else {}
    # 仅在报价缺失时读取日线缓存，避免首次估值依赖全市场数据。
    lc = last_close_map() if any(not q.get(s, {}).get("price") for s in syms) else {}
    rows, mv, cost_sum = [], 0.0, 0.0
    today = dt.date.today().isoformat()

    for sym, p in st["positions"].items():
        px = q.get(sym, {}).get("price") or lc.get(sym, p["cost"])
        prev = q.get(sym, {}).get("prev_close") or px
        mv_i = px * p["shares"]
        cost_i = p["cost"] * p["shares"]
        mv += mv_i
        cost_sum += cost_i
        chg = q.get(sym, {}).get("chg", 0.0)
        rows.append({
            "sym": sym, "code": code6(sym), "name": p["name"],
            "shares": p["shares"], "avail": available(p, today),
            "cost": round(p["cost"], 3), "price": round(px, 3),
            "chg": chg, "mv": round(mv_i, 2),
            "pnl": round(mv_i - cost_i, 2),
            "pnl_pct": round((px / p["cost"] - 1) * 100, 2) if p["cost"] > 0 else 0.0,
            "day_pnl": round((px - prev) * p["shares"], 2),
            "open_date": p.get("open_date", ""),
            "weight": 0.0,
        })
    total = st["cash"] + mv
    for r in rows:
        r["weight"] = round(r["mv"] / total * 100, 2) if total > 0 else 0.0
    rows.sort(key=lambda x: -x["mv"])

    prev_mark = st.get("last_mark_total") or st["init_cash"]
    rz = realized_summary()
    floating = round(mv - cost_sum, 2)
    return {
        "cash": round(st["cash"], 2), "mv": round(mv, 2), "total": round(total, 2),
        "init_cash": st["init_cash"],
        "total_pnl": round(total - st["init_cash"], 2),
        "total_ret": round((total / st["init_cash"] - 1) * 100, 2) if st["init_cash"] else 0,
        "day_pnl": round(sum(r["day_pnl"] for r in rows), 2),
        "pos_ratio": round(mv / total * 100, 2) if total > 0 else 0.0,
        "n_pos": len(rows), "positions": rows,
        "created_at": st.get("created_at"), "updated": now_str(),
        "cost_sum": round(cost_sum, 2),
        # ---- 盈亏三分口径 ----
        "realized_net": rz["net"], "realized_n": rz["n"], "realized_win": rz["win"],
        "realized_fee": rz["fee"], "realized_days": rz["days"],
        "realized_best": rz["best"], "realized_worst": rz["worst"],
        "floating_pnl": floating,
        "floating_ret": round(floating / cost_sum * 100, 2) if cost_sum > 0 else 0.0,
        "fee_total": cum_fee(),
        "locked": [r for r in rows if r["avail"] == 0],
    }


def msg_of(res):
    """把 buy/sell 的返回统一成一行人话"""
    if isinstance(res, str):
        return res
    if res.get("blocked"):
        if res.get("gate"):
            return res.get("reason", "当前不可成交")
        return f"{res.get('reason','卖出失败')}（占用市值 {res.get('value',0):,.0f}）"
    s = (f"卖出 {res['name']}({res['code']}) {res['shares']}股 @{res['price']:.2f}"
         f"  实现盈亏 {res['net']:+,.2f} ({res['ret_pct']:+.2f}%)  费用 {res['fee']:.2f}")
    if res.get("closing"):
        s += "  【已清仓】"
    if res.get("note"):
        s += "  " + res["note"]
    return s


def mark(st, force=False):
    snap = snapshot(st)
    st["last_mark_total"] = snap["total"]
    st["last_mark"] = snap["updated"]
    save(st)
    # 同一快照 45 秒内不重复写净值行（rebalance 与 show 会各调一次）
    if not force and os.path.exists(NAVF):
        try:
            last = pd.read_csv(NAVF, encoding="utf-8-sig", dtype=str).tail(1)
            if len(last):
                t0 = dt.datetime.strptime(str(last.iloc[0, 0]).strip(), "%Y-%m-%d %H:%M:%S")
                same = abs(float(last.iloc[0, 1]) - snap["total"]) < 0.01
                if same and abs((dt.datetime.now() - t0).total_seconds()) < 45:
                    return snap
        except Exception:
            pass
    new = not os.path.exists(NAVF)
    with open(NAVF, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["时间", "总资产", "现金", "持仓市值", "总收益率%", "当日盈亏", "仓位%", "持仓数"])
        w.writerow([snap["updated"], snap["total"], snap["cash"], snap["mv"],
                    snap["total_ret"], snap["day_pnl"], snap["pos_ratio"], snap["n_pos"]])
    return snap


# ------------------------------------------------------------------ 交易
def _pxq(sym, fallback=None):
    """行情快照 → (px, name, q)。q 为原始 dict（含 halted/chg/date/time）。

    【V1.0 · F5】停牌时不再静默顶昨收：q['halted']=True 由调用方拦截成交；
    这里仍然返回昨收价只用于**估值**路径（snapshot），成交路径必须先过守卫。
    """
    q = quotes.fetch([sym]).get(sym)
    if q and q.get("price", 0) > 0:
        return q["price"], q.get("name", ""), q
    lc = last_close_map()
    if sym in lc:
        return float(lc[sym]), "", (q or {"halted": True, "sym": sym, "price": 0})
    if fallback:
        return float(fallback), "", (q or {"sym": sym})
    raise RuntimeError(f"拿不到 {sym} 的成交价")


def _px(sym, fallback=None):
    px, nm, _q = _pxq(sym, fallback)
    return px, nm


def _order_id(st, sym, side, shares, sig_date):
    """F3 幂等订单号：信号日期+标的+方向+数量 唯一确定一笔模拟订单。"""
    return f"{sig_date}|{code6(sym)}|{side}|{int(shares)}"


def _register_order(st, oid):
    """登记订单号；已存在返回 False（重复执行不得二次成交）。"""
    ids = st.setdefault("order_ids", [])
    if oid in ids:
        return False
    ids.append(oid)
    return True


def buy(st, sym, shares, reason="手动买入", price=None, force=False, now=None,
        sig_date=None):
    sym = quotes._norm(sym)
    shares = int(shares // 100 * 100)
    if shares <= 0:
        return False, "股数必须是 100 的整数倍"
    ok_win, why = trade_window_state(now)
    if not ok_win and not force:
        return False, {"blocked": True, "gate": True, "code": code6(sym),
                       "name": st["positions"].get(sym, {}).get("name", sym),
                       "shares": 0, "value": 0.0, "reason": why}
    if force and not ok_win and FORCE_TAG not in reason:
        reason = reason + FORCE_TAG
    px, nm, q = _pxq(sym, price)
    # F4/F5 停牌与涨跌停守卫（force 只放行"窗口闸门"，不放行这两类不可成交）
    ok_g, why_g = _tradable_guard(sym, "buy", q, now)
    if not ok_g:
        log_event("WARN", "buy_blocked", f"{code6(sym)} {shares}股 {why_g}")
        return False, {"blocked": True, "gate": True, "code": code6(sym),
                       "name": st["positions"].get(sym, {}).get("name", sym),
                       "shares": 0, "value": 0.0, "reason": why_g}
    oid = _order_id(st, sym, "buy", shares, sig_date or str(dt.date.today()))
    if oid not in st.get("order_ids", []):
        # Apply the same limits to manual orders, repeated buys and automated fills.
        held = st["positions"]
        marks = quotes.fetch(list(held)) if held else {}
        values = {}
        for key, pos in held.items():
            mark = px if key == sym else marks.get(key, {}).get("price")
            if not mark or not math.isfinite(mark) or mark <= 0:
                return False, "持仓缺少有效估值，暂停加仓"
            values[key] = pos["shares"] * mark
        nav = st["cash"] + sum(values.values()) - fee_of(px*shares, "buy")
        strategy = _v1_cfg()["strategy"]
        sector = industry_of(sym)
        used = sum(v for key,v in values.items() if industry_of(key)==sector)
        if (not math.isfinite(px) or px <= 0 or
                values.get(sym, 0) + shares*px > nav * strategy["max_pos_weight"] + 1e-6 or
                used + shares*px > nav * strategy["industry_cap"] + 1e-6):
            return False, "价格异常或超过单股、行业额度"
    if not _register_order(st, oid):
        return False, {"blocked": True, "dup": True, "code": code6(sym),
                       "name": st["positions"].get(sym, {}).get("name", sym),
                       "shares": 0, "value": 0.0,
                       "reason": f"重复订单已跳过（{oid}）"}
    amt = px * shares
    fee = fee_of(amt, "buy")
    if amt + fee > st["cash"]:
        st["order_ids"].remove(oid)
        return False, f"现金不足：需 {amt+fee:,.0f}，可用 {st['cash']:,.0f}"
    st["cash"] -= (amt + fee)
    p = st["positions"].get(sym)
    if p:
        tot_cost = p["cost"] * p["shares"] + amt + fee
        today = dt.date.today().isoformat()
        p["locked_shares"] = p["shares"] - available(p, today) + shares
        p["buy_date"] = today
        p["shares"] += shares
        p["cost"] = tot_cost / p["shares"]
        p["buy_fee"] = round(p.get("buy_fee", 0.0) + fee, 2)
    else:
        st["positions"][sym] = {"name": nm or sym, "shares": shares,
                                "cost": (amt + fee) / shares,
                                "buy_fee": round(fee, 2),
                                "open_date": dt.date.today().isoformat(),
                                "buy_date": dt.date.today().isoformat()}
    save(st)
    log_trade({"时间": now_str(), "订单号": oid, "代码": code6(sym), "名称": nm,
               "方向": "买入", "股数": shares, "价格": round(px, 3),
               "金额": round(amt, 2), "费用": fee, "原因": reason})
    return True, f"买入 {nm} {shares}股 @{px:.2f}，费用 {fee:.2f}"


def sell(st, sym, shares, reason="手动卖出", force=False, now=None, sig_date=None):
    sym = quotes._norm(sym)
    p = st["positions"].get(sym)
    if not p:
        return False, "没有这只票的持仓"
    today = dt.date.today().isoformat()
    avail = available(p, today)
    orig = int(shares)
    shares = int(min(shares, avail) // 100 * 100) if shares < avail else int(avail)
    if shares <= 0:
        return False, {"code": code6(sym), "name": p["name"], "shares": 0,
                       "reason": f"T+1：{p['name']}({code6(sym)}) 今日买入，明日才能卖",
                       "blocked": True, "value": round(p["shares"] * p["cost"], 2)}
    # 交易窗口闸门（T+1 判定之后，语义上先报更贴切的约束）
    ok_win, why = trade_window_state(now)
    if not ok_win and not force:
        return False, {"blocked": True, "gate": True, "code": code6(sym),
                       "name": p["name"], "shares": 0,
                       "value": round(p["shares"] * (p["cost"] or 0), 2), "reason": why}
    if force and not ok_win and FORCE_TAG not in reason:
        reason = reason + FORCE_TAG
    px, nm, q = _pxq(sym)
    # F4/F5 停牌与跌停守卫（force 只放行"窗口闸门"）
    ok_g, why_g = _tradable_guard(sym, "sell", q, now)
    if not ok_g:
        log_event("WARN", "sell_blocked", f"{code6(sym)} {shares}股 {why_g}")
        return False, {"blocked": True, "gate": True, "code": code6(sym),
                       "name": p["name"], "shares": 0,
                       "value": round(p["shares"] * (p["cost"] or 0), 2),
                       "reason": why_g}
    oid = _order_id(st, sym, "sell", shares, sig_date or today)
    if not _register_order(st, oid):
        return False, {"blocked": True, "dup": True, "code": code6(sym),
                       "name": p["name"], "shares": 0,
                       "value": round(p["shares"] * (p["cost"] or 0), 2),
                       "reason": f"重复订单已跳过（{oid}）"}
    amt = px * shares
    fee = fee_of(amt, "sell")
    st["cash"] += (amt - fee)

    # ---- 实现盈亏（买入成本已含买入佣金，卖出端再扣佣金+印花税）----
    unit_cost = p["cost"]
    shares_before = p["shares"]
    cost_amt = unit_cost * shares
    buy_fee_alloc = round((p.get("buy_fee", 0.0) or 0.0) * shares / shares_before, 2) \
        if shares_before > 0 else 0.0
    open_date = p.get("open_date") or today
    try:
        days = (dt.date.fromisoformat(today) - dt.date.fromisoformat(open_date)).days
    except Exception:
        days = 0
    gross = amt - cost_amt
    net = gross - fee
    ret_pct = net / cost_amt * 100 if cost_amt > 0 else 0.0

    p["shares"] -= shares
    closing = p["shares"] <= 0
    if closing:
        st["positions"].pop(sym, None)
    else:
        p["buy_fee"] = round(max(0.0, (p.get("buy_fee", 0.0) or 0.0) - buy_fee_alloc), 2)
    save(st)
    nmv = p["name"] if p else nm
    log_trade({"时间": now_str(), "订单号": oid, "代码": code6(sym), "名称": nmv,
               "方向": "卖出", "股数": shares, "价格": round(px, 3),
               "金额": round(amt, 2), "费用": fee, "原因": reason,
               "持仓成本价": round(unit_cost, 3),
               "实现盈亏": round(net, 2), "实现盈亏%": round(ret_pct, 2),
               "持股天数": days})
    if closing:
        log_close({"平仓时间": now_str(), "代码": code6(sym), "名称": nmv,
                   "股数": shares, "建仓时间": open_date,
                   "买入均价": round(unit_cost, 3), "卖出均价": round(px, 3),
                   "买入金额": round(cost_amt, 2), "卖出金额": round(amt, 2),
                   "买入费用": buy_fee_alloc, "卖出费用": fee,
                   "毛盈亏": round(gross, 2), "净盈亏": round(net, 2),
                   "收益率%": round(ret_pct, 2), "持股天数": days, "平仓原因": reason})
    info = {"code": code6(sym), "name": nmv, "shares": shares, "price": round(px, 3),
            "amount": round(amt, 2), "fee": fee, "unit_cost": round(unit_cost, 3),
            "gross": round(gross, 2), "net": round(net, 2),
            "ret_pct": round(ret_pct, 2), "days": days, "closing": closing,
            "blocked": False}
    if shares < orig:
        info["note"] = f"委托{orig}股，受T+1限制只成交{shares}股"
    return True, info


# ------------------------------------------------------------------ 调仓
def market_position():
    """读本地数据算大盘状态 → 目标仓位（与回测同一套规则，不另立一套）"""
    import yaml
    import numpy as np
    import backtest2 as BT2
    cfg = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))
    d = pd.read_pickle(os.path.join(DATA, "daily.pkl"))
    close = d.pivot(index="date", columns="code", values="close").astype("float32").sort_index()
    pos, diag = BT2.market_state(close, cfg)
    last = diag.iloc[-1]
    return float(pos.iloc[-1]), {
        "votes": int(last["votes"]), "pos": float(last["pos"]),
        "vol": float(last["vol"]), "vol_thr": float(last["vol_thr"]),
        "ew": float(last["ew"]), "ma_f": float(last["ma_f"]),
    }


def _picks_stale_msg(pk):
    """
    清单是否比数据还旧：picks.csv 的生成日期 < daily.pkl 的数据截止日
    → 说明数据更新过但没重跑选股，这份清单是过期信号。
    判据不依赖交易日历（周末场景天然正确）。返回 None 表示没问题。
    """
    try:
        mp = os.path.join(DATA, "meta.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                meta = json.load(f)
            data_end = meta.get("last_date")
        else:
            data_end = str(pd.read_pickle(os.path.join(DATA, "daily.pkl"))["date"]
                           .max().date())
        if not data_end:
            return None
        de = dt.date.fromisoformat(str(data_end)[:10])
        built_at = None
        sp = os.path.join(OUT, "summary.json")
        if os.path.exists(sp):
            try:
                with open(sp, encoding="utf-8") as f:
                    built_at = (json.load(f) or {}).get("built_at")
            except Exception:
                built_at = None
        if built_at:
            bd = dt.date.fromisoformat(str(built_at)[:10])
        else:
            bd = dt.date.fromtimestamp(os.path.getmtime(pk))
        if bd < de:
            return (f"清单已过期：picks.csv 生成于 {bd}，但数据已更新到 {de}。"
                    f"请先跑一次选股（启动.bat → 1）再调仓")
    except Exception:
        return None
    return None


def signal_due(previous, signal, dates, step):
    return not previous or len({d for d in dates if previous < d <= signal}) >= step


def rebalance(st, top_n=None, position=None, reason="按清单调仓", force=False, now=None,
              sig_date=None):
    pk = os.path.join(OUT, "picks.csv")
    if not os.path.exists(pk):
        return False, "没有 picks.csv，先在启动器里跑一次选股"

    # ---- 闸门 1：交易窗口 ----
    ok_win, why = trade_window_state(now)
    if not ok_win and not force:
        return False, why + "（本次未产生任何成交）"

    # ---- 闸门 2：清单不能比数据旧（否则拿过期信号下单）----
    stale_msg = _picks_stale_msg(pk)
    if stale_msg:
        return False, stale_msg + "（本次未产生任何成交）"

    # ---- 闸门 3（V1.0 新增）：行情时间戳过期 → 安全暂停，不产生新订单 ----
    ok_q, why_q = quotes.freshness_check()
    if not ok_q:
        log_event("ERROR", "quote_stale", why_q)
        return False, why_q + "（F6：行情过期，进入安全暂停，未产生任何成交）"

    df = pd.read_csv(pk, dtype={"代码": str})
    if top_n:
        df = df.head(int(top_n))
    if force and not ok_win:
        reason = reason + FORCE_TAG
    targets = [(quotes._norm(str(r["代码"]).zfill(6)), float(r["综合分"]))
               for _, r in df.iterrows()]
    # 正常模式下由清单元数据决定信号日，避免复制文件改变订单号。
    if GATE_ENABLED:
        try:
            with open(os.path.join(OUT, "summary.json"), encoding="utf-8") as f:
                sig_date = json.load(f)["signal_date"]
            with open(os.path.join(DATA, "meta.json"), encoding="utf-8") as f:
                meta = json.load(f)
            if (meta.get("last_date") != sig_date or not meta.get("fresh")
                    or sig_date >= (now or dt.datetime.now()).date().isoformat()):
                return False, "信号或行情日期不符合次日执行条件"
            previous = st.get("rebalance_at")
            if previous:
                dates = pd.read_pickle(os.path.join(DATA, "daily.pkl"))["date"].drop_duplicates()
                days = pd.to_datetime(dates).dt.strftime("%Y-%m-%d")
                if not signal_due(previous, sig_date, days, _v1_cfg()["backtest"]["rebalance_days"]):
                    return True, "未到调仓周期，保留原持仓"
        except (OSError, KeyError, ValueError, TypeError) as e:
            return False, f"无法确认信号日期或调仓周期：{e}"
    elif sig_date is None:
        sig_date = dt.date.fromtimestamp(os.path.getmtime(pk)).isoformat()

    if position is None:
        position, _ = market_position()
    position = max(0.0, min(1.0, float(position)))

    snap0 = snapshot(st)
    equity = snap0["total"]
    # 【F8 · V1.0】目标权重走组合层约束：单票 ≤ max_pos_weight（config，0.05）、
    #   行业 ≤ industry_cap（0.20），剩余额度保留现金。

    cfg = _v1_cfg()
    scfg = cfg.get("strategy", {}) or {}
    cap = float(scfg.get("max_pos_weight", 0.05))
    ind_cap = float(scfg.get("industry_cap", 0.20))
    w0 = {s: min(cap, position / max(len(targets), 1)) for s, _ in targets}
    ind_map = {s: industry_of(s) for s, _ in targets}
    # 迭代 cap + 按比例再分配；status=INFEASIBLE/NOT_CONVERGED 时差额记现金残余
    if not targets or len(w0) != len(targets):
        return False, "清单为空或代码重复"
    w = RW.capped_allocation(w0, ind_map, position, cap, ind_cap).to_dict()
    st["last_constraint_diag"] = {"cash_residual": max(0, position - sum(w.values())),
                                  "allocated": sum(w.values())}

    px_map = {}
    for s, _ in targets:
        try:
            px_map[s] = _px(s)[0]
        except Exception:
            px_map[s] = None
    for s, p in st["positions"].items():
        px_map.setdefault(s, next(r["price"] for r in snap0["positions"] if r["sym"] == s))

    def mv_of(sym):
        p = st["positions"].get(sym)
        return (px_map.get(sym) or p["cost"]) * p["shares"] if p else 0.0

    sold_rows, blocked, bought_rows, failed = [], [], [], []

    # ---- 1) 卖出清单外的 ----
    for sym in list(st["positions"]):
        if sym not in w:
            ok, res = sell(st, sym, st["positions"][sym]["shares"],
                           reason=reason + "：移出清单", force=force, now=now,
                           sig_date=sig_date)
            (sold_rows if ok else blocked).append(res)

    # ---- 2) 清单内超权重部分减仓 ----
    for sym in list(st["positions"]):
        if sym not in w:
            continue
        px = px_map.get(sym)
        if not px:
            continue
        tgt = equity * w[sym]
        cur = mv_of(sym)
        if cur - tgt > px * 100 * 0.6:
            sh = int((cur - tgt) / px // 100 * 100)
            if sh > 0:
                ok, res = sell(st, sym, sh, reason=reason + "：降权重", force=force,
                               now=now, sig_date=sig_date)
                (sold_rows if ok else blocked).append(res)

    # ---- 3) 买入预算：必须先扣掉"该卖没卖掉"占用掉的仓位 ----
    keep_mv = sum(mv_of(s) for s in st["positions"])
    budget = max(0.0, equity * position - keep_mv)
    budget = min(budget, max(0.0, st["cash"] * 0.995))

    plan = {}
    for s, _ in targets:
        px = px_map.get(s)
        if not px:
            failed.append(f"{s} 缺报价")
            continue
        tgt = equity * w[s]
        cur = (st["positions"].get(s, {}) or {}).get("shares", 0) * px
        if tgt - cur > px * 100 * 0.6:
            plan[s] = (px, int((tgt - cur) / px // 100 * 100))
    need = sum(px * sh for px, sh in plan.values())
    scale = min(1.0, budget / need) if need > 0 else 0.0

    for s, (px, sh) in plan.items():
        # Retained holdings (including T+1 locks) consume industry headroom.
        used = sum(mv_of(k) for k in st["positions"] if industry_of(k) == ind_map[s])
        # Reserve estimated commissions before rounding to round lots.
        net = st["cash"] + sum(mv_of(k) for k in st["positions"]) - fee_of(sh*px, "buy")
        room = max(0, min(net * ind_cap - used, net * cap - mv_of(s)))
        sh = int(min(sh * scale, room / px) // 100 * 100)
        if sh > 0:
            ok, res = buy(st, s, sh, reason=reason, force=force, now=now,
                          sig_date=sig_date)
            (bought_rows if ok else failed).append(res if ok else str(res))

    if scale < 0.999 and need > 0:
        failed.append(f"资金/仓位不足：计划买入 {need:,.0f}，实际只批 {need*scale:,.0f}"
                      f"（可用现金 {st['cash']:,.0f}，保留持仓占用 {keep_mv:,.0f}，"
                      f"目标仓位上限 {equity*position:,.0f}）")

    mark(st)
    detail = {"time": now_str(), "position": position, "equity": round(equity, 2),
              "sold": sold_rows, "blocked": blocked, "bought": bought_rows,
              "failed": failed, "keep_mv": round(keep_mv, 2),
              "target_mv": round(equity * position, 2), "scale": round(scale, 3)}
    st["last_rebalance"] = detail
    if sold_rows or bought_rows or (not (failed or blocked) and all(px_map.get(s) for s in w)):
        st["rebalance_at"] = sig_date
    save(st)

    realized = sum(r["net"] for r in sold_rows)
    msg = (f"调仓完成：目标仓位 {position*100:.0f}%，卖出 {len(sold_rows)} 笔"
           f"（实现盈亏 {realized:+,.2f}）/ 买入 {len(bought_rows)} 笔")
    if blocked:
        lock_val = sum(b.get("value", 0) for b in blocked)
        failed_val = sum(b.get("value", 0) for b in failed if isinstance(b, dict))
        msg += (f"。⚠ {len(blocked)} 只没能卖出（占用市值 {lock_val:,.0f}）："
                + "、".join(f"{b.get('name','')}{b.get('code','')}" for b in blocked[:6])
                + ("…" if len(blocked) > 6 else ""))
    if failed:
        msg += f"。另有 {len(failed)} 项未完成"
    return bool(sold_rows or bought_rows or not (failed or blocked)), msg


# ------------------------------------------------------------------ CLI
def show(st=None):
    st = st or init_account()
    s = snapshot(st)
    mark(st)
    print(f"\n  模拟账户  建仓于 {s.get('created_at','-')}   初始 {s['init_cash']:,.0f}")
    print(f"  总资产 {s['total']:,.0f}  =  现金 {s['cash']:,.0f}  +  持仓市值 {s['mv']:,.0f}"
          f"   仓位 {s['pos_ratio']}%   持仓 {s['n_pos']} 只")
    print(f"  当日盈亏 {s['day_pnl']:+,.0f}")
    print("\n  ── 盈亏三分口径 ──────────────────────────────")
    print(f"  ① 已实现（已落袋）   {s['realized_net']:+12,.2f}   "
          f"平仓 {s['realized_n']} 笔 / 胜 {s['realized_win']} 笔"
          f"  平均持股 {s['realized_days']} 天")
    print(f"  ② 浮动（未落袋）     {s['floating_pnl']:+12,.2f}   "
          f"持仓成本 {s['cost_sum']:,.0f} → 市值 {s['mv']:,.0f}（{s['floating_ret']:+.2f}%）")
    print(f"  ③ 累计交易费用       {-s['fee_total']:+12,.2f}（佣金+印花税，含上述①②）")
    print(f"  ── 合计总盈亏         {s['total_pnl']:+12,.2f}   总收益率 {s['total_ret']:+.2f}%")
    if s["realized_n"]:
        b, w = s["realized_best"], s["realized_worst"]
        print(f"     最赚：{b[0]} {b[1]:+,.0f} ({b[2]:+.2f}%)     最亏：{w[0]} {w[1]:+,.0f} ({w[2]:+.2f}%)")

    if s["locked"]:
        print(f"\n  ⚠ T+1 锁定（今日买入、明日才能卖）{len(s['locked'])} 只："
              + "、".join(r["name"] for r in s["locked"]))

    if s["positions"]:
        print(f"\n  {'代码':<8}{'名称':<10}{'股数':>7}{'成本':>9}{'现价':>9}"
              f"{'当日%':>8}{'浮动盈亏':>11}{'盈亏%':>9}{'市值':>12}")
        print("  " + "─" * 84)
        for r in s["positions"]:
            print(f"  {r['code']:<8}{r['name']:<10}{r['shares']:>7}{r['cost']:>9.2f}"
                  f"{r['price']:>9.2f}{r['chg']:>8.2f}{r['pnl']:>+11,.0f}"
                  f"{r['pnl_pct']:>+9.2f}{r['mv']:>12,.0f}")
    print()


def show_closed(top=0):
    if not os.path.exists(CLOSED):
        print("\n  还没有任何清仓记录（只有把股票卖到 0 股才算一笔平仓）\n")
        return
    df = pd.read_csv(CLOSED, encoding="utf-8-sig", dtype={"代码": str})
    if df.empty:
        print("\n  还没有任何清仓记录\n")
        return
    if top:
        df = df.tail(int(top))
    print(f"\n  已清仓记录 {len(df)} 笔   "
          f"合计净盈亏 {pd.to_numeric(df['净盈亏'],errors='coerce').sum():+,.2f}   "
          f"胜率 {(pd.to_numeric(df['净盈亏'],errors='coerce')>0).mean()*100:.1f}%")
    print(f"\n  {'平仓时间':<20}{'代码':<8}{'名称':<10}{'股数':>7}{'买价':>9}{'卖价':>9}"
          f"{'净盈亏':>11}{'收益%':>9}{'天数':>6}{'原因'}")
    print("  " + "─" * 108)
    for _, r in df.iterrows():
        print(f"  {str(r['平仓时间']):<20}{r['代码']:<8}{str(r['名称']):<10}{int(r['股数']):>7}"
              f"{float(r['买入均价']):>9.2f}{float(r['卖出均价']):>9.2f}"
              f"{float(r['净盈亏']):>+11,.0f}{float(r['收益率%']):>+9.2f}"
              f"{int(r['持股天数']):>6}  {r['平仓原因']}")
    print()


def _backfill_buy_fee():
    """旧持仓没有 buy_fee 字段 → 从 trades.csv 按代码汇总回填"""
    st = load()
    if not st or not os.path.exists(TRD):
        return 0
    _migrate_trades()
    df = pd.read_csv(TRD, encoding="utf-8-sig", dtype={"代码": str})
    if df.empty:
        return 0
    buy = df[df["方向"] == "买入"].groupby("代码")["费用"].sum().to_dict()
    n = 0
    for sym, p in st["positions"].items():
        if "buy_fee" not in p:
            p["buy_fee"] = round(float(buy.get(code6(sym), 0.0)), 2)
            n += 1
    if n:
        save(st)
    return n


def preview(top_n=None, position=None):
    """预演调仓：只算不动账，先看清楚会卖谁、赚赔多少、仓位怎么变"""
    st = load() or init_account()
    pk = os.path.join(OUT, "picks.csv")
    if not os.path.exists(pk):
        print("  没有 picks.csv")
        return
    df = pd.read_csv(pk, dtype={"代码": str})
    if top_n:
        df = df.head(int(top_n))
    targets = {quotes._norm(str(c).zfill(6)) for c in df["代码"]}
    if position is None:
        try:
            position, _ = market_position()
        except Exception:
            position = st.get("last_rebalance", {}).get("position", 0.6)
    s = snapshot(st)
    held = {r["sym"]: r for r in s["positions"]}
    today = dt.date.today().isoformat()


    sells, buys, hold = [], [], []
    for r in s["positions"]:
        if r["sym"] not in targets:
            locked = not r["avail"]
            fee = fee_of(r["price"] * r["shares"], "sell")
            est = (r["price"] - r["cost"]) * r["shares"] - fee
            sells.append({**r, "fee": fee, "est": round(est, 2),
                          "est_pct": round(est / (r["cost"] * r["shares"]) * 100, 2)
                          if r["cost"] > 0 else 0.0,
                          "days": (dt.date.fromisoformat(today)
                                   - dt.date.fromisoformat(st["positions"][r["sym"]].get("open_date", today))).days,
                          "locked": locked})
        else:
            hold.append(r)
    for sym in targets:
        if sym not in held:
            buys.append(sym)

    print(f"\n  调仓预演（不动账）  清单 {len(targets)} 只 / 现持仓 {len(held)} 只"
          f"  目标仓位 {position*100:.0f}%")
    ok_win, why = trade_window_state()
    if not ok_win:
        print(f"\n  ⛔ 现在不能真的成交：{why}")
        print(f"     ↓ 以下为「若在盘中执行」的估算，正式调仓会被拦截")
    if sells:
        tot_lock = sum(x["mv"] for x in sells if x["locked"])
        tot_free = sum(x["est"] for x in sells if not x["locked"])
        print(f"\n  【拟卖出】{len(sells)} 只，预计实现盈亏 {sum(x['est'] for x in sells):+,.2f}"
              f"  手续费 {sum(x['fee'] for x in sells):,.2f}")
        if tot_lock:
            print(f"    ⚠ 其中 {sum(1 for x in sells if x['locked'])} 只今日买入、T+1 锁死"
                  f"（市值 {tot_lock:,.0f}），本次实际卖不掉")
            print(f"    → 真正能成交的实现盈亏约为 {tot_free:+,.2f}")
        print(f"\n    {'代码':<8}{'名称':<10}{'股数':>7}{'成本':>9}{'现价':>9}"
              f"{'预计盈亏':>11}{'盈亏%':>9}{'天数':>6}  状态")
        print("    " + "─" * 74)
        for x in sells:
            print(f"    {x['code']:<8}{x['name']:<10}{x['shares']:>7}{x['cost']:>9.2f}"
                  f"{x['price']:>9.2f}{x['est']:>+11,.0f}{x['est_pct']:>+9.2f}"
                  f"{x['days']:>6}  {'T+1锁死' if x['locked'] else '可卖'}")
    if buys:
        print(f"\n  【拟买入】{len(buys)} 只：" + "、".join(code6(b) for b in buys))
    keep_mv = sum(x["mv"] for x in hold)
    equity = s["total"]
    print(f"\n  保留 {len(hold)} 只（市值 {keep_mv:,.0f}）  总资产 {equity:,.0f}"
          f"  目标持仓上限 {equity*position:,.0f}")
    room = equity * position - keep_mv
    print(f"  卖出后可用于新买入的资金 ≈ {max(0.0, room):,.0f}"
          f"{'  （空间不足，会被限购）' if room < 0 else ''}")
    print()


def show_trades(top=0):
    if not os.path.exists(TRD):
        print("\n  还没有任何交易\n")
        return
    _migrate_trades()
    df = pd.read_csv(TRD, encoding="utf-8-sig", dtype={"代码": str})
    if top:
        df = df.tail(int(top))
    print(f"\n  成交流水 {len(df)} 条  累计费用 {cum_fee():,.2f}")
    print(f"\n  {'时间':<20}{'代码':<8}{'名称':<10}{'方向':<6}{'股数':>7}{'价格':>9}"
          f"{'金额':>11}{'费用':>8}{'实现盈亏':>11}{'收益%':>9}{'原因'}")
    print("  " + "─" * 116)
    for _, r in df.iterrows():
        pnl = pd.to_numeric(r.get("实现盈亏"), errors="coerce")
        pct = pd.to_numeric(r.get("实现盈亏%"), errors="coerce")
        print(f"  {str(r['时间']):<20}{r['代码']:<8}{str(r['名称']):<10}{str(r['方向']):<6}"
              f"{int(r['股数']):>7}{float(r['价格']):>9.2f}{float(r['金额']):>11,.0f}"
              f"{float(r['费用']):>8.2f}"
              f"{'' if pd.isna(pnl) else f'{pnl:>+11,.0f}':>11}"
              f"{'' if pd.isna(pct) else f'{pct:>+9.2f}':>9}  {r['原因']}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="status")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--cash", type=float, default=1_000_000)
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--pos", type=float, default=None)
    ap.add_argument("--force", action="store_true",
                    help="忽略交易窗口闸门，按当前价（收盘价）强制记账")
    a = ap.parse_args()
    c = a.cmd.lower()

    if c == "init":
        init_account(a.cash, reset=True)
        print(f"  账户已重置，初始资金 {a.cash:,.0f}")
    elif c == "status":
        show()
    elif c == "mark":
        s = mark(init_account())
        print(f"  已记净值 {s['total']:,.0f}，总收益 {s['total_ret']:+.2f}%")
    elif c == "rebalance":
        st = init_account()
        ok, msg = rebalance(st, top_n=a.top or None, position=a.pos, force=a.force)
        print(("  " if ok else "  ✗ ") + msg)
        if ok:
            show(st)
    elif c == "closed":
        show_closed(int(a.args[0]) if a.args else 0)
    elif c in ("trades", "flow"):
        show_trades(int(a.args[0]) if a.args else 0)
    elif c == "preview":
        _backfill_buy_fee()
        preview(top_n=a.top or None, position=a.pos)
    elif c == "report":
        show()
        show_closed()
    elif c in ("buy", "sell"):
        st = init_account()
        if len(a.args) < 2:
            print("  用法：buy 600519 200")
            return
        fn = buy if c == "buy" else sell
        ok, res = fn(st, a.args[0], int(a.args[1]), force=a.force)
        print(("  " if ok else "  ✗ ") + msg_of(res))
        if ok:
            show(st)
    else:
        print("  可用命令：init | status | preview | rebalance | buy | sell | mark | closed | trades | report")


if __name__ == "__main__":
    main()
