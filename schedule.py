# -*- coding: utf-8 -*-
"""
AlphaForge | 操作日程引擎
------------------------------------------------------------
回答三个问题：今天是不是交易日？现在处于哪个阶段？下一步该干什么？

设计原则：
  1. 交易日判断用"实时行情返回的日期"，不用硬编码节假日表（节假日每年变，会错）
  2. 只给"该动手"的时点，不给噪音——一天最多 4 个提醒点
  3. 状态持久化到 output/.agenda.json，避免重复提醒
"""
import os, json, datetime as dt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output")
STATE = os.path.join(OUT, ".agenda.json")

_td_cache = {"t": 0, "v": None, "d": None}


# ------------------------------------------------------------------ 交易日判断
def trading_today(force=False):
    """
    返回 (是否交易日, 行情日期字符串, 说明)
    判断逻辑（按可靠性排序）：
      A. 周末 → 一定休市
      B. 拉一次实时行情，返回的日期 == 今天 → 今天在交易
      C. 行情日期 != 今天：
         - 开盘前(<09:15) 且是工作日 → 大概率交易日，按"待开盘"处理
         - 已过开盘时间 → 今天休市（节假日）
    """
    now = dt.datetime.now()
    if not force and _td_cache["t"] and (now - dt.datetime.fromtimestamp(_td_cache["t"])).total_seconds() < 300:
        return _td_cache["v"]

    if now.weekday() >= 5:
        r = (False, None, "周末休市")
        _td_cache.update(t=now.timestamp(), v=r, d=now.date())
        return r

    qdate = None
    try:
        import quotes
        q = quotes.fetch(["600519"])
        for v in (q or {}).values():
            qdate = v.get("date")
            break
    except Exception:
        pass

    today = now.strftime("%Y-%m-%d")
    if qdate and str(qdate) == today:
        r = (True, qdate, "实时行情已更新到今日")
    elif now.hour * 100 + now.minute < 915:
        r = (True, qdate, "开盘前，按交易日处理")
    else:
        r = (False, qdate, f"行情仍停留在 {qdate}，今日休市")
    _td_cache.update(t=now.timestamp(), v=r, d=now.date())
    return r


# ------------------------------------------------------------------ 阶段定义
# (起始分钟, 结束分钟, 阶段名, 该阶段该做的事 / 空串表示不用动手)
PHASES = [
    (0, 915, "休市", ""),
    (915, 930, "集合竞价", "看昨日清单，决定今日挂单，不要临时换票"),
    (930, 1130, "早盘", "只看告警区，跌破止损线才动手；不要盘中重算因子"),
    (1130, 1300, "午休", "可复盘，但不下单"),
    (1300, 1430, "午后", "关注大盘状态卡，仓位偏离建议 25 个点时调整"),
    (1430, 1500, "尾盘", "最后决策窗口：加仓/减仓在 14:50 前完成"),
    (1500, 1505, "收盘", "等数据落定"),
    (1505, 1540, "收盘作业", "跑 更新数据+重算选股（启动.bat → 1）。15:05 上游可能还没发当日K线，"
                             "跑完看新鲜度提示，PENDING 就 16:00 后重跑"),
    (1540, 2359, "盘后", "清单已出。明早 09:30–15:00 执行（启动.bat → 7）；现在只可 preview 预演"),
]


def phase_of(now=None):
    n = now or dt.datetime.now()
    hm = n.hour * 100 + n.minute
    for lo, hi, name, todo in PHASES:
        if lo <= hm <= hi:
            return name, todo
    return "休市", ""


# 一天中真正需要打断你的时点（提醒点）
# 注意：收盘后不再提示"调仓"——收盘价无法成交，调仓只在次日盘中做
REMIND_POINTS = [
    (920, "开盘前 10 分钟", "按昨日收盘后生成的清单挂单。这是唯一的合法执行窗口（09:30–15:00）。"),
    (1445, "尾盘 15 分钟", "最后决策窗口：要加仓/减仓现在做，别拖到收盘。"),
    (1505, "收盘作业", "跑 启动.bat → 1 更新数据+选股。若提示上游未发布（PENDING），16:00 后再跑一次。"),
]


# ------------------------------------------------------------------ 今日任务完成度
def _built_info():
    """
    (选股产出时间, 数据截止日期)
    data_end 三级兜底，兼容旧版 summary.json：
      顶层 data_end/dataEnd（新版 run_all 会写）
      → meta.last_date（fetch 写的）
      → universe.end（老结构）
    """
    try:
        s = json.load(open(os.path.join(OUT, "summary.json"), encoding="utf-8"))
    except Exception:
        return None, None
    meta = s.get("meta") or {}
    d_end = (s.get("data_end") or s.get("dataEnd")
             or meta.get("last_date")
             or (s.get("universe") or {}).get("end"))
    return s.get("built_at"), d_end


def picks_fresh(now=None, quote_date=None):
    """
    今日选股清单是否已更新。
    两条都要满足：
      1. built_at 是今天且 >= 15:00（收盘前产出的不是终版）
      2. 数据截止日 == 市场最新交易日（否则是「用昨天数据选出来的清单」）

    第 2 条是本次新增：原来只看时钟，哪怕 fetch.py 没跑、daily.pkl 还停在
    T-1，只要 15:00 后跑过一次 run_all 就算「新鲜」，会让人拿过期信号下单。
    """
    n = now or dt.datetime.now()
    built, d_end = _built_info()
    if not built:
        return False
    try:
        b = dt.datetime.strptime(str(built)[:16], "%Y-%m-%d %H:%M")
    except Exception:
        return False
    if b.date() != n.date():
        return False
    if b.hour * 100 + b.minute < 1500:
        return False
    if d_end:                                  # 有 data_end 才校验，否则退化为原行为
        qd = quote_date
        if qd is None:
            try:
                qd = trading_today()[1]
            except Exception:
                qd = None
        if qd and str(d_end)[:10] != str(qd)[:10]:
            return False
    return True


def agenda(now=None):
    """给面板用的完整日程状态"""
    n = now or dt.datetime.now()
    is_td, qdate, why = trading_today()
    phase, todo = phase_of(n)
    built, dEnd = _built_info()
    fresh = picks_fresh(n, qdate)

    steps = []
    for hhmm, title, desc in REMIND_POINTS:
        hm = n.hour * 100 + n.minute
        if hhmm == 1505:
            state = "done" if fresh else ("now" if hm >= 1505 else "todo")
        else:
            state = "done" if hm > hhmm + 15 else ("now" if abs(hm - hhmm) <= 10 else "todo")
        steps.append({"t": f"{hhmm//100:02d}:{hhmm%100:02d}", "title": title,
                      "desc": desc, "state": state})

    if not is_td:
        nxt = {"title": "今日休市", "desc": why + "。无需操作，可看看回测与因子表。", "urgent": False}
    elif not fresh and n.hour * 100 + n.minute >= 1505:
        nxt = {"title": "现在：跑今日选股",
               "desc": f"双击 启动.bat → 按 1，约 2 分钟出新清单。"
                       f"数据截止 {dEnd or '未知'}，与行情日 {qdate or '未知'} 不一致就说明还没定盘，"
                       f"可 16:00 后再跑一次。", "urgent": True}
    elif fresh and n.hour * 100 + n.minute >= 1500:
        # 收盘后不能按收盘价成交：这里必须引导到次一交易日，不能引导"现在就调仓"
        nxt = {"title": "清单已就绪，明早执行",
               "desc": f"数据截止 {dEnd}。收盘后不能再按收盘价成交（sim 会拦），"
                       f"请在次一交易日 09:30–15:00 跑 启动.bat → 7。现在可用 sim.py preview 预演。",
               "urgent": False}
    elif phase == "集合竞价":
        nxt = {"title": "现在：集合竞价下单", "desc": "按昨日清单执行，别临时改主意。", "urgent": True}
    elif phase == "尾盘":
        nxt = {"title": "现在：尾盘决策", "desc": "加减仓在 14:50 前完成，之后别动。", "urgent": True}
    elif phase in ("早盘", "午后"):
        nxt = {"title": f"现在：{phase}盯告警", "desc": "不用一直看盘，告警区到点会亮。因子盘中不重算（半根K线算动量全是噪声）。", "urgent": False}
    else:
        later = [p for p in REMIND_POINTS if p[0] > n.hour * 100 + n.minute]
        nxt = {"title": "等待中",
               "desc": (f"下一个动作 {later[0][0]//100:02d}:{later[0][0]%100:02d} — {later[0][1]}"
                        if later else "今日动作已全部完成。"),
               "urgent": False}

    return {
        "now": n.strftime("%H:%M"),
        "date": n.strftime("%Y-%m-%d"),
        "is_trading_day": is_td,
        "why": why,
        "quote_date": qdate,
        "phase": phase,
        "phase_todo": todo,
        "picks_fresh": fresh,
        "picks_built": built,
        "data_end": dEnd,
        "next": nxt,
        "steps": steps,
    }


# ------------------------------------------------------------------ 提醒去重
def _load_fired():
    try:
        d = json.load(open(STATE, encoding="utf-8"))
        if d.get("date") == dt.datetime.now().strftime("%Y-%m-%d"):
            return set(d.get("fired", []))
    except Exception:
        pass
    return set()


def _save_fired(s):
    try:
        json.dump({"date": dt.datetime.now().strftime("%Y-%m-%d"), "fired": sorted(s)},
                  open(STATE, "w", encoding="utf-8"))
    except Exception:
        pass


def due_reminders(now=None):
    """返回该弹窗提醒、且今天还没提醒过的条目"""
    n = now or dt.datetime.now()
    is_td, _, _ = trading_today()
    if not is_td:
        return []
    fired = _load_fired()
    hm = n.hour * 100 + n.minute
    out = []
    for hhmm, title, desc in REMIND_POINTS:
        key = str(hhmm)
        if hm >= hhmm and key not in fired:
            extra = ""
            if hhmm == 1505 and picks_fresh(n):
                extra = "（今日清单已更新，可跳过）"
            out.append({"key": key, "title": title, "desc": desc + extra})
    return out


def mark_fired(keys):
    fired = _load_fired() | set(keys)
    _save_fired(fired)


def reset():
    _save_fired(set())


if __name__ == "__main__":
    import sys
    a = agenda()
    print(f"\n  {a['date']} {a['now']}  {'交易日' if a['is_trading_day'] else '休市'}({a['why']})")
    print(f"  阶段：{a['phase']}")
    print(f"  清单：{'已更新 ' + str(a['picks_built']) if a['picks_fresh'] else '未更新/过期'}")
    print(f"  ▶ {a['next']['title']} — {a['next']['desc']}\n")
    for s in a["steps"]:
        print(f"    [{s['state']:4}] {s['t']} {s['title']}")
    print()
