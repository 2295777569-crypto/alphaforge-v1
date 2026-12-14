# -*- coding: utf-8 -*-
"""
AlphaForge | 行情通道（V1.0 冻结版）
------------------------------------------------------------
新浪批量快照（一次可拉几十只），带 Referer，GBK 解码，强制绕过系统代理。
返回统一结构，供模拟盘与盘中面板共用。

【V1.0 · F5/F6 · 2026-10-21】
  · halted：停牌标记——Sina 对停牌股返回 price=0。旧实现把 0 顶成昨收，
    等于"假定停牌可成交"。现在 price=0 明确标记 halted=True，成交路径
    必须拒单；**估值**路径（snapshot）仍可用昨收，估值不是成交。
  · freshness_check()：解析返回的 date/time 字段，超过最大延迟即判"行情
    过期"——驱动层据此进入安全暂停，不用陈旧价格产生新订单。
"""
import os
import sys
import datetime as dt

import urllib.request
import ssl

# 行情最大可接受延迟（分钟）：盘中超过即视为过期。默认 20 分钟：
# 新浪快照 3 秒级刷新，20 分钟不更新基本等于断线/数据源故障。
MAX_QUOTE_AGE_MIN = float(os.environ.get("V1_MAX_QUOTE_AGE_MIN", "20"))

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/122.0 Safari/537.36")
_CTX = ssl.create_default_context()
_CTX.check_hostname = False
_CTX.verify_mode = ssl.CERT_NONE
_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),          # 不走系统代理（Clash 常开会导致超时）
    urllib.request.HTTPSHandler(context=_CTX))


def _norm(sym):
    """600519 / sh600519 / 000001.SZ → sh600519"""
    s = str(sym).strip().lower()
    if s[:2] in ("sh", "sz", "bj"):
        return s
    s = s.split(".")[0].zfill(6)
    if s[0] in ("6", "5", "9"):
        return "sh" + s
    if s[0] in ("4", "8"):
        return "bj" + s
    return "sz" + s


def fetch(symbols, timeout=6):
    """批量快照 → {sym: dict}；失败返回已拿到的部分，不抛异常打断面板刷新"""
    syms = [_norm(s) for s in symbols]
    if not syms:
        return {}
    out, CH = {}, 60
    for i in range(0, len(syms), CH):
        chunk = syms[i:i + CH]
        url = "https://hq.sinajs.cn/list=" + ",".join(chunk)
        req = urllib.request.Request(url, headers={
            "Referer": "https://finance.sina.com.cn",
            "User-Agent": _UA,
            "Accept": "*/*",
        })
        try:
            raw = _OPENER.open(req, timeout=timeout).read().decode("gbk", "replace")
        except Exception:
            continue
        for line in raw.split(";"):
            if "=" not in line or '"' not in line:
                continue
            head, body = line.split("=", 1)
            sym = head.split("hq_str_")[-1].strip()
            f = body.strip().strip('"').split(",")
            if len(f) < 32:
                continue
            try:
                price, prev = float(f[3]), float(f[2])
                halted = price <= 0          # F5：停牌/集合竞价前无有效价
                if halted:
                    # 估值兜底价（昨收），但**不可用于成交**（调用方必须查 halted）
                    price = prev
                out[sym] = {
                    "sym": sym, "name": f[0],
                    "open": float(f[1] or 0), "prev_close": prev, "price": price,
                    "high": float(f[4] or 0), "low": float(f[5] or 0),
                    "volume": float(f[8] or 0), "amount": float(f[9] or 0),
                    "date": f[30], "time": f[31],
                    "halted": halted,
                    "chg": round((price / prev - 1) * 100, 2) if prev > 0 else 0.0,
                }
            except (ValueError, IndexError):
                continue
    return out


# ------------------------------------------------------------------ 新鲜度
def freshness_check(syms=("sh000001",), max_age_min=None, now=None):
    """F6：行情时间戳是否仍然新鲜。返回 (ok, reason)。

    判据（任一不满足即过期）：
      ① 能取到快照（取不到 = 断线/数据源故障）；
      ② 快照 date 字段 = 今天，或（休市日）≤ 今天且距上次收盘 ≤ max_age；
      ③ 盘中（09:30–15:00 工作日）：time 距现在 ≤ max_age_min。
    时间解析失败按"过期"处理（宁可停，不拿不可信价格下单）。
    """
    max_age = MAX_QUOTE_AGE_MIN if max_age_min is None else float(max_age_min)
    n = now or dt.datetime.now()
    q = fetch(list(syms))
    if not q:
        return False, "行情接口无返回（断线/被限流），已暂停产生新订单"
    k = list(q)[0]
    e = q[k]
    ds, ts = str(e.get("date") or ""), str(e.get("time") or "")
    try:
        qd = dt.datetime.strptime(ds + " " + ts, "%Y-%m-%d %H:%M:%S")
    except Exception:
        return False, f"行情时间戳无法解析（date={ds!r} time={ts!r}），按过期处理"
    # 休市判定（周末恒休市；工作日 15:00 后视为已收盘）
    def _in_session(t):
        return (t.weekday() < 5 and (t.hour * 100 + t.minute) < 1500)
    if qd > n + dt.timedelta(seconds=60):
        return False, "行情时间晚于本地时钟"
    if _in_session(n):
        age = (n - qd).total_seconds() / 60.0
        if age > max_age:
            return False, (f"行情延迟 {age:.0f} 分钟 > 上限 {max_age:.0f} 分钟"
                           f"（快照 {qd:%Y-%m-%d %H:%M:%S}，当前 {n:%H:%M:%S}），暂停新订单")
        if qd.date() != n.date() and age > max_age:
            return False, f"行情日期 {qd.date()} 与当前 {n.date()} 不一致且超龄"
        return True, ""
    # 休市：快照日期必须是最近的已收盘交易日（≤ 今天），否则数据源在回放假数据
    if qd.date() > n.date():
        return False, f"行情日期 {qd.date()} 晚于当前日期 {n.date()}，数据异常"
    return True, ""


INDEXES = {"sh000001": "上证指数", "sz399001": "深证成指", "sz399006": "创业板指",
           "sh000300": "沪深300", "sh000905": "中证500", "sh000852": "中证1000"}


def fetch_indexes():
    q = fetch(list(INDEXES))
    return [{"sym": k, "name": INDEXES[k],
             "price": q.get(k, {}).get("price", 0),
             "chg": q.get(k, {}).get("chg", 0)} for k in INDEXES]
