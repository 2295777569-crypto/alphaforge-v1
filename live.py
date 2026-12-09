# -*- coding: utf-8 -*-
"""
AlphaForge | 盘中作战台（本地服务）
------------------------------------------------------------
python live.py            启动面板 → 自动开浏览器 http://127.0.0.1:8777
python live.py --no-open  只起服务

只绑 127.0.0.1，不对外。行情每 3 秒从新浪拉一次，账户状态实时重估。
内置日程引擎（schedule.py）：到点弹 Windows 原生提醒，一天最多打断 4 次。
"""
import os, sys, json, time, threading, argparse, datetime as dt
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import pandas as pd

import sim as SIM
import quotes
import schedule as SCHED

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output")
DATA = os.path.join(BASE, "data")
PORT = 8777

_qa_cache = {"t": 0, "q": {}}
_state_cache = {"t": 0, "v": None}
_timing_cache = {"t": 0, "v": None}


def market_open(now=None):
    n = now or dt.datetime.now()
    if n.weekday() >= 5:
        return False
    hm = n.hour * 100 + n.minute
    return (925 <= hm <= 1135) or (1255 <= hm <= 1505)


def _load_json(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return default


def _load_cfg():
    try:
        import yaml
        return yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8")) or {}
    except Exception:
        return {}


# ------------------------------------------------------------------ 数据装配
def _sym6(code):
    c = str(code).strip()
    if c.startswith(("sh", "sz")):
        return c
    c = c.zfill(6) if c.isdigit() else c
    return ("sh" if c[0] == "6" else "sz") + c


def quotes_cached(syms, ttl=3.0):
    now = time.time()
    if now - _qa_cache["t"] < ttl:
        return _qa_cache["q"]
    try:
        q = quotes.fetch(syms) or {}
    except Exception:
        q = _qa_cache["q"]
    _qa_cache.update(t=now, q=q)
    return q


def picks_live():
    """picks.csv + 实时价"""
    p = os.path.join(OUT, "picks.csv")
    if not os.path.exists(p):
        return []
    try:
        df = pd.read_csv(p, encoding="utf-8-sig")
    except Exception:
        return []
    ren = {"代码": "code", "名称": "name", "现价": "price", "当日涨跌%": "chg",
           "总市值亿": "mktcap", "PE": "pe", "PB": "pb", "换手%": "turn",
           "综合分": "score", "分位%": "pct", "主要加分": "reason", "主要减分": "minus"}
    df = df.rename(columns=ren)
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "sym": _sym6(r.get("code", "")),
            "code": str(r.get("code", "")),
            "name": str(r.get("name", "")),
            "price": float(r.get("price") or 0),
            "chg": float(r.get("chg") or 0),
            "mktcap": float(r.get("mktcap") or 0),
            "pe": float(r["pe"]) if pd.notna(r.get("pe")) else None,
            "turn": float(r.get("turn") or 0),
            "score": float(r.get("score") or 0),
            "pct": float(r.get("pct") or 0),
            "reason": str(r.get("reason") or ""),
        })
    q = quotes_cached([r["sym"] for r in rows])
    for r in rows:
        v = q.get(r["sym"])
        if v:
            r["live"] = v.get("price")
            r["liveChg"] = v.get("chg")
    return rows


def equity_backtest():
    """回测净值曲线（v1 基线 / v2 优化 / 全市场等权）"""
    p = os.path.join(OUT, "nav_v2.csv")
    if not os.path.exists(p):
        return None
    try:
        d = pd.read_csv(p, encoding="utf-8-sig", index_col=0)
        d.index = [str(i)[:10] for i in d.index]
        def col(k):
            s = d[k] if k in d.columns else pd.Series([float("nan")] * len(d))
            return [round(float(x), 4) if pd.notna(x) else None for x in s]
        return {"dates": list(d.index), "v1": col("v1"), "v2": col("v2"), "ew": col("universe_ew")}
    except Exception:
        return None


def sim_nav():
    p = os.path.join(SIM.SIM, "nav.csv")
    if not os.path.exists(p):
        return {"t": [], "v": []}
    try:
        d = pd.read_csv(p, encoding="utf-8-sig")
        return {"t": [str(x)[5:16] for x in d.iloc[:, 0]],
                "v": [round(float(x), 2) for x in d.iloc[:, 1]]}
    except Exception:
        return {"t": [], "v": []}


def timing():
    """大盘择时状态：直接取回测产出的 timing_state.csv（与回测同一套规则，绝不另算）"""
    now = time.time()
    if now - _timing_cache["t"] < 120 and _timing_cache["v"]:
        return _timing_cache["v"]
    p = os.path.join(OUT, "timing_state.csv")
    out = None
    if os.path.exists(p):
        try:
            d = pd.read_csv(p, encoding="utf-8-sig")
            if len(d):
                r = d.iloc[-1]
                ew, ma_f = float(r["ew"]), float(r["ma_f"])
                vol = float(r.get("vol") or 0)
                thr_raw = r.get("vol_thr")
                thr = float(thr_raw) if pd.notna(thr_raw) else 0.0
                votes = int(r.get("votes", 1))
                out = {
                    "date": str(r["date"])[:10],
                    "ew": round(ew, 4), "ma_f": round(ma_f, 4), "ma_s": round(ma_f, 4),
                    "votes": votes, "pos": float(r.get("pos", 1.0)),
                    "v_ma": bool(ew > ma_f), "v_slope": votes > 1,
                    "v_vol": bool(vol <= thr) if thr else True,
                    "vol": round(vol, 1), "vol_thr": round(thr, 1),
                }
        except Exception:
            out = None
    _timing_cache.update(t=now, v=out)
    return out


# ------------------------------------------------------------------ 告警
def build_alerts(acct, pk):
    """盘中该打断你的事，而不是让你一直盯着屏幕"""
    cfg = _load_cfg()
    stop = (cfg.get("strategy", {}) or {}).get("stop_loss", 0.25) or 0.25
    out = []
    for p in acct.get("positions", []):
        if p["pnl_pct"] <= -stop * 100:
            out.append({"lv": "danger", "sym": p["sym"],
                        "txt": f"{p['name']} 浮亏 {p['pnl_pct']:.1f}%，已跌破 -{stop*100:.0f}% 止损线"})
        elif p["pnl_pct"] >= 18:
            out.append({"lv": "warn", "sym": p["sym"],
                        "txt": f"{p['name']} 浮盈 {p['pnl_pct']:.1f}%，可考虑分批止盈"})
        if p["chg"] >= 9.5:
            out.append({"lv": "ok", "sym": p["sym"], "txt": f"{p['name']} 当前涨停 +{p['chg']:.1f}%"})
        elif p["chg"] <= -9.5:
            out.append({"lv": "danger", "sym": p["sym"], "txt": f"{p['name']} 当前跌停 {p['chg']:.1f}%"})
    for r in pk:
        c = r.get("liveChg", r.get("chg", 0))
        if c and c >= 9.5:
            out.append({"lv": "warn", "sym": r["sym"],
                        "txt": f"候选 {r['name']} 已涨停 +{c:.1f}%，明日大概率买不进"})
    t = timing()
    if t and t.get("pos") is not None:
        gap = acct["pos_ratio"] - t["pos"] * 100
        if gap > 25:
            out.append({"lv": "warn", "sym": "",
                        "txt": f"仓位 {acct['pos_ratio']:.0f}% 高于大盘状态建议的 {t['pos']*100:.0f}%，注意减仓"})
        elif gap < -25:
            out.append({"lv": "warn", "sym": "",
                        "txt": f"仓位 {acct['pos_ratio']:.0f}% 低于建议的 {t['pos']*100:.0f}%，踏空风险"})
    return out[:12]


# ------------------------------------------------------------------ 状态
def build_state():
    now = time.time()
    if now - _state_cache["t"] < 2.0 and _state_cache["v"]:
        return _state_cache["v"]
    st = SIM.init_account()
    acct = SIM.snapshot(st)
    pk = picks_live()
    try:
        idx = quotes.fetch_indexes() or []
    except Exception:
        idx = []
    summ = _load_json(os.path.join(OUT, "summary.json"), {}) or {}
    cmp_ = _load_json(os.path.join(OUT, "v2_compare.json"), {}) or {}
    meta = _load_json(os.path.join(DATA, "meta.json"), {}) or {}
    v = {
        "ts": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "marketOpen": market_open(),
        "account": acct,
        "picks": pk,
        "alerts": build_alerts(acct, pk),
        "timing": timing(),
        "indexes": [{"name": i["name"], "price": i["price"], "chg": i["chg"]} for i in idx],
        "equityB": equity_backtest(),
        "simNav": sim_nav(),
        "dataEnd": meta.get("end") or meta.get("last_date") or "--",
        "nFactors": cmp_.get("n_factors"),
        "v2Ann": (cmp_.get("v2") or {}).get("annual_ret"),
        "compare": {"v1": cmp_.get("v1"), "v2": cmp_.get("v2")},
        "ens": _load_json(os.path.join(OUT, "ens_compare.json"), {}) or {},
        "engine": summ.get("engine") or "线性IC加权",
        "agenda": SCHED.agenda(),
    }
    _state_cache.update(t=now, v=v)
    return v


# ------------------------------------------------------------------ 提醒
def _toast(title, msg):
    """Windows 原生弹窗。托盘通知库没装，用 MessageBox 兜底——从本进程弹出，一定看得见"""
    if os.name != "nt":
        return

    def _run():
        try:
            import ctypes
            # MB_TOPMOST | MB_SETFOREGROUND | MB_ICONINFORMATION
            ctypes.windll.user32.MessageBoxW(0, msg, title, 0x40000 | 0x10000 | 0x40)
        except Exception:
            pass
    threading.Thread(target=_run, daemon=True).start()


def _notify_loop():
    """到点提醒：一天最多打断 4 次；危险告警单独触发，同类只弹一次"""
    seen = set()
    tick = 0
    while True:
        try:
            for d in SCHED.due_reminders():
                _toast("AlphaForge · " + d["title"],
                       d["desc"] + "\n\n面板：http://127.0.0.1:8777")
                SCHED.mark_fired([d["key"]])
        except Exception:
            pass
        tick += 1
        if tick % 3 == 0:                      # 约 90 秒扫一次危险告警
            try:
                for a in (build_state().get("alerts") or []):
                    if a.get("lv") == "danger":
                        k = (a.get("sym") or "") + a["txt"][:10]
                        if k not in seen:
                            seen.add(k)
                            _toast("AlphaForge · 风险告警", a["txt"])
            except Exception:
                pass
        time.sleep(30)


def _buy_suggested(st, sym, name):
    """按大盘建议仓位 + 单票上限（7%，与回测一致）买入"""
    cfg = _load_cfg()
    t = timing() or {}
    target = float(t.get("pos", 1.0))
    snap = SIM.snapshot(st)
    total = snap["total"]
    maxw = float((cfg.get("strategy", {}) or {}).get("max_pos_weight", 0.07))
    gap = total * target - snap["mv"]
    if gap <= 0:
        return False, f"已达建议仓位 {target*100:.0f}%，不再买入"
    budget = min(gap, total * maxw, st["cash"] * 0.95)
    px = (quotes_cached([sym], ttl=0).get(sym) or {}).get("price")
    if not px:
        return False, "取不到实时价"
    shares = int(budget / px) // 100 * 100
    if shares <= 0:
        return False, f"可用资金不足买 1 手（需 {px*100:,.0f}）"
    return SIM.buy(st, sym, shares, f"面板买入·建议仓位{target*100:.0f}%")


# ------------------------------------------------------------------ HTTP
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            try:
                tpl = open(os.path.join(BASE, "dashboard.html"), encoding="utf-8").read()
                html = (tpl.replace("__BOOT__", json.dumps(build_state(), ensure_ascii=False, default=str))
                           .replace("__SNAPSHOT__", "false"))
                b = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            except Exception as e:
                self._send(500, {"msg": str(e)})
        elif path == "/api/state":
            self._send(200, build_state())
        elif path == "/api/agenda":
            self._send(200, SCHED.agenda())
        else:
            self._send(404, {"msg": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            path = self.path.split("?")[0]
            st = SIM.init_account()
            if path == "/api/trade":
                sym = body.get("sym", "")
                action = body.get("action", "")
                if action in ("half", "all"):
                    pos = st["positions"].get(sym)
                    if not pos:
                        self._send(200, {"ok": False, "msg": "未持有该标的"})
                        return
                    sh = pos["shares"]
                    if action == "half":
                        sh = (sh // 2) // 100 * 100
                        if sh <= 0:
                            self._send(200, {"ok": False, "msg": "持股不足 100 股，无法减半"})
                            return
                    ok, msg = SIM.sell(st, sym, sh, "面板减半" if action == "half" else "面板清仓")
                elif action == "open":
                    ok, msg = _buy_suggested(st, sym, body.get("name", sym))
                else:
                    ok, msg = False, "未知操作"
                SIM.mark(st)
                self._send(200, {"ok": ok, "msg": msg})
            elif path == "/api/rebalance":
                ok, msg = SIM.rebalance(st)
                SIM.mark(st)
                self._send(200, {"ok": ok, "msg": msg})
            elif path == "/api/liquidate":
                cnt = 0
                for s in list(st["positions"]):
                    ok, _ = SIM.sell(st, s, 10 ** 9, "全部清仓")
                    cnt += 1 if ok else 0
                SIM.mark(st)
                self._send(200, {"ok": True, "msg": f"已清仓 {cnt} 只"})
            elif path == "/api/reset":
                SIM.init_account(float(body.get("cash") or 1_000_000), reset=True)
                self._send(200, {"ok": True, "msg": "账户已重置"})
            elif path == "/api/mark":
                s = SIM.mark(st)
                self._send(200, {"ok": True, "msg": f"已记净值 {s['total']:,.0f}（{s['total_ret']:+.2f}%）"})
            elif path == "/api/silence":
                SCHED.mark_fired([str(k) for k, _, _ in SCHED.REMIND_POINTS])
                self._send(200, {"ok": True, "msg": "今日不再弹窗提醒"})
            else:
                self._send(404, {"msg": "not found"})
        except Exception as e:
            self._send(200, {"ok": False, "msg": f"出错：{e}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--no-notify", action="store_true", help="关闭到点弹窗提醒")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}/"
    if not a.no_notify:
        threading.Thread(target=_notify_loop, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    ag = SCHED.agenda()
    print(f"\n  AlphaForge 盘中作战台已启动 → {url}")
    print(f"  行情 3 秒刷新 | 当前{'盘中' if market_open() else '休市'} | Ctrl+C 停止")
    print(f"  今日 {ag['date']}：{'交易日' if ag['is_trading_day'] else '休市'} · "
          f"阶段「{ag['phase']}」· 下一步：{ag['next']['title']}")
    print("  到点提醒：" + ("已开启 09:20 / 14:45 / 15:05 / 15:40" if not a.no_notify else "已关闭") + "\n")
    if not a.no_open:
        threading.Timer(1.0, lambda: os.startfile(url) if os.name == "nt" else None).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n  已停止。\n")


if __name__ == "__main__":
    main()
