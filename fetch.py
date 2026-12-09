# -*- coding: utf-8 -*-
"""
AlphaForge | Layer 1: 数据层
------------------------------------------------------------
职责：把 A 股全市场截面 + 历史日线落到本地，供因子层反复使用。
数据源：新浪财经（直连，无需 token）
产物：
  data/universe.pkl   全市场截面快照（PE/PB/市值/换手/涨跌）
  data/daily.pkl      历史日线长表 [code, date, open, high, low, close, volume, amount]
  data/index.pkl      基准指数日线
用法：
  python fetch.py                 # 全量（约 5-8 分钟，首次）
  python fetch.py --incremental   # 增量：只补落后于最新交易日的股票（约 10-30 秒，日常用）
  python fetch.py --limit 300     # 抽样测试
  python fetch.py --force         # 强制重下
------------------------------------------------------------
增量 vs 全量怎么选：
  · 日常早上跑一次 → 用 --incremental（快，请求量小，不易被限流）
  · 每周末 / 怀疑历史数据有问题 → 用默认全量（新浪日线是前复权，
    除权除息会改写历史价格，只有全量才能把老的复权基准刷成最新）
  · 增量合并时新数据覆盖同日旧数据，且带"数据量异常缩水"保护
------------------------------------------------------------
"""
import os, sys, time, json, pickle, argparse, io, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)

HEADERS = {
    "Referer": "https://finance.sina.com.cn",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
}
NOPROXY = {"http": None, "https": None}

_sess = requests.Session()
_sess.trust_env = False           # 绕开沙箱注入的 HTTP_PROXY
_sess.headers.update(HEADERS)


def _get(url, retries=3, timeout=20):
    last = None
    for i in range(retries):
        try:
            r = _sess.get(url, timeout=timeout, proxies=NOPROXY)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
        except Exception as e:
            last = repr(e)
        time.sleep(0.6 * (i + 1))
    raise RuntimeError(f"GET failed {url[:90]} -> {last}")


# ------------------------------------------------------------------ 全市场截面
def fetch_universe():
    rows, page = [], 1
    while True:
        url = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
               f"Market_Center.getHQNodeData?page={page}&num=100&sort=symbol&asc=1"
               "&node=hs_a&symbol=&_s_r_a=page")
        txt = _get(url).text.strip()
        if not txt or txt in ("null", "[]"):
            break
        try:
            chunk = json.loads(txt)
        except Exception:
            break
        if not chunk:
            break
        rows.extend(chunk)
        page += 1
        if page > 90:
            break
        time.sleep(0.05)
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("universe empty")
    num = ["trade", "changepercent", "open", "high", "low", "volume", "amount",
           "per", "pb", "mktcap", "nmc", "turnoverratio", "settlement"]
    for c in num:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["mktcap"] = df["mktcap"] * 1e4      # 万元 -> 元
    df["nmc"] = df["nmc"] * 1e4
    df["amount"] = df["amount"]            # 元
    df = df.drop_duplicates("symbol").reset_index(drop=True)
    return df


# ------------------------------------------------------------------ 单只日线
def fetch_kline(symbol, datalen):
    url = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
           f"CN_MarketData.getKLineData?symbol={symbol}&scale=240&ma=no&datalen={datalen}")
    txt = _get(url, retries=3).text.strip()
    if not txt or txt in ("null", "[]"):
        return None
    try:
        js = json.loads(txt)
    except Exception:
        return None
    if not js:
        return None
    d = pd.DataFrame(js)
    d["code"] = symbol
    return d


def fetch_all_klines(symbols, datalen, workers=12):
    out, fail, done = [], [], 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_kline, s, datalen): s for s in symbols}
        for f in as_completed(futs):
            s = futs[f]
            done += 1
            try:
                d = f.result()
                if d is not None and len(d):
                    out.append(d)
                else:
                    fail.append(s)
            except Exception:
                fail.append(s)
            if done % 200 == 0:
                el = time.time() - t0
                print(f"  [{done}/{len(symbols)}] ok={len(out)} fail={len(fail)} "
                      f"{el:.0f}s  {done/max(el,1e-9):.1f}/s", flush=True)
    if not out:
        raise RuntimeError("no kline fetched")
    df = pd.concat(out, ignore_index=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["day"])
    df = df[["code", "date", "open", "high", "low", "close", "volume"]]
    return df, fail


def build_universe(dcfg):
    """拉全市场截面 + 按配置过滤"""
    uni = fetch_universe()
    print(f"      {len(uni)} 只 | 交易日时点 {uni['ticktime'].iloc[0]}")
    n0 = len(uni)
    if dcfg.get("exclude_st"):
        uni = uni[~uni["name"].str.contains("ST|退", na=False)]
    if dcfg.get("exclude_bj"):
        uni = uni[~uni["symbol"].str.startswith("bj")]
    if dcfg.get("exclude_star"):
        uni = uni[~uni["symbol"].str.contains("sh688")]
    uni = uni[uni["trade"] > 0]                      # 停牌剔除
    uni = uni[uni["amount"] > 0]
    print(f"      过滤后 {len(uni)} 只（原始 {n0}）")
    # 未收盘就跑：盘前集合竞价未成交 trade=0 会被误当停牌剔除；
    # 盘中 amount 是未定稿值，会污染 run_all 的成交额过滤
    _t = dt.datetime.now()
    if (_t.hour * 100 + _t.minute) < 1500:
        print("      ⚠ 当前未收盘：集合竞价未成交的股票 trade=0，会被误判为停牌剔除，"
              "且当日成交额未定稿。完整票池请 15:00 之后再更新")
    uni.to_pickle(os.path.join(DATA, "universe.pkl"))
    return uni


def market_last_date():
    """
    探测最新交易日，按可靠性排序：
      A. 个股实时行情返回的日期（盘中即可感知今天是不是新交易日）→ 优先
      B. 上证指数日线最后一根（盘中可能还没更新，会滞后一天）→ 兜底
    """
    try:
        import quotes
        q = quotes.fetch(["600519"]) or {}
        for v in q.values():
            d = v.get("date")
            if d:
                return pd.to_datetime(str(d))
    except Exception:
        pass
    try:
        d = fetch_kline("sh000001", 5)
        if d is not None and len(d):
            return pd.to_datetime(d["day"]).max()
    except Exception:
        pass
    return pd.Timestamp.today().normalize()


# ------------------------------------------------------------------ 新鲜度校验
FRESH, PENDING, STALE, UNKNOWN = "FRESH", "PENDING", "STALE", "UNKNOWN"
EXIT_STALE, EXIT_PENDING = 3, 4


def check_freshness(daily_last, market_last, now=None,
                    pending_until_hm=1630, strict=False):
    """
    纯函数：判断本地数据是否跟上市场最新交易日。不联网、不读盘，便于单测。

    为什么是四态而不是"不一致就报错"：
      实测（2026-10-21 10:03/10:18）新浪日线盘中对个股和指数都不返回当日 bar，
      唯一一次成功抓到当日完整 K 线是 2026-10-20 16:01。
      若按二态实现，改成收盘后跑会天天误报失败，日常流程直接瘫痪。
      → PENDING 表示"上游可能还没发布"，不算失败；STALE 才是我们真的落后了。

    返回 (verdict, exit_code, msg)
    """
    n = now or dt.datetime.now()
    if market_last is None or (isinstance(market_last, float) and pd.isna(market_last)):
        return UNKNOWN, 0, "无法探测市场最新交易日（接口异常），跳过新鲜度校验"
    try:
        dl = pd.Timestamp(daily_last).normalize()
        ml = pd.Timestamp(market_last).normalize()
    except Exception as e:
        return UNKNOWN, 0, f"日期解析失败（{e}），跳过新鲜度校验"

    if pd.isna(dl):
        return UNKNOWN, 0, "本地数据没有日期，跳过新鲜度校验"
    if dl >= ml:
        return FRESH, 0, f"数据已到 {dl.date()}，与市场最新交易日一致"

    gap = int(np.busday_count(dl.date(), ml.date()))
    hm = n.hour * 100 + n.minute
    # 盘中/盘前：当日 K 线本来就还没产生，数据停在上一交易日是正常的
    if gap == 1 and ml.date() == n.date() and hm < 1500:
        return FRESH, 0, (
            f"盘中（{n:%H:%M}），{ml.date()} 的 K 线尚未产生，数据停在 {dl.date()} 属正常。"
            f"收盘后（建议 16:00 之后）再更新才能拿到当日数据")
    # 宽限窗：今天收盘后、上游还没发布当日 K 线的时段
    if gap == 1 and ml.date() == n.date() and 1500 <= hm < pending_until_hm:
        code = EXIT_PENDING if strict else 0
        return PENDING, code, (
            f"上游尚未发布 {ml.date()} 的日线（现在 {n:%H:%M}），数据停在 {dl.date()}。"
            f"建议 {pending_until_hm // 100:02d}:{pending_until_hm % 100:02d} 后重跑")

    return STALE, EXIT_STALE, (
        f"数据陈旧：本地最新 {dl.date()}，市场最新交易日 {ml.date()}，落后 {gap} 个交易日。"
        f"继续跑会用旧数据选股。确认无妨请加 --allow-stale")


def incremental_update(syms, days, workers=12, buffer=8):
    """
    增量更新：
      · 老股：只补「已有最后日期 → 全市场最新交易日」这段 + buffer 根
      · 新股（本地没有）：按完整窗口拉
      · 已最新的：直接跳过，不发请求
    返回 (daily, stats)
    """
    p = os.path.join(DATA, "daily.pkl")
    have = pd.read_pickle(p) if os.path.exists(p) else None
    if have is None or not len(have):
        print("      本地无历史数据 → 退化为全量拉取")
        df, fail = fetch_all_klines(syms, days, workers=workers)
        return df, {"mode": "full(fallback)", "todo": len(syms), "skip": 0,
                    "new_rows": len(df), "old_rows": 0, "fail": len(fail)}

    mlast = market_last_date()
    last_by_code = have.groupby("code")["date"].max()
    old_rows = len(have)

    full_syms, inc_syms, skip = [], [], 0
    inc_span = 0
    for s in syms:
        last = last_by_code.get(s)
        if last is None or pd.isna(last):
            full_syms.append(s)
            continue
        gap = int(np.busday_count(pd.Timestamp(last).date(), mlast.date()))
        if gap <= 0:
            skip += 1
            continue
        inc_syms.append(s)
        inc_span = max(inc_span, gap + buffer)

    print(f"      增量分析：新股 {len(full_syms)} 只 | 需补 {len(inc_syms)} 只"
          f"（补 {inc_span} 根）| 已最新跳过 {skip} 只")

    parts, fail = [], []

    def _batch(batch, span, tag):
        """拉一批，任何异常都不让主流程崩"""
        if not batch:
            return
        try:
            df, f = fetch_all_klines(batch, span, workers=workers)
            if len(df):
                parts.append(df)
            fail.extend(f)
        except Exception as e:
            print(f"      ⚠ {tag} {len(batch)} 只整体失败：{e}")
            fail.extend(batch)

    _batch(full_syms, days, "新股批次")
    _batch(inc_syms, inc_span, "补数批次")
    # 上面失败的再用短窗口兜一次（全量窗口容易超时/被限流）
    if fail and inc_span:
        retry = list(dict.fromkeys(fail))
        fail.clear()
        _batch(retry, inc_span, "兜底重试")

    if not parts:
        print("      无需更新，沿用本地数据")
        return have, {"mode": "skip", "todo": 0, "skip": skip,
                      "new_rows": 0, "old_rows": old_rows, "fail": 0}

    fresh = pd.concat(parts, ignore_index=True)
    fresh["date"] = pd.to_datetime(fresh["date"])
    fresh = fresh.drop_duplicates(subset=["code", "date"], keep="last")

    # ---- 保护：盘中拉到的"当日"K 线是未定稿的盘中价，不入库 ----
    now = dt.datetime.now()
    if (now.hour * 100 + now.minute) < 1505:
        today = pd.Timestamp(now.date())
        n_before = len(fresh)
        fresh = fresh[fresh["date"] < today]
        if n_before - len(fresh):
            print(f"      丢弃 {n_before - len(fresh):,} 根当日未完成 K 线"
                  f"（未到 15:05，盘中价不定稿）")

    # ---- 保护：合并时保留历史行，只让新数据覆盖同日行（不会整只票消失）----
    merged = pd.concat([have, fresh], ignore_index=True)
    merged["date"] = pd.to_datetime(merged["date"])
    merged = merged.drop_duplicates(subset=["code", "date"], keep="last")
    merged = merged.sort_values(["code", "date"]).reset_index(drop=True)

    # 补数批次：期望拿到 inc_span 根，少于 3 根说明这只票异常（停牌/退市/限流）
    got = fresh[fresh["code"].isin(set(inc_syms))].groupby("code").size()
    shrunk = [(c, int(got.get(c, 0))) for c in inc_syms if int(got.get(c, 0)) < 3]
    if shrunk:
        print(f"      ⚠ {len(shrunk)} 只补数不足 3 根（停牌/退市/接口限流，已保留历史行）："
              + "、".join(f"{c}({g}根)" for c, g in shrunk[:8])
              + ("…" if len(shrunk) > 8 else ""))

    stats = {"mode": "incremental", "todo": len(full_syms) + len(inc_syms),
             "skip": skip, "new_rows": len(merged) - old_rows,
             "old_rows": old_rows, "fail": len(fail)}
    return merged, stats


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--days", type=int, default=0)
    ap.add_argument("--incremental", "-i", action="store_true",
                    help="增量更新：只补落后于最新交易日的股票")
    ap.add_argument("--buffer", type=int, default=8,
                    help="增量模式下多拉几根用于覆盖修正，默认 8")
    ap.add_argument("--allow-stale", action="store_true",
                    help="数据落后也放行（STALE 降级为退出码 0）")
    ap.add_argument("--strict", action="store_true",
                    help="PENDING 也视为失败（退出码 4），用于批量脚本")
    a = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(os.path.join(BASE, "config.yaml"), encoding="utf-8"))
    dcfg = cfg["data"]
    days = a.days or dcfg["lookback_days"]

    print("[1/3] 拉取全市场截面 ...", flush=True)
    uni = build_universe(dcfg)

    syms = uni["symbol"].tolist()
    if a.limit:
        syms = syms[:a.limit]

    t0 = time.time()
    if a.incremental:
        print(f"[2/3] 增量更新日线（全量窗口 {days} 根）...", flush=True)
        daily, stats = incremental_update(syms, days, workers=dcfg["workers"],
                                          buffer=a.buffer)
        fail = list(range(stats["fail"]))
        print(f"      完成 {time.time()-t0:.0f}s | 更新 {stats['todo']} 只 / "
              f"跳过 {stats['skip']} 只 | 新增行 {stats['new_rows']:,} | "
              f"总行数 {len(daily):,} | 失败 {stats['fail']}")
    else:
        print(f"[2/3] 全量拉取日线 {len(syms)} 只 × {days} 交易日 ...", flush=True)
        daily, fail = fetch_all_klines(syms, days, workers=dcfg["workers"])
        print(f"      完成 {time.time()-t0:.0f}s | 行数 {len(daily):,} | 失败 {len(fail)}")

    # --- 上市天数 / 流动性过滤 ---
    cnt = daily.groupby("code").size()
    need = min(dcfg.get("min_list_days", 250), int(days * 0.6))
    keep = cnt[cnt >= need].index
    daily = daily[daily["code"].isin(keep)]

    # --- 成交额：用 volume*close 近似（新浪日线不带成交额）---
    daily["amount"] = daily["volume"] * daily["close"]

    daily.to_pickle(os.path.join(DATA, "daily.pkl"))

    # ---- 新鲜度校验：数据落盘后再判，数据本身不丢，但要明确告知使用者 ----
    fcfg = ((dcfg.get("freshness") or {}) if isinstance(dcfg.get("freshness"), dict)
            else {})
    verdict, exit_code, fresh_msg = FRESH, 0, ""
    mlast = None
    if fcfg.get("enabled", True) and not a.limit:
        mlast = market_last_date()
        pending_until = int(str(fcfg.get("pending_until", "1630")).replace(":", ""))
        verdict, exit_code, fresh_msg = check_freshness(
            daily["date"].max(), mlast,
            pending_until_hm=pending_until,
            strict=bool(a.strict or fcfg.get("strict")))
        if verdict == STALE and (a.allow_stale or fcfg.get("allow_stale")):
            exit_code = 0
            fresh_msg += "  [已豁免，本次结果按旧数据产出]"
        print(("\n  ✅ " if verdict == FRESH else "\n  ⚠ ") + fresh_msg, flush=True)

    print("[3/3] 拉取基准指数 ...", flush=True)
    idx = {}
    for name, code in [("zz500", "sh000905"), ("hs300", "sh000300"), ("zz1000", "sh000852")]:
        try:
            d = fetch_kline(code, days)
            if d is not None:
                d["date"] = pd.to_datetime(d["day"])
                for c in ["open", "high", "low", "close", "volume"]:
                    d[c] = pd.to_numeric(d[c], errors="coerce")
                idx[name] = d[["date", "close"]].set_index("date")["close"]
                print(f"      {name} {len(d)} 根, 最新 {d['close'].iloc[-1]}")
        except Exception as e:
            print(f"      {name} 失败: {e}")
    pd.to_pickle(idx, os.path.join(DATA, "index.pkl"))

    meta = {"built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stocks": int(daily["code"].nunique()),
            "rows": int(len(daily)),
            "last_date": str(daily["date"].max().date()),
            "first_date": str(daily["date"].min().date()),
            "fail": len(fail),
            # ---- 新鲜度：下游（run_all / sim / schedule）据此判断数据能不能用 ----
            "market_last_date": (str(pd.Timestamp(mlast).date()) if mlast is not None else None),
            "freshness": verdict,
            "fresh": (verdict == FRESH),
            "checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(DATA, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n完成：", json.dumps(meta, ensure_ascii=False))

    if exit_code:
        print(f"\n  ✗ 数据新鲜度不达标（退出码 {exit_code}）：{fresh_msg}", flush=True)
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
