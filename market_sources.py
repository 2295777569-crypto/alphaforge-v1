"""Read-only A-share feeds. Keep one price convention and one provider per run."""

import datetime as dt
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import pandas as pd
import requests

INDEX = "sh000905"
LARGE_INDEX = "sh000300"
PRICES = ["open", "high", "low", "close"]
FIELDS = PRICES + ["volume"]
PROVIDERS = {"sina": "新浪财经", "akshare": "AKShare / 腾讯", "baostock": "BaoStock"}
VIP = "https://vip.stock.finance.sina.com.cn"
CENTER = VIP + "/quotes_service/api/json_v2.php/Market_Center."


def get(url):
    for attempt in range(3):
        try:
            r = requests.get(
                url, headers={"Referer": "https://finance.sina.com.cn"}, timeout=18
            )
            r.raise_for_status()
            return r.content.decode("gb18030").strip()
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def assigned_json(text):
    # These endpoints wrap JSON in JavaScript. Never execute the downloaded text.
    return json.JSONDecoder().raw_decode(text.split("=", 1)[1].strip())[0]


def node_rows(node, count):
    rows = []
    for page in range(1, (count + 99) // 100 + 1):
        url = (
            CENTER
            + f"getHQNodeData?page={page}&num=100&sort=symbol&asc=1&node={node}&symbol=&_s_r_a=page"
        )
        batch = json.loads(get(url))
        if not batch:
            raise ValueError(f"股票清单 {node} 第 {page} 页为空")
        rows.extend(batch)
        time.sleep(0.15)
    if len({r["symbol"] for r in rows}) != count or len(rows) != count:
        raise ValueError(f"股票清单 {node} 缺失或重复，请收盘后重试")
    return rows


def universe():
    """Current A-share membership. Do not silently discard unclassified symbols."""
    count = int(json.loads(get(CENTER + "getHQNodeStockCount?node=hs_a")))
    if not 3000 <= count <= 15000:
        raise ValueError(f"A 股清单总数异常 {count}")
    groups = assigned_json(get(VIP + "/q/view/newFLJK.php?param=industry"))

    def sector(value):
        key, name, n, *_ = value.split(",")
        if not re.fullmatch(r"hangye_\w+", key) or not 0 <= int(n) <= count:
            raise ValueError("行业清单格式异常")
        # The board overview caps its count at 100 even for larger sectors.
        size = (
            int(json.loads(get(CENTER + "getHQNodeStockCount?node=" + key)))
            if int(n) >= 100
            else int(n)
        )
        if not 0 <= size <= count:
            raise ValueError("行业成分数异常")
        members = node_rows(key, size)
        return [(r["symbol"], name) for r in members]

    mapping = {}
    with ThreadPoolExecutor(4) as pool:
        listing = pool.submit(node_rows, "hs_a", count)
        for result in pool.map(sector, groups.values()):
            for code, name in result:
                mapping[code] = name if code not in mapping else ""
        rows = listing.result()
    return {r["symbol"]: mapping.get(r["symbol"], "") for r in rows}


def index_members(symbol, count, session):
    """Join today's CSIndex file to the same industry snapshot used for all A shares."""
    import akshare as ak

    data = ak.index_stock_cons_csindex(symbol=symbol)
    if (
        len(data) != count
        or data["日期"].isna().any()
        or data["日期"].nunique() != 1
        or pd.Timestamp(data["日期"].iloc[0]).date() != pd.Timestamp(session).date()
        or not data["指数代码"].astype(str).str.zfill(6).eq(symbol).all()
    ):
        raise ValueError(
            f"指数 {symbol} 的成分数量、代码或日期与基准日 {session} 不匹配，请收盘后重试"
        )
    prefixes = data["交易所"].map({"上海证券交易所": "sh", "深圳证券交易所": "sz"})
    codes = prefixes + data["成分券代码"].astype(str).str.zfill(6)
    if codes.nunique() != count or codes.isna().any():
        raise ValueError("指数成分表代码异常")
    sectors = universe()
    return {s: sectors.get(s, "") for s in sorted(codes)}


def bars(frame):
    d = frame.rename(columns={"day": "date"}).set_index("date")[FIELDS].astype(float)
    d.index = pd.to_datetime(d.index)
    if not d.index.is_unique or d.empty:
        raise ValueError("空行情或重复日线")
    return d.sort_index()


def sina(code, end, count):
    url = (
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"CN_MarketData.getKLineData?symbol={code}&scale=240&ma=no&datalen={count}"
    )
    d = bars(pd.DataFrame(json.loads(get(url)))).loc[:end]
    # Sina appends a Sunday duplicate of the final SZSE bar for delisted LeTV.
    # Only discard this exact duplicate. All other weekend bars fail validation.
    if (
        code == "sz300104"
        and len(d) >= 2
        and d.index[-2:].equals(pd.to_datetime(["2020-07-20", "2021-06-27"]))
        and d.iloc[-2].equals(d.iloc[-1])
    ):
        d = d.iloc[:-1]
    if code in (INDEX, LARGE_INDEX):
        return d
    payload = assigned_json(
        get(f"https://finance.sina.com.cn/realstock/company/{code}/qfq.js")
    )
    if not payload.get("data"):
        raise ValueError("未提供前复权因子")
    factors = pd.DataFrame(payload["data"]).set_index("d").f.astype(float)
    factors.index = pd.to_datetime(factors.index)
    if not factors.index.is_unique or int(payload["total"]) != len(factors):
        raise ValueError("前复权因子缺失或重复")
    # Each factor applies from its own ex-date up to the next ex-date.
    f = factors.sort_index().reindex(d.index, method="ffill")
    if not np.isfinite(f).all() or (f <= 0).any():
        raise ValueError("前复权因子未覆盖日线或数值异常")
    d[PRICES] = d[PRICES].div(f / f.iloc[-1], axis=0)
    return d


def akshare(code, end, count):
    import akshare as ak

    args = dict(
        symbol=code,
        start_date=(end - dt.timedelta(days=2 * count + 15)).strftime("%Y%m%d"),
        end_date=end.strftime("%Y%m%d"),
    )
    # Pinned AKShare version already converts Tencent volume to shares.
    if code in (INDEX, LARGE_INDEX):
        api = getattr(ak, "index_zh_daily_tx", None) or ak.stock_zh_index_daily_tx
        data = api(**args)
    else:
        data = ak.stock_zh_a_hist_tx(**args, adjust="qfq")
    return bars(data).loc[:end].tail(count)


def bao_rows(query):
    if query.error_code != "0":
        raise RuntimeError("BaoStock " + query.error_msg)
    frame = query.get_data()
    if query.error_code != "0":
        raise RuntimeError("BaoStock " + query.error_msg)
    return frame


def baostock(code, end, count):
    import baostock as bs

    query = bs.query_history_k_data_plus(
        f"{code[:2]}.{code[2:]}",
        "date," + ",".join(FIELDS),
        start_date=(end - dt.timedelta(days=2 * count + 15)).isoformat(),
        end_date=end.isoformat(),
        frequency="d",
        adjustflag="3" if code in (INDEX, LARGE_INDEX) else "2",
    )
    return bars(bao_rows(query)).loc[:end].tail(count)


@contextmanager
def feed(provider):
    if provider == "baostock":
        import baostock as bs

        login = bs.login()
        if login.error_code != "0":
            raise RuntimeError("BaoStock 登录失败，请检查网络或切换行情源")
        try:
            yield baostock
        finally:
            bs.logout()
    else:
        yield {"akshare": akshare, "sina": sina}[provider]
