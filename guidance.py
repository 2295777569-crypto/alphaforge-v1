"""Historical A-share issuer guidance from Eastmoney, partitioned by notice year."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from quality_data import ENDPOINT

REPORT = "RPT_PUBLIC_OP_NEWPREDICT"
FIELDS = (
    "SECUCODE",
    "SECURITY_CODE",
    "NOTICE_DATE",
    "REPORT_DATE",
    "PREDICT_FINANCE_CODE",
    "ADD_AMP_LOWER",
    "ADD_AMP_UPPER",
)


def page(start, end, number):
    params = dict(
        reportName=REPORT,
        columns=",".join(FIELDS),
        pageSize=500,
        pageNumber=number,
        sortColumns="NOTICE_DATE,SECUCODE,REPORT_DATE",
        sortTypes="1,1,1",
        filter=f"""(NOTICE_DATE>='{start}')(NOTICE_DATE<'{end}')(PREDICT_FINANCE_CODE="004")(SECURITY_TYPE_CODE="058001001")""",
    )
    for attempt in range(3):
        try:
            response = requests.get(ENDPOINT, params=params, timeout=25)
            response.raise_for_status()
            result = response.json().get("result")
            if not result or not result.get("data"):
                raise ValueError(f"{start} 至 {end} 业绩预告第 {number} 页为空")
            return result
        except (ValueError, requests.RequestException):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def fetch(start, end):
    first = page(start, end, 1)
    rows = list(first["data"])
    for n in range(2, first["pages"] + 1):
        part = page(start, end, n)
        if part["count"] != first["count"] or part["pages"] != first["pages"]:
            raise ValueError("业绩预告分页记录数变化，请重试")
        rows.extend(part["data"])
    return dict(count=first["count"], data=rows)


def normalize(payload, start, end):
    f = pd.DataFrame(payload["data"])
    if f.empty or len(f) != payload["count"] or not set(FIELDS).issubset(f):
        raise ValueError("业绩预告缺少字段或数据截断")
    ticker = f.SECUCODE.str.lower()
    if not (
        ticker.str.fullmatch(r"\d{6}\.(sh|sz|bj)", na=False)
        & ticker.str[:6].eq(f.SECURITY_CODE)
        & f.PREDICT_FINANCE_CODE.eq("004")
    ).all():
        raise ValueError("业绩预告代码或指标异常")
    f["code"] = ticker.str[-2:] + ticker.str[:6]
    f["notice"] = pd.to_datetime(f.NOTICE_DATE).dt.normalize()
    f["period"] = pd.to_datetime(f.REPORT_DATE).dt.normalize()
    if (
        not f.notice.between(start, end, inclusive="left").all()
        or f.period.isna().any()
    ):
        raise ValueError("业绩预告公告日或报告期异常")
    values = f[list(FIELDS[-2:])].apply(pd.to_numeric, errors="raise")
    if np.isinf(values).any().any():
        raise ValueError("业绩预告增速非有限")
    f["growth"] = values.mean(axis=1)
    f["lower"] = values.min(axis=1, skipna=False)
    f["upper"] = values.max(axis=1, skipna=False)
    return f[["code", "notice", "period", "growth", "lower", "upper"]].drop_duplicates(
        ["code", "notice", "period"], keep=False
    )


def load(root, codes, first, last, offline=False, force=False):
    root.mkdir(parents=True, exist_ok=True)

    def year(y):
        start, end = f"{y}-01-01", min(f"{y+1}-01-01", str(last.date()))
        path = root / f"{REPORT}-{start}-{end}.json"
        cached = path.exists() and (offline or not force)
        if offline and not cached:
            raise ValueError(f"缺少业绩预告缓存 {path}，请先联网运行")
        payload = (
            json.loads(path.read_text(encoding="utf8")) if cached else fetch(start, end)
        )
        frame = normalize(payload, start, end)
        if not cached:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf8")
            tmp.replace(path)
        return frame.loc[frame.code.isin(codes)]

    years = range(
        (first - pd.DateOffset(days=550)).year, (last - pd.DateOffset(days=1)).year + 1
    )
    with ThreadPoolExecutor(3) as pool:
        data = pd.concat(pool.map(year, years), ignore_index=True)
    if data.empty:
        raise ValueError("股票池无可用业绩预告")
    return data
