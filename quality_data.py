"""Public quarterly disclosures and margin purchases for the V3.6 experiment."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

ENDPOINT = "https://datacenter-web.eastmoney.com/api/data/v1/get"
FINANCE = "RPT_LICO_FN_CPD"
FLOW = "RPTA_WEB_RZRQ_GGMX"
CAP = "RPT_VALUEANALYSIS_DET"
FIELDS = {
    CAP: ["TRADE_DATE", "SECURITY_CODE", "SECUCODE", "NOTLIMITED_MARKETCAP_A"],
    FINANCE: [
        "REPORTDATE",
        "SECURITY_CODE",
        "SECUCODE",
        "NOTICE_DATE",
        "UPDATE_DATE",
        "YSTZ",
        "SJLTZ",
        "WEIGHTAVG_ROE",
    ],
    FLOW: ["DATE", "SCODE", "SECUCODE", "RZJME10D", "RZMRE10D", "RZCHE10D"],
}


EXTRA_FIELDS = {
    FINANCE: ["DEDUCT_BASIC_EPS", "MGJYXJJE", "BPS", "PARENT_NETPROFIT"],
    CAP: ["TOTAL_MARKET_CAP"],
}


def request(report, day, codes, extra=()):
    date, code = FIELDS[report][:2]
    names = ",".join(f'"{c[2:]}"' for c in codes)
    params = dict(
        reportName=report,
        columns=",".join([*FIELDS[report], *extra]),
        filter=f"({date}='{day}')({code} in ({names}))",
        pageSize=500,
    )
    for attempt in range(3):
        try:
            response = requests.get(ENDPOINT, params=params, timeout=20)
            response.raise_for_status()
            result = response.json().get("result")
            if (
                not result
                or not result.get("data")
                or result.get("count") != len(result["data"])
            ):
                raise ValueError(f"{report} {day} 返回为空或截断")
            return result["data"]
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def normalize(report, day, codes, records, extra=()):
    fields = FIELDS[report]
    df = pd.DataFrame(records)
    if (
        df.empty
        or not set(fields + list(extra)).issubset(df)
        or not df[fields[0]].str[:10].eq(day).all()
    ):
        raise ValueError(f"{report} {day} 日期或字段异常")
    ticker = df.SECUCODE.str.lower()
    df["code"] = ticker.str[-2:] + ticker.str[:6]
    if (
        not ticker.str.fullmatch(r"\d{6}\.(sh|sz|bj)", na=False).all()
        or not df.code.isin(codes).all()
        or df.code.duplicated().any()
        or not df[fields[1]].eq(ticker.str[:6]).all()
    ):
        raise ValueError(f"{report} {day} 证券代码异常或重复")
    numeric = fields[3:] if report == CAP else fields[-3:]
    for key in numeric + list(extra):
        df[key] = pd.to_numeric(df[key], errors="raise")
        if np.isinf(df[key]).any():
            raise ValueError(f"{key} 数值异常")
    df["asof"] = pd.Timestamp(day)
    if report == CAP:
        df["cap"] = df.NOTLIMITED_MARKETCAP_A
        if df.cap.dropna().le(0).any():
            raise ValueError("流通市值必须为正")
        if extra and df.TOTAL_MARKET_CAP.dropna().le(0).any():
            raise ValueError("总市值必须为正")
        return df[["code", "asof", "cap", *extra]]
    if report == FINANCE:
        dates = df[["NOTICE_DATE", "UPDATE_DATE"]].apply(pd.to_datetime)
        if dates.isna().any().any() or (dates.NOTICE_DATE < df["asof"]).any():
            raise ValueError(f"{day} 财报披露日期异常")
        # Never use revised numbers on the original notice date. Apply the same
        # one-year embargo to recent reports even if they have not been updated.
        df["release"] = dates.NOTICE_DATE + pd.DateOffset(years=1)
        df["release"] = df["release"].where(
            df.release >= dates.UPDATE_DATE, dates.UPDATE_DATE
        )
        df["roe"] = df.WEIGHTAVG_ROE * 4 / pd.Timestamp(day).quarter
        return df[["code", "asof", "release", "YSTZ", "SJLTZ", "roe", *extra]]
    if (df[["RZMRE10D", "RZCHE10D"]] < 0).any().any():
        raise ValueError("融资成交额不能为负")
    total = df.RZMRE10D + df.RZCHE10D
    if (df.RZMRE10D - df.RZCHE10D - df.RZJME10D).abs().gt(1).any():
        raise ValueError("融资净买入与买入、偿还金额不符")
    df["flow"] = df.RZJME10D / total.where(total > 0)
    return df[["code", "asof", "flow"]]


def load(
    root,
    pool,
    dates,
    positions,
    offline=False,
    force=False,
    include_caps=False,
    include_value=False,
    finance_only=False,
    growth_only=False,
):
    include_value = include_value or growth_only
    include_caps = include_caps or include_value
    codes = sorted(pool)
    tag = hashlib.sha256(" ".join(codes).encode()).hexdigest()[:16]
    folder = root / tag
    folder.mkdir(exist_ok=True, parents=True)
    # At most 600 days old and at least one year since initial publication.
    quarters = pd.date_range(
        dates[positions[0]] - pd.DateOffset(days=600),
        dates[-1] - pd.DateOffset(years=1),
        freq=pd.offsets.QuarterEnd(),
    )
    flow_dates = dates[np.asarray(positions) - 2]
    jobs = [(FINANCE, d) for d in quarters]
    if not (finance_only or growth_only):
        jobs.extend((FLOW, d) for d in flow_dates)
    if include_caps and not finance_only:
        jobs.extend((CAP, d) for d in flow_dates)

    def one(job):
        report, stamp = job
        day = str(stamp.date())
        extra = EXTRA_FIELDS.get(report, ()) if include_value else ()
        prefix = "v41-" if extra else ""
        path = folder / f"{prefix}{report}-{day}.json"
        if finance_only and not path.exists() and (offline or not force):
            # V4.1 cache includes the same as-of fields plus extra financial columns.
            extended = folder / f"v41-{report}-{day}.json"
            if extended.exists():
                path = extended
        cached = path.exists() and (offline or not force)
        if cached:
            records = json.loads(path.read_text(encoding="utf8"))
        else:
            if offline:
                raise ValueError(f"缺少财报、融资或市值缓存 {path}，请先联网运行")
            records = []
            for i in range(0, len(codes), 250):
                chunk = codes[i : i + 250]
                records.extend(
                    request(report, day, chunk, extra)
                    if extra
                    else request(report, day, chunk)
                )
        frame = normalize(report, day, codes, records, extra)
        if growth_only and report == FINANCE:
            frame["reported"] = pd.to_datetime(
                [r["NOTICE_DATE"] for r in records]
            ).normalize()
        if not cached:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf8")
            tmp.replace(path)
        return frame

    with ThreadPoolExecutor(3) as executor:
        frames = list(executor.map(one, jobs))
    financials = pd.concat(frames[: len(quarters)], ignore_index=True)
    if finance_only:
        return financials
    if growth_only:
        return financials, pd.concat(frames[len(quarters) :], ignore_index=True)
    end = len(quarters) + len(flow_dates)
    flows = pd.concat(frames[len(quarters) : end], ignore_index=True)
    if include_caps:
        return financials, flows, pd.concat(frames[end:], ignore_index=True)
    return financials, flows
