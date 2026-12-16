"""Disclosure-dated universes. Never infer eligibility from presence in today's universe."""

import re
from typing import NamedTuple
from pathlib import Path

import numpy as np
import pandas as pd

from market_sources import INDEX, LARGE_INDEX, PRICES

BUILTIN = Path(__file__).resolve().parent / "data" / "history"


class Exit(NamedTuple):
    day: pd.Timestamp
    value: float
    source: str
    successor: str = ""


def events(path, dates, keys):
    """Only act after publication and on/after effective date, using actual sessions."""
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ["published", "effective", "source", *keys]
    if (
        data.empty
        or not set(required).issubset(data)
        or any(data[key].str.strip().eq("").any() for key in required)
    ):
        raise ValueError(f"{path.name} 缺字段或存在空值")
    if "code" in data and not data.code.str.fullmatch(r"(sh|sz|bj)\d{6}").all():
        raise ValueError(f"{path.name} 代码格式错误")
    pub = pd.to_datetime(data.published, format="%Y-%m-%d")
    eff = pd.to_datetime(data.effective, format="%Y-%m-%d")
    if pub.isna().any() or eff.isna().any():
        raise ValueError(f"{path.name} 日期缺失")
    # Pre-window changes must be ordered by the original information dates.
    data["available"] = np.maximum(
        pub.to_numpy() + np.timedelta64(1, "D"), eff.to_numpy()
    )
    by = (["code"] if "code" in data else []) + ["available"]
    if data.duplicated(by).any():
        raise ValueError(f"{path.name} 同日存在冲突记录")
    return data.loc[data.available <= dates[-1]].sort_values("available")


def timeline(folder, dates):
    records = events(folder / "members.csv", dates, ["codes"])
    rows = []
    for rec in records.itertuples():
        codes = rec.codes.split()
        if (
            len(codes) != len(set(codes))
            or len(codes) < 30
            or any(
                not re.fullmatch(r"(sh|sz|bj)\d{6}", c) or c in (INDEX, LARGE_INDEX)
                for c in codes
            )
        ):
            raise ValueError("历史成分表代码重复、格式错误或不足 30 只")
        rows.append(dict.fromkeys(codes, True))
    if not rows or records.available.min() > dates[0]:
        raise ValueError("历史成分表没有覆盖预热起点")
    membership = pd.DataFrame(rows, index=records.available).eq(True)
    membership = membership.reindex(dates, method="ffill").sort_index(axis=1)
    # Collapse snapshots before the first session; never fill backwards.
    steps = []
    for rec in records.itertuples():
        i = int(dates.searchsorted(rec.available))
        if steps and steps[-1]["start"] == str(dates[i].date()):
            steps.pop()
        steps.append(
            dict(
                start=str(dates[i].date()),
                published=rec.published,
                effective=rec.effective,
                source=rec.source,
            )
        )
    prev = set()
    for step in steps:
        current = membership.loc[step["start"]]
        names = set(current.index[current])
        step.update(
            count=len(names),
            added=sorted(names - prev) if prev else [],
            removed=sorted(prev - names),
        )
        prev = names
    membership = membership.loc[:, membership.any()]
    changes = events(folder / "industries.csv", dates, ["code", "industry"])
    labels = changes.pivot(index="available", columns="code", values="industry").ffill()
    labels = labels.reindex(index=dates, method="ffill").reindex(
        columns=membership.columns
    )
    coverage = (membership & labels.notna()).sum(axis=1) / membership.sum(axis=1)
    if coverage.min() < 0.95:
        raise ValueError("至少一个交易日历史行业覆盖不足 95%，禁止使用当前行业回填")
    settlement = {}
    for filename, fields in [
        ("settlements.csv", ["price"]),
        ("swaps.csv", ["ratio", "successor"]),
    ]:
        if not (folder / filename).exists():
            continue
        records = events(folder / filename, dates, ["code", *fields])
        for rec in records.itertuples():
            if rec.code not in membership:
                continue
            value = float(getattr(rec, fields[0]))
            new = getattr(rec, "successor", "")
            if rec.code in settlement or not np.isfinite(value) or value <= 0:
                raise ValueError("终止结算重复或金额、换股比例异常")
            if new and (new not in membership or new == rec.code):
                raise ValueError("换股承接代码必须为名单并集中的另一只股票")
            settlement[rec.code] = Exit(
                dates[dates.searchsorted(rec.available)], value, rec.source, new
            )
    for event in settlement.values():
        if (
            event.successor in settlement
            and settlement[event.successor].day <= event.day
        ):
            raise ValueError("换股承接股票已终止交易")
    return membership, labels, steps, settlement


def swap_schedule(exits, volume):
    schedule = {}
    for code, event in exits.items():
        new = event.successor
        if new:
            if not volume.at[event.day, new] > 0:
                raise ValueError(f"{new} 换股上市日缺少有效行情")
            schedule.setdefault(event.day, []).append((code, new, event.value))
    return schedule


def apply_history(daily, member, sector, settlement=None):
    """Keep former members available for liquidation, including during suspensions."""
    dates = pd.DatetimeIndex(daily.date)
    active = member.loc[dates].to_numpy() & sector.loc[dates].notna().to_numpy()
    daily["industry"] = sector.loc[dates].fillna("未知").to_numpy()
    daily["settled"] = False
    if settlement and not settlement.successor:
        when, value = settlement.day, settlement.value
        if when not in dates or daily.loc[daily.date >= when, "volume"].gt(0).any():
            raise ValueError("终止结算日期与交易记录冲突")
        daily.loc[daily.date >= when, PRICES] = value
        daily.loc[daily.date == when, "settled"] = True
        active &= dates < when
    daily["in_pool"] = active & daily.volume.gt(0)
    daily["buyable"] &= daily.in_pool
    daily["eligible"] &= daily.in_pool
    return daily
