"""V3.7 daily update and research. Never load V1 pickle files or account state."""

import argparse
import csv
import datetime as dt
import json
import re
import sys
import subprocess
import webbrowser
from pathlib import Path
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import market_sources as sources
import history
import quality_data
from quality import signal_positions
from dual import STEP
from market_sources import INDEX, PRICES, FIELDS, PROVIDERS
from research import ROOT, prepare, run, write_report

DAYS = 1061
SCOPE = {
    "sample": "固定百股样本",
    "zz500": "中证 500 当前成分股",
    "all": "当前全 A 清单",
    "hs300": "沪深 300 当前成分股",
    "etf2023": "510300 ETF 2023 年中报固定名单",
    "history": "510300 ETF 披露滚动名单",
    "quality": "510300 ETF 滚动名单 · 财报与融资验证",
    "quality500": "510500 ETF 年报固定名单 · 财报与融资验证",
    "style": "510300 ETF 滚动名单 · 市值风格与止损",
    "style500": "510500 ETF 固定名单 · 市值风格与止损",
}
INDEX_POOLS = {"zz500": ("000905", 500), "hs300": ("000300", 300)}
CHINA = dt.timezone(dt.timedelta(hours=8))


def cutoff(now):
    local = now.astimezone(CHINA)
    return local.date() - dt.timedelta(days=local.time() < dt.time(15, 15))


def limit(code):
    if code.startswith("bj"):
        return 0.30
    return 0.20 if code.startswith(("sz30", "sh68")) else 0.10


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def frozen_etf():
    """Index holdings only (section 7.3.1), published on 2023-08-31."""
    with (ROOT / "data/etf510300-20230630.csv").open(encoding="utf8") as f:
        codes = [r["code"] for r in csv.DictReader(f)]
    if len(codes) != 300 or len(set(codes)) != 300:
        raise ValueError("2023 年中报固定名单不完整")
    return codes


def members(folder, scope, offline, session, force=False):
    reuse = True
    if scope == "sample":
        with (ROOT / "data/sample100.csv").open(encoding="utf8") as f:
            pool = {
                s: r["industry"] for r in csv.DictReader(f) for s in r["codes"].split()
            }
        if len(pool) != 100:
            raise ValueError("固定样本清单不完整")
    else:
        path = folder / f"{scope}-{session}.json"
        reuse = offline or (not force and path.is_file())
        if reuse:
            pool = json.loads(path.read_text(encoding="utf8"))
        elif scope in INDEX_POOLS:
            pool = sources.index_members(*INDEX_POOLS[scope], session)
        else:
            pool = sources.universe()
            if scope == "etf2023":
                pool = {code: pool.get(code, "") for code in frozen_etf()}
        if scope == "etf2023" and set(pool) != set(frozen_etf()):
            raise ValueError("固定名单与缓存不一致，请全量刷新")
    if not pool or not all(
        re.fullmatch(r"(?:sh|sz|bj)\d{6}", s) and s != INDEX and isinstance(g, str)
        for s, g in pool.items()
    ):
        raise ValueError("股票池格式异常")
    if scope in INDEX_POOLS and len(pool) != INDEX_POOLS[scope][1]:
        raise ValueError("指数成分数量异常")
    covered = sum(bool(g.strip()) for g in pool.values())
    if covered < 0.95 * len(pool):
        raise ValueError(
            f"唯一行业标签仅覆盖 {covered}/{len(pool)}，未满 95%，请在收盘后重试。原清单保持不变"
        )
    if not reuse:
        save(path, json.dumps(pool, ensure_ascii=False))
    return pool


# AN202504181658602166. The delisting session had no price limit.
# Confirm both observed closes before accepting this one discontinuity.
REOPEN = pd.Timestamp("2025-04-28")


def validate(d, code, *, partial=False, historical=False):
    if (
        d.empty
        or not d.index.is_unique
        or not d.index.is_monotonic_increasing
        or d.index.hasnans
        or not d.index.equals(d.index.normalize())
        or (d.index.dayofweek >= 5).any()
    ):
        raise ValueError("缺少日线、日期重复或非交易日")
    if (
        not np.isfinite(d[FIELDS]).all().all()
        or (d[PRICES] <= 0).any().any()
        or (d.volume < 0).any()
    ):
        raise ValueError("价格或成交量异常")
    if (d.high < d[["open", "low", "close"]].max(axis=1)).any() or (
        d.low > d[["open", "close"]].min(axis=1)
    ).any():
        raise ValueError("高低价与开收盘冲突")
    # Screening heuristic. A large legal move can also trigger a review.
    large = d.close.pct_change(fill_method=None).abs().gt(limit(code) + 0.01)
    if code != INDEX and len(d) < DAYS and not partial:
        large.iloc[:5] = False  # 新股上市前五日可能无涨跌幅限制
    if historical and code == "sz300630" and REOPEN in d.index:
        i = d.index.get_loc(REOPEN)
        if (
            i > 0
            and d.index[i - 1] == pd.Timestamp("2025-03-21")
            and np.allclose(d.close.iloc[i - 1 : i + 1], [2.49, 0.65], atol=0.0001)
        ):
            large.loc[REOPEN] = False
    if large.any():
        raise ValueError(f"{large.idxmax().date()} 异常跳价，请核对复权与交易规则")


def refresh(folder, code, end, fetch, force=False, historical=False):
    """Keep adjusted series coherent across dividends. Replace only verified files."""
    path = folder / (code + ".csv")
    old = None
    if path.is_file():
        try:
            old = pd.read_csv(
                path,
                index_col="date",
                parse_dates=["date"],
                float_precision="round_trip",
            )
            validate(old, code, historical=historical)
        except (ValueError, TypeError, KeyError, AttributeError):
            if not force:
                raise
            old = None
    if old is not None:
        if old.index[-1].date() > end:
            raise ValueError("缓存含未来日期，请检查系统时钟")
        if code == INDEX and len(old) != DAYS and not force:
            raise ValueError("基准缓存记录不完整，请全量刷新")
        if not fetch or (not force and code != INDEX and old.index[-1].date() == end):
            return old, "缓存"
    if not fetch:
        raise ValueError("离线缓存不存在")
    mode = "全量"
    current = None
    if not force and old is not None and code != INDEX:
        n = (end - old.index[-1].date()).days + 8
        if n < DAYS:
            new = fetch(code, end, n)
            validate(new, code, partial=True, historical=historical)
            overlap = old.index.intersection(new.index)
            if (
                len(overlap) >= 3
                and old.index[-1] in overlap
                and old.loc[new.index[0] :].index.equals(overlap)
                and np.allclose(
                    old.loc[overlap, FIELDS],
                    new.loc[overlap, FIELDS],
                    rtol=1e-9,
                    atol=1e-9,
                )
            ):
                current = pd.concat([old.loc[old.index < new.index[0]], new]).tail(DAYS)
                mode = "增量"
            else:
                mode = "重叠期变化，已全量重取"
    if current is None:
        current = fetch(
            code, end, DAYS + int(end < dt.datetime.now(CHINA).date())
        ).tail(DAYS)
    validate(current, code, historical=historical)
    last = current.index[-1].date()
    if code == INDEX:
        if (
            len(current) < DAYS
            or last > end
            or (end - last).days > 12
            or current.index.to_series().diff().max().days > 13
        ):
            raise ValueError("中证 500 基准异常、过期或历史不足")
    elif last != end and not (historical and last < end):
        raise ValueError(f"末日缺价，最后记录 {last}")
    if code == INDEX and old is not None:
        shared = old.index[old.index >= current.index[0]]
        if not shared.isin(current.index).all():
            raise ValueError("基准缺少已有交易日，保留原缓存")
    if old is not None and (
        last < old.index[-1].date() or len(current) < 0.95 * len(old)
    ):
        raise ValueError("行情回退或记录数异常缩水，保留原缓存")
    save(path, current.to_csv(index_label="date"))
    return current, mode


def align(d, bench, code, sector, historical=False):
    if not sector:
        raise ValueError("无唯一行业标签")
    d = d.loc[bench.index[0] :].copy()
    if not d.index.isin(bench.index).all():
        raise ValueError("日期与基准冲突")
    if d.empty or (not historical and len(d) < 250):
        raise ValueError(f"历史仅 {len(d)} 条，未满 250 条")
    dates = bench.loc[d.index[0] :].index
    missing = dates.difference(d.index)
    if not historical and (len(missing) > 20 or dates[-1] in missing):
        raise ValueError(f"缺少 {len(missing)} 日或末日缺价")
    if len(missing):
        d = d.reindex(dates)
        # Valuation only. Never turn missing sessions into real trades.
        previous = d.close.ffill()
        for col in PRICES:
            d.loc[missing, col] = previous.loc[missing]
        d.loc[missing, "volume"] = 0
    d["code"], d["industry"] = code, sector
    d["benchmark"] = bench.reindex(dates)
    active = d.volume > 0
    move = d.close.pct_change(fill_method=None)
    bound = limit(code) - 0.002
    d["eligible"] = active & ((~dates.isin(missing)).cumsum() >= 250)
    d["buyable"] = active & (move < bound)
    d["sellable"] = active & (move > -bound)
    if historical and code == "sz300630":
        d.loc[dates >= REOPEN, ["eligible", "buyable"]] = False
        d.loc[dates == REOPEN, "sellable"] = active.loc[dates == REOPEN]
    return d.reset_index(), missing.strftime("%Y-%m-%d").tolist()


def download(
    folder,
    pool,
    bench,
    fetch,
    workers,
    force=False,
    audit_name="audit.json",
    timeline=None,
):
    end = bench.index[-1].date()

    def one(item):
        code, sector = item
        info = dict(code=code, industry=sector)
        try:
            historical = timeline is not None
            d, info["update"] = refresh(folder, code, end, fetch, force, historical)
            daily, info["gaps"] = align(d, bench, code, sector, historical)
            if historical:
                membership, labels, _, exits = timeline
                info["last"] = str(d.index[-1].date())
                info["industryChanges"] = max(
                    0,
                    int(labels[code].dropna().ne(labels[code].dropna().shift()).sum())
                    - 1,
                )
                if code in exits and d.index[-1] >= exits[code].day:
                    raise ValueError("终止结算必须晚于最后一条行情")
                daily = history.apply_history(
                    daily, membership[code], labels[code], exits.get(code)
                )
                info["industry"] = daily.industry.iloc[-1]
                info["settled"] = code in exits
                info["activeDays"] = int(daily.in_pool.sum())
            info["records"] = len(daily) - len(info["gaps"])
            return daily, info
        except Exception as exc:
            info["error"] = f"{type(exc).__name__} {str(exc)[:160]}"
            return None, info

    frames, details = [], []
    with ThreadPoolExecutor(workers) as executor:
        for i, (frame, info) in enumerate(executor.map(one, pool.items()), 1):
            if frame is not None:
                frames.append(frame)
            details.append(info)
            if i % 20 == 0 or i == len(pool):
                print(f"已检查 {i}/{len(pool)} 只，可用 {len(frames)} 只", flush=True)
    audit = dict(
        end=str(end),
        start=str(bench.index[0].date()),
        requested=len(pool),
        included=len(frames),
        gaps=sum(len(r.get("gaps", [])) for r in details),
        details=details,
    )
    save(folder / audit_name, json.dumps(audit, ensure_ascii=False, indent=2))
    if (timeline is not None and len(frames) != len(pool)) or len(frames) < max(
        30, 0.9 * len(pool)
    ):
        raise ValueError(f"有效股票不足，详见 {folder / audit_name}")
    return pd.concat(frames, ignore_index=True), audit


def generate(provider, scope, offline=False, force=False, history_dir=None):
    folder = ROOT / "data" / "market" / provider
    out = ROOT / "output" / "v37" / provider / scope
    label = PROVIDERS[provider] + " · " + SCOPE[scope]
    styled = scope in ("style", "style500")
    enhanced = styled or scope in ("quality", "quality500")
    if history_dir:
        label = (
            PROVIDERS[provider]
            + " · 自备历史名单"
            + (
                " · 市值风格与止损"
                if styled
                else " · 财报与融资验证" if enhanced else ""
            )
        )
        out = out / "custom"
    print(label, "离线回放" if offline else "正在获取股票清单与日线…", flush=True)
    now = dt.datetime.now(CHINA)
    with nullcontext(None) if offline else sources.feed(provider) as fetch:
        index, _ = refresh(folder, INDEX, cutoff(now), fetch, force)
        session = index.index[-1].date()
        if styled:
            large, _ = refresh(folder, sources.LARGE_INDEX, session, fetch, force)
            if not large.index.equals(index.index):
                raise ValueError("沪深 300 与基准日期不一致，请全量刷新")
        if scope == "etf2023" and index.index[300] < pd.Timestamp("2023-08-31"):
            raise ValueError("固定名单的披露日晚于回测起点，无法用于这段历史")
        timeline = None
        if scope == "history" or enhanced:
            default_dir = (
                history.BUILTIN.with_name("history500")
                if scope in ("quality500", "style500")
                else history.BUILTIN
            )
            timeline = history.timeline(history_dir or default_dir, index.index)
            pool = dict.fromkeys(timeline[0].columns, "历史行业")
        else:
            pool = members(folder, scope, offline, session, force)
        data, audit = download(
            folder,
            pool,
            index.close,
            fetch,
            4 if provider == "sina" else 1,
            force,
            scope + "-audit.json",
            timeline,
        )
    extra = None
    if enhanced:
        print("读取东方财富业绩报表和融资交易明细…", flush=True)
        extra = quality_data.load(
            folder.parent / "quality",
            pool,
            index.index,
            signal_positions(index.index, STEP),
            offline,
            force,
            include_caps=styled,
        )
    print(f"基准截至 {audit['end']}，计算策略及压力测试…", flush=True)
    prepared = prepare(data)
    rows = len(data)
    del data
    if timeline is not None:
        prepared["swaps"] = history.swap_schedule(timeline[3], prepared["volume"])
    if extra is not None:
        prepared["quality"] = extra[:2]
    if styled:
        prepared["style"] = (extra[2], large.close)
    result = run(prepared)
    if extra is not None:
        audit["quality"] = dict(
            reports=len(extra[0]),
            flows=len(extra[1]),
            signals=result["quality"]["history"],
            latest=result["quality"]["latest"],
        )
    if styled:
        audit["style"] = dict(
            index=sources.LARGE_INDEX,
            records=len(extra[2]),
            signals=result["style"]["history"],
            latest=result["style"]["latest"],
        )
    excluded = len(pool) - audit["included"]
    lag = (cutoff(now) - session).days
    stale = f"基准比日历截止日早 {lag} 天，请核对休市或数据延迟。" if lag > 0 else ""
    notice = (
        stale
        + f"基准为中证 500 价格指数。请求 {len(pool)} 只，剔除 {excluded} 只，{audit['gaps']} 个缺失股票交易日按前收估值并禁止交易。"
        "个股前复权，行业与板块规则近似回填，存在幸存者偏差，历史测算不代表未来收益"
    )
    if timeline is not None:
        members_by_day, labels, steps, exits = timeline
        stale_codes = [
            r["code"]
            for r in audit["details"]
            if r["last"] < audit["end"] and not r["settled"]
        ]
        audit["snapshots"] = steps
        audit["settlements"] = {
            c: dict(
                date=str(v.day.date()),
                source=v.source,
                **(
                    dict(successor=v.successor, ratio=v.value)
                    if v.successor
                    else dict(price=v.value)
                ),
            )
            for c, v in exits.items()
        }
        audit["unresolved"] = stale_codes
        coverage = (members_by_day & labels.notna()).sum(axis=1) / members_by_day.sum(
            axis=1
        )
        notice = (
            stale
            + f"中证 500 基准。{len(steps)} 份快照，最小行业覆盖 {coverage.min():.1%}。最近披露 {steps[-1]['published']}。{len(stale_codes)} 只末日缺价且无结算记录，按前收冻结估值。历史分类日期可能经过事后修订。"
        )
        note = (
            "按自备成分及行业日期回放。"
            if history_dir
            else "ETF 半年披露近似指数变动。行业按变更日次日可用假设，含 3 个手工标签。"
        )
        if scope in ("quality500", "style500"):
            note = "510500 ETF 2021 年报固定名单，行业以变更日代理披露日，含 15 个手工标签。"
        notice += note + "个股前复权，换股按整股向下取整，历史表现不代表未来收益。"
        result["timeline"] = dict(
            snapshots=steps,
            unresolved=stale_codes,
            settlements=audit["settlements"],
            coverage=float(coverage.min()),
            note=note,
        )
    if extra is not None:
        notice += "财报至少延迟一年，融资指标滞后两日，仅反映融资交易。"
    if styled:
        notice += "流通市值滞后两日。止损触发后最早次日收盘模拟卖出。"
    audit.update(
        provider=provider, scope=scope, offline=offline, generated=now.isoformat()
    )
    result["demo"] = False
    result["source"] = dict(
        market=label + (" · 离线" if offline else " · 历史回测"),
        notice=notice,
        cache=False,
        excluded=excluded,
        stocks=audit["included"],
        days=len(prepared["close"]),
        rows=rows,
    )
    write_report(result, out)
    save(out / "audit.json", json.dumps(audit, ensure_ascii=False, indent=2))
    print(notice)
    for name, stat in result["stats"].items():
        print(f"{name}  年化 {stat['annual']:8.2%}  最大回撤 {stat['drawdown']:8.2%}")
    held_out = result["validation"]["test"]
    if held_out and held_out["days"] >= 252:
        print(f"留出段 {held_out['days']} 个收益日，按分界日持仓和现金继续")
        for name, row in held_out["metrics"].items():
            print(f"{name}  年化 {row['annual']:8.2%}  最大回撤 {row['drawdown']:8.2%}")
    return out / "index.html"


def choose(prompt, options):
    for i, label in enumerate(options, 1):
        print(f"  {i}  {label}")
    answer = input(prompt + "（回车默认 1） ").strip() or "1"
    if answer not in [str(i) for i in range(1, len(options) + 1)]:
        raise ValueError("选项无效")
    return int(answer) - 1


def schedule(provider, scope, remove=False):
    """Opt-in local task. Never register during updates, tests or installation."""
    if sys.platform != "win32":
        raise ValueError("自动更新菜单适用于 Windows，其他平台可定时运行 --no-open")
    # Preserve task names so upgrades can also remove V3.3 schedules.
    name = f"AlphaForge-V33-{provider}-{scope}"
    command = subprocess.list2cmdline(
        [
            sys.executable,
            str(ROOT / "market.py"),
            "--provider",
            provider,
            "--scope",
            scope,
            "--no-open",
        ]
    )
    if remove:
        action = ["/Delete", "/TN", name, "/F"]
        prompt = f"删除本机任务 {name}"
    else:
        action = [
            "/Create",
            "/TN",
            name,
            "/TR",
            command,
            "/SC",
            "WEEKLY",
            "/D",
            "MON,TUE,WED,THU,FRI",
            "/ST",
            "17:30",
            "/IT",
        ]
        prompt = f"创建本机任务 {name}，在每周一至周五本机时间 17:30 更新并回测"
    if input(prompt + "？输入 Y 确认，其他键取消 ").strip().upper() == "Y":
        subprocess.run(["schtasks.exe", *action], check=True)
        input("任务设置已完成，回车退出。")


def main():
    cli = argparse.ArgumentParser(description="AlphaForge V3.7 · 真实行情与研究报告")
    cli.add_argument("--provider", choices=PROVIDERS, default="sina")
    cli.add_argument("--scope", choices=SCOPE, default="sample")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="仅读取行情缓存")
    mode.add_argument("--force", action="store_true", help="忽略缓存并重新下载")
    cli.add_argument("--no-open", action="store_true", help="只生成，不启动浏览器")
    cli.add_argument(
        "--history-dir",
        type=Path,
        help="自备历史成分、行业和可选现金结算和换股文件的目录",
    )
    args = cli.parse_args()
    if args.history_dir and args.scope not in ("history", "quality", "style"):
        cli.error("--history-dir 仅限 --scope history、quality 或 style")
    if len(sys.argv) == 1:
        print("\nAlphaForge V3.7  ·  历史研究，不连接交易账户\n")
        choice = choose(
            "请选择",
            [
                "一键更新并回测百股样本（新浪）",
                "选择范围与行情源",
                "离线回测缓存",
                "强制重新下载并回测",
                "设置 Windows 定时更新",
                "取消 Windows 定时更新",
            ],
        )
        if choice:
            args.scope = list(SCOPE)[choose("范围", list(SCOPE.values()))]
            args.provider = list(PROVIDERS)[
                choose("个股及指数行情源", list(PROVIDERS.values()))
            ]
            if choice in (4, 5):
                return schedule(args.provider, args.scope, remove=choice == 5)
            args.offline, args.force = choice == 2, choice == 3
    page = generate(
        args.provider, args.scope, args.offline, args.force, args.history_dir
    )
    if not args.no_open:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"未生成新报告。{type(exc).__name__} {exc}", file=sys.stderr)
        print(
            "请检查网络、交易日期及 data/market 内的检查记录，或换源重试。不会改用合成数据。",
            file=sys.stderr,
        )
        sys.exit(1)
