"""Rolling V3 comparisons. Never reads or writes the simulation account."""

import argparse
import datetime as dt
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

import allocation
import blend
import sector_cycle
import recovery
import learning
import focus
import growth
import shield
import flow
import retention
import regime_mix
import neutral
import expectations
import risk_budget
import defense
import quality
import outlook
import style
from costs import fee_of
from diagnostics import (
    adaptive_frame,
    adaptive_weights,
    annual_windows,
    factor_report,
    matured_ic,
    rebalance_review,
    risk_profile,
    rotation,
    selection_reasons,
)
from briefing import daily_report
from trend import rotation_plan, validation_report
from validation import cache_history, periods
from dual import CFG, ROOT, V3, STEP, RF, RISK, demo, prepare, portfolio, scores


def settle(p, i, held, cash, loadings=None):
    """Apply cash payouts and exchange whole shares before rebalancing."""
    day = p["close"].index[i]
    for code in p.get("settlements", {}).get(day, ()):
        if code in held:
            cash += held.pop(code) * p["close"].at[day, code]
    for old, new, ratio in p.get("swaps", {}).get(day, ()):
        if old in held:
            shares = int(int(held.pop(old)) * Decimal(str(ratio)))
            if shares:
                held[new] = held.get(new, 0) + shares
                if loadings is not None:
                    loadings.setdefault(new, loadings[old])
    return cash


def execute(p, i, plan, held, cash, extra_bps=0, *, trim=False, buy_only=False):
    """T+1 close. Sell first; locked inventory uses both cash and exposure headroom."""

    def charge(amount, side):
        return fee_of(amount, side) + amount * extra_bps / 10000

    prices = p["close"].iloc[i]
    industry = p["industry"].iloc[i]
    if prices.reindex(held).isna().any():
        raise ValueError(f"持仓缺价，停止回测 {prices.name}")
    equity = cash + sum(prices[s] * q for s, q in held.items())
    # A proportional trim reconstructs shares from weights. Do not round
    # 599.9999999999999 down an extra lot, or change legacy order sizing.
    epsilon = 1e-9 if trim else 0.0
    target = {
        s: int((equity * w / prices[s] + epsilon) // 100) * 100
        for s, w in plan.weight.items()
        if pd.notna(prices[s])
    }
    turnover = fees = 0.0
    for s, q in ([] if buy_only else list(held.items())):
        sell = max(0, q - target.get(s, 0))
        if sell and p["sellable"].iat[i, prices.index.get_loc(s)]:
            amount = sell * prices[s]
            fee = charge(amount, "sell")
            cash += amount - fee
            fees += fee
            turnover += amount
            held[s] -= sell
            if not held[s]:
                del held[s]
    for s, q in target.items():
        if buy_only and s not in held:
            continue
        if not p["buyable"].iat[i, prices.index.get_loc(s)]:
            continue
        used = sum(prices[k] * n for k, n in held.items() if industry[k] == industry[s])
        room = min(
            cash - equity * (1 - plan.weight.sum()),
            equity * RISK["industry_cap"] - used,
            equity * RISK["max_pos_weight"] - held.get(s, 0) * prices[s],
        )
        buy = min((q - held.get(s, 0)) // 100, int(room / prices[s] // 100)) * 100
        while buy > 0 and buy * prices[s] + charge(buy * prices[s], "buy") > cash:
            buy -= 100
        if buy > 0:
            amount = buy * prices[s]
            fee = charge(amount, "buy")
            cash -= amount + fee
            fees += fee
            turnover += amount
            held[s] = held.get(s, 0) + buy
    return cash, fees, turnover / equity / 2


def stats(nav, bench):
    r = nav.pct_change().dropna()
    b = bench.pct_change().dropna()
    active = r - b
    annual = nav.iloc[-1] ** (252 / len(r)) - 1
    dd = (nav / nav.cummax() - 1).min()

    def ratio(a, sigma):
        return float(a / sigma) if sigma > 1e-10 else None

    beta = ratio(r.cov(b), b.var())
    return dict(
        annual=annual,
        drawdown=dd,
        excess=annual - (bench.iloc[-1] ** (252 / len(r)) - 1),
        sharpe=ratio((r.mean() - RF) * np.sqrt(252), r.std()),
        ir=ratio(active.mean() * np.sqrt(252), active.std()),
        calmar=ratio(annual, -dd),
        beta=beta,
        alpha=None if beta is None else (r.mean() - RF - beta * (b.mean() - RF)) * 252,
        wins=float((r > 0).mean()),
    )


def stop_day(p, i, plan, held, cash, stops, extra_bps=0, signal=None):
    if isinstance(plan, outlook.Buffered):
        # Use yesterday's actual inventory before today's swaps or stop fills.
        plan = plan.select(stops.previous, stops.pending)
    cash, fees, turn, blocked = stops.before_trade(p, i, held, cash, extra_bps)
    adding = signal is not None and signal["action"] == "补仓"
    if adding:
        plan = recovery.top_up(
            held, stops.previous, blocked, p["eligible"].iloc[i - 1], signal["budget"]
        )
    elif signal is not None:
        plan = defense.target(plan, signal, held, p["close"].iloc[i], cash)
    if plan is not None:
        if blocked:
            plan = plan.drop(index=list(blocked), errors="ignore")
        cash, paid, turnover = execute(
            p,
            i,
            plan,
            held,
            cash,
            extra_bps,
            trim=signal is not None and signal["action"] == "减仓",
            buy_only=adding,
        )
        if adding:
            signal["bought"] = float(2 * turnover)
        fees += paid
        turn += turnover
    stops.observe(p, i, held)
    return cash, fees, turn


def reduce_exposure(p, i, held, cash, extra_bps=0):
    """Only sell. Recheck the cap at execution prices after corporate actions."""
    signal = dict(budget=0.1, action="减仓")
    plan = defense.target(None, signal, held, p["close"].iloc[i], cash)
    if plan is None:
        return cash, 0.0, 0.0
    return execute(p, i, plan, held, cash, extra_bps, trim=True)


def stress(
    p,
    plans,
    start,
    cash0,
    extra_bps,
    bands=None,
    controller=None,
    *,
    capture=False,
    track_turnover=False,
    pd_rosters=None,
    exits=None,
):
    """Re-execute identical signals, recomputing affordability, lots and fees."""
    if controller and bands is None:
        raise ValueError("防御回放需要单股止损阈值")
    held, cash, fees = {}, cash0, 0.0
    turnover = 0.0
    nav = [1.0]
    stops = style.Stops(bands) if bands is not None else exits
    for i in range(start + 1, len(p["close"])):
        plan = plans.get(i - 1)
        trim = (
            shield.should_trim(plan, 1 - cash / (nav[-1] * cash0))
            if plan is shield.CHECK_TRIM
            else False
        )
        if isinstance(
            plan,
            (focus.Buffer, retention.Buffer, regime_mix.Allocation, neutral.Selection),
        ):
            plan = plan.select(held)
            if pd_rosters is not None:
                pd_rosters.capture(extra_bps, i - 1, plan)
        cash = settle(p, i, held, cash)
        if stops is not None:
            signal = (
                controller.signal(i - 1, nav, i - 1 in plans) if controller else None
            )
            cash, paid, change = stop_day(
                p, i, plans.get(i - 1), held, cash, stops, extra_bps, signal
            )
            fees += paid
            turnover += change
        elif plan is shield.CHECK_TRIM:
            if trim:
                cash, paid, change = reduce_exposure(p, i, held, cash, extra_bps)
                fees += paid
                turnover += change
        elif i - 1 in plans:
            cash, paid, change = execute(p, i, plan, held, cash, extra_bps)
            fees += paid
            turnover += change
        px = p["close"].iloc[i]
        value = cash + sum(px[k] * n for k, n in held.items())
        if not np.isfinite(value):
            raise ValueError(f"压力测试持仓缺价 {px.name}")
        if controller:
            controller.observe(signal, px.name, cash, value)
        nav.append(value / cash0)
    nav = np.array(nav)
    result = dict(
        bps=extra_bps,
        total=nav[-1] - 1,
        drawdown=(nav / np.maximum.accumulate(nav) - 1).min(),
        fees=fees,
    )
    if track_turnover:
        result["turnover"] = turnover
    if capture:
        result["nav"] = nav.tolist()
        result["unpriced"] = [code for code in held if p["volume"].iloc[-1][code] == 0]
    return result


def read_holdings(path, cash, prices):
    data = pd.read_csv(path, dtype={"code": str})
    if not {"code", "shares"}.issubset(data):
        raise ValueError("持仓文件需要 code 和 shares 两列")
    if not np.isfinite(cash) or cash < 0:
        raise ValueError("现金必须为非负数")
    codes = data.code.str.strip()
    shares = pd.to_numeric(data.shares, errors="raise")
    if (
        codes.isna().any()
        or codes.duplicated().any()
        or not np.isfinite(shares).all()
        or (shares <= 0).any()
        or (shares % 1 != 0).any()
        or data.empty
    ):
        raise ValueError("持仓代码不可缺失或重复，股数必须为正整数")
    if (shares > 2**53 - 1).any():
        raise ValueError("持仓股数超出有效范围")
    if prices.reindex(codes).isna().any():
        raise ValueError("持仓代码与行情不匹配或缺少最新收盘价")
    return dict(zip(codes, shares.astype(int))), cash


def run(p, baseline=None, *, target=0.20, holdings=None):
    dates = p["close"].index
    start = 300  # 预热后首次在索引 300 的收盘时生成目标。
    signals = {t: scores(p, t) for t in quality.signal_positions(dates, STEP)[:-1]}
    ic = matured_ic(p["close"], signals)
    weights = {t: adaptive_weights(ic, t) for t in signals}
    first_active = next((t for t, v in weights.items() if v.nunique() > 1), None)
    snapshots = []
    paths = {}
    reports = {}
    bench = (
        (1 + p["market"].iloc[start + 1 :])
        .cumprod()
        .reindex(dates[start:], fill_value=1.0)
    )
    if baseline is not None:
        base = baseline.reindex(bench.index)
        if not np.isfinite(base).all() or (base <= 0).any():
            raise ValueError("原版净值须覆盖整个比较窗口且为正数")
        paths["A"] = base / base.iloc[0]
        reports["A"] = stats(paths["A"], bench)
    cash0 = CFG["backtest"]["start_cash"]
    stress_cases = {}
    rotations = {t: rotation_plan(p, t, frame) for t, frame in signals.items()}
    exposure = []
    if p.get("recovery") and not p.get("sector_rotation"):
        raise ValueError("反转实验需要 DR 防御组")
    if p.get("sector_rotation") and not p.get("blend"):
        raise ValueError("行业轮动需要完整的 QF 组数据")
    if p.get("blend") and not p.get("defense"):
        raise ValueError("动态组合需要 T 和 U 的完整信号")
    enhanced = "quality" in p
    experiments = (
        {t: quality.plans(p, t, frame) for t, frame in signals.items()}
        if enhanced
        else {}
    )
    parts = {}
    frame = scores(p, len(dates) - 1, contributions=parts)
    extra = ("K", "L", "M") if enhanced else ()
    trend_i, trend_j, trend_risk = rotation_plan(p, len(dates) - 1, frame)
    study = None
    guard = None
    keep = retention.Study() if p.get("retention") else None
    regimes_study = regime_mix.Study() if p.get("regime_mix") else None
    neutral_study = neutral.Study() if p.get("neutral") else None
    expect_study = expectations.Study() if p.get("expect") else None
    sizing = risk_budget.Study(p) if p.get("risk_budget") else None
    if sizing and not expect_study:
        raise ValueError("个股风险预算需要 PD 选股名单")
    if expect_study and not neutral_study:
        raise ValueError("业绩预告实验需要 R50 和 NC 对照")
    if neutral_study and not regimes_study:
        raise ValueError("行业配额需要市场状态与双策略数据")
    if regimes_study and (not keep or "shield" not in p):
        raise ValueError("双策略分配需要前 50 名保留和双指数行情")
    if keep and (
        "growth" not in p
        or "focus" not in p
        or not set(retention.FINANCIALS) <= set(p["focus"])
    ):
        raise ValueError("持仓保留需要 GQ 和完整的盈利质量字段")
    participation = flow.Study() if p.get("flow") else None
    if participation and not {"growth", "high", "low"} <= p.keys():
        raise ValueError("量价实验需要 GQ 和最高最低价")
    if "shield" in p:
        if "growth" not in p:
            raise ValueError("质量成长防御需要 GQ 组合")
        guard = shield.Study(p, start)
    if "growth" in p and "focus" not in p:
        raise ValueError("成长实验需要财报")
    if "focus" in p:
        risks = {t: v[2] for t, v in rotations.items()}
        risks[len(dates) - 1] = trend_risk
        study = focus.Study(p, risks)
        extra += focus.BOOKS
        if "growth" in p:
            growth_plans, growth_report = growth.rolling(
                p,
                signals,
                frame,
                risks,
                protection=guard,
                participation=participation,
                retention=keep,
                mix=regimes_study,
                neutral=neutral_study,
                expect=expect_study,
            )
            extra += growth.BOOKS
            if expect_study:
                extra += expectations.BOOKS
            if neutral_study:
                extra += neutral.BOOKS
            if regimes_study:
                extra += regime_mix.BOOKS
            if keep:
                extra += retention.BOOKS
            if participation:
                extra += flow.BOOKS
            if guard:
                guard.schedule()
                extra += shield.BOOKS
    if p.get("learning") or study:
        learned, learning_report = learning.rolling(p, signals, frame, study=study)
        extra += learning.BOOKS
    styled = enhanced and "style" in p
    stop_books = {}
    if p.get("defense") and not (styled and "guidance" in p):
        raise ValueError("防御回放需要完整的 T 组数据")
    states = (
        defense.environments(p, start)
        if p.get("defense") or "allocation" in p
        else None
    )
    guarded_states = (
        sector_cycle.environments(p, states) if p.get("sector_rotation") else None
    )
    recovery_states = (
        recovery.environments(p, guarded_states) if p.get("recovery") else None
    )
    if recovery_states:
        for books, _ in experiments.values():
            books.update(recovery.plans(books["DR"]))
    mix = allocation.rolling(p, signals, ic, states) if "allocation" in p else {}
    if mix:
        extra += allocation.BOOKS
    protection = {}
    reference_exposure = []
    if styled:
        extra += ("N", "O", "P", "Q")
        bands = style.thresholds(p["ret"])
        stopped = ("P", "Q")
        if "guidance" in p:
            extra += ("R", "S", "T")
            stopped += ("R", "S", "T")
            if p.get("defense"):
                extra += defense.BOOKS
                stopped += defense.BOOKS
                if p.get("blend"):
                    extra += blend.BOOKS
                    stopped += blend.BOOKS
        if guarded_states:
            extra += sector_cycle.BOOKS
            stopped += sector_cycle.BOOKS
        if recovery_states:
            extra += recovery.BOOKS
            stopped += recovery.BOOKS
        stop_books = {key: style.Stops(bands) for key in stopped}
    if sizing:
        # PD executes first, so each cost scenario supplies its own common roster.
        extra += risk_budget.BOOKS
        stop_books.update({k: sizing.exits(k) for k in risk_budget.EXITS})
    for name in [*V3["portfolios"], "I", "J", *extra]:
        controller = None
        if name in recovery.RESPONSIVE:
            controller = defense.Controller(name, recovery_states)
        elif name in (*sector_cycle.GUARDED, "LD"):
            controller = defense.Controller(name, guarded_states)
        elif name in (*defense.BOOKS, *blend.BOOKS, *sector_cycle.BOOKS):
            controller = defense.Controller(name, states)
        if name in risk_budget.BOOKS:
            plans = sizing.plans(name, 0)
        elif name in expectations.BOOKS:
            plans = expect_study.plans[name]
        elif name in neutral.BOOKS:
            plans = neutral_study.plans[name]
        elif name in regime_mix.BOOKS:
            plans = regimes_study.plans[name]
        elif name in retention.BOOKS:
            plans = keep.plans[name]
        elif name in flow.BOOKS:
            plans = participation.plans[name]
        elif name in shield.BOOKS:
            plans = guard.plans[name]
        elif name in growth.BOOKS:
            plans = {t: books[name] for t, books in growth_plans.items()}
        elif name in focus.BOOKS:
            plans = {t: books[name] for t, books in study.plans.items()}
        elif name in learning.BOOKS:
            plans = {t: choices[name] for t, choices in learned.items()}
        elif name in allocation.BOOKS:
            plans = {t: pair[0][name] for t, pair in mix.items()}
        elif name in extra:
            plans = {
                t: pair[0]["T" if name in defense.BOOKS else name]
                for t, pair in experiments.items()
            }
        elif name in ("I", "J"):
            idx = 0 if name == "I" else 1
            plans = {t: value[idx] for t, value in rotations.items()}
        else:
            plans = {
                t: portfolio(
                    adaptive_frame(frame, weights[t]) if name == "H" else frame,
                    name,
                    p["timing"].votes.iloc[t],
                )
                for t, frame in signals.items()
            }
        held, cash, fees, turn = {}, cash0, 0.0, 0.0
        nav = [1.0]
        attribution = np.zeros(4)
        loadings = {}
        alerts = []
        high = 1.0
        for i in range(start + 1, len(dates)):
            cost = change = 0.0
            # Attribute only positions held overnight, using the preceding signal's betas.
            if name == "E":
                market = p["market"].iloc[i]
                for s, q in held.items():
                    prior = p["close"].at[dates[i - 1], s] * q / cash0
                    b, g = loadings[s]
                    systematic = RF + b * (market - RF)
                    peer = p["peer"].at[dates[i], s]
                    sector = g * (peer - market) if np.isfinite(peer) else 0.0
                    specific = p["ret"].at[dates[i], s] - systematic - sector
                    attribution[:3] += prior * np.array([systematic, sector, specific])
            review = keep is not None and name in retention.LIMITS and i - 1 in plans
            allocation_day = name in regime_mix.BOOKS and i - 1 in plans
            neutral_day = (
                neutral_study is not None and name in neutral.ALL and i - 1 in plans
            )
            expect_day = name in expectations.BOOKS and i - 1 in plans
            if allocation_day or expect_day or (neutral_day and name in neutral.BOOKS):
                buffered = plans[i - 1].select(held)
            if review:
                prior_codes = tuple(held)
                if name in retention.BOOKS:
                    buffered = plans[i - 1].select(held)
            if name == "FB" and i - 1 in plans:
                buffered = plans[i - 1].select(held)
                study.record(i - 1, held, buffered)
            trim = False
            if name == "QA":
                before_trim = 1 - cash / (nav[-1] * cash0)
                trim = shield.should_trim(plans.get(i - 1), before_trim)
            swaps = p.get("swaps", {}).get(dates[i], ())
            if name == "E" and swaps:
                px = p["close"].iloc[i]
                before = cash + sum(px[k] * n for k, n in held.items())
                cash = settle(p, i, held, cash, loadings)
                after = cash + sum(px[k] * n for k, n in held.items())
                attribution[2] += (after - before) / cash0
            else:
                cash = settle(p, i, held, cash)
            if name in stop_books:
                signal = (
                    controller.signal(i - 1, nav, i - 1 in plans)
                    if controller
                    else None
                )
                cash, cost, change = stop_day(
                    p, i, plans.get(i - 1), held, cash, stop_books[name], signal=signal
                )
                fees += cost
                turn += change
            elif trim:
                cash, cost, change = reduce_exposure(p, i, held, cash)
                fees += cost
                turn += change
            elif i - 1 in signals:
                plan = (
                    buffered
                    if name == "FB"
                    or name in retention.BOOKS
                    or allocation_day
                    or neutral_day
                    or expect_day
                    else plans[i - 1]
                )
                if name == "E":
                    old, previous_cash = held.copy(), cash
                cash, cost, change = execute(p, i, plan, held, cash)
                if name == "E":
                    snapshots.append((i, old, previous_cash, held.copy(), cash, cost))
                    loadings.update({s: (r.beta, r.sector) for s, r in plan.iterrows()})
                    attribution[3] -= cost / cash0
                fees += cost
                turn += change
            px = p["close"].iloc[i]
            value = cash + sum(px[k] * n for k, n in held.items())
            if not np.isfinite(value):
                raise ValueError(f"持仓缺价 {dates[i]}，请补全停牌估值或退市结算")
            if controller:
                controller.observe(signal, dates[i], cash, value)
            elif states and name == "T":
                reference_exposure.append(float(1 - cash / value))
            if sizing and name in risk_budget.ALL:
                regular = i - 1 in plans
                if name == "PD" and regular:
                    sizing.capture(0, i - 1, plan)
                sizing.record(name, i, held, cash, value, change, cost, regular)
            if expect_day:
                expect_study.record(
                    name, i - 1, dates, plan, cost, change, 1 - cash / value
                )
            if neutral_day:
                neutral_study.record(
                    p, name, i - 1, plan, held, cost, change, 1 - cash / value
                )
            if allocation_day:
                regimes_study.record(
                    name, i - 1, dates, plan, held, cost, change, 1 - cash / value
                )
            if review:
                keep.record(
                    name,
                    i - 1,
                    dates,
                    prior_codes,
                    plan,
                    held,
                    cost,
                    change,
                    1 - cash / value,
                )
            if guard and name in shield.ALL:
                guard.actual[name].append(float(1 - cash / value))
                if trim:
                    guard.record_trim(i, before_trim, change)
            if name == "GV" and i - 1 in plans:
                growth_report["history"][(i - 1 - start) // STEP].update(
                    executed=str(dates[i].date()),
                    held=len(held),
                    cash=float(cash / value),
                )
            if name == "P" and i - 1 in plans:
                experiments[i - 1][1]["style"].update(
                    executed=str(dates[i].date()), actual=float(1 - cash / value)
                )
            if name == "M" and i - 1 in plans:
                experiments[i - 1][1].update(
                    executed=str(dates[i].date()),
                    actual=float(1 - cash / value),
                    holdings=len(held),
                )
            if name == "J" and i - 1 in plans:
                exposure.append(
                    dict(
                        signal=str(dates[i - 1].date()),
                        executed=str(dates[i].date()),
                        actual=float(1 - cash / value),
                        **rotations[i - 1][2],
                    )
                )
            point = value / cash0
            high = max(high, point)
            risk = CFG["v1"]["risk"]
            if (
                point / nav[-1] - 1 <= risk["daily_loss_alert"]
                or point / high - 1 <= risk["drawdown_alert"]
            ):
                alerts.append(str(dates[i].date()))
            nav.append(point)
        if controller:
            protection[name] = controller.report(
                len(dates) - 1, nav, (len(nav) - 1) % STEP == 0
            )
        series = paths[name] = pd.Series(nav, index=bench.index)
        regimes = p["timing"].votes.shift(1).reindex(series.index)
        daily = series.pct_change()
        by_regime = {
            str(level): float((1 + daily[regimes == level]).prod() - 1)
            for level in range(4)
            if daily[regimes == level].notna().any()
        }
        reports[name] = dict(
            **stats(series, bench),
            fees=fees,
            turnover=turn,
            regime=by_regime,
            alerts=alerts,
        )
        if p.get("members") is not None:
            reports[name]["frozen"] = {
                code: float(q * px[code] / value)
                for code, q in held.items()
                if p["volume"].iloc[-1][code] == 0
            }
        if name in ("B", "E", "H", "I", "J", *extra) or (
            (enhanced or p.get("learning") or study) and name == "C"
        ):
            stress_cases[name] = [
                dict(
                    bps=0,
                    total=nav[-1] - 1,
                    drawdown=reports[name]["drawdown"],
                    fees=fees,
                )
            ]
            track_turnover = name in (
                *focus.BOOKS,
                *growth.BOOKS,
                *shield.BOOKS,
                *flow.BOOKS,
                *retention.BOOKS,
                *regime_mix.BOOKS,
                *neutral.BOOKS,
                *expectations.BOOKS,
                *risk_budget.BOOKS,
            )
            if track_turnover:
                stress_cases[name][0]["turnover"] = turn
            stress_cases[name].extend(
                stress(
                    p,
                    sizing.plans(name, bps) if name in risk_budget.BOOKS else plans,
                    start,
                    cash0,
                    bps,
                    (
                        bands
                        if name in stop_books and name not in risk_budget.EXITS
                        else None
                    ),
                    defense.Controller(name, controller.states) if controller else None,
                    track_turnover=track_turnover,
                    pd_rosters=sizing if name == "PD" else None,
                    exits=sizing.exits(name) if name in risk_budget.EXITS else None,
                )
                for bps in (5, 10, 20)
            )
        if sizing and name == "PD":
            risk_preview = expect_study.preview["PD"].select(held)
        if name in risk_budget.EXITS:
            sizing.finish(name, stop_books[name])
        if name in expectations.BOOKS:
            expect_study.finish(name, held)
        if name in neutral.BOOKS:
            neutral_study.finish(name, held)
        if name in regime_mix.BOOKS:
            regimes_study.finish(name, held)
        if keep and name in retention.LIMITS:
            keep.finish(name, held)
        if name == "FB":
            focus_report = study.report(held)
        if name == "E":
            last_held = held.copy()
            last_cash = cash
            pnl = attribution.tolist()
            if not np.isclose(sum(pnl), nav[-1] - 1):
                raise ValueError("收益归因与净值不平")
    paths["基准"] = bench
    comparison = None
    if first_active is not None:
        # Start at the signal close, just before the first adaptive execution.
        anchor = dates[first_active]

        def since(path):
            return path.loc[anchor:] / path.loc[anchor]

        comparison = {
            "start": str(anchor.date()),
            "days": len(dates) - 1 - first_active,
        }
        for key in ("E", "H"):
            sub = since(paths[key])
            comparison[key] = dict(
                **stats(sub, since(bench)), total=float(sub.iloc[-1] - 1)
            )
    latest = portfolio(frame, "E", p["timing"].votes.iloc[-1])
    adaptive = portfolio(
        adaptive_frame(frame, adaptive_weights(ic, len(dates) - 1)),
        "H",
        p["timing"].votes.iloc[-1],
    )
    trend_rows = trend_i.assign(scaled=trend_j.weight).reset_index(names="code")
    codes = list(latest.index)
    corr = p["ret"].iloc[-60:][codes].corr().fillna(0)
    risk = p["ret"].iloc[-60:][codes].cov().fillna(0) @ latest.weight
    contribution = latest.weight * risk
    latest["risk"] = (
        contribution / contribution.sum() if contribution.sum() > 0 else 0.0
    )
    prices = p["close"].iloc[-1]
    if holdings is not None:
        last_held, last_cash = holdings
    values = pd.Series(last_held, dtype=float).mul(prices.reindex(last_held))
    equity = values.sum() + last_cash
    before = risk_profile(p, values / equity)
    after = risk_profile(p, latest.weight)
    rotation_table = rotation(p)
    why = selection_reasons(latest, parts)
    orders = []
    for s in sorted(set(last_held) | set(codes)):
        shares = int(
            equity * latest.weight.get(s, 0) / prices[s] // 100
        ) * 100 - last_held.get(s, 0)
        if shares:
            orders.append(
                [
                    s,
                    shares,
                    fee_of(abs(shares) * prices[s], "buy" if shares > 0 else "sell"),
                ]
            )
    extensions = {}
    if sizing:
        extensions["riskBudget"] = sizing.report(paths, risk_preview)
    if expect_study:
        extensions["expect"] = expect_study.report(paths)
    if neutral_study:
        extensions["neutral"] = neutral_study.report(paths)
    if regimes_study:
        extensions["regimeMix"] = regimes_study.report()
    if keep:
        extensions["retention"] = keep.report()
    if participation:
        extensions["flow"] = participation.report(p)
    if guard:
        extensions["shield"] = guard.report(paths, STEP)
    if "growth" in p:
        extensions["growth"] = growth_report
    if study:
        extensions["focus"] = focus_report
    if p.get("learning") or study:
        extensions["learning"] = learning_report
    if mix:
        extensions["allocation"] = allocation.report(
            p, frame, ic, states, [pair[1] for pair in mix.values()]
        )
        if p.get("external_test"):
            anchor, fixed, check = allocation.frozen_plans(
                p, signals, ic, states, start
            )
            check["stress"] = {
                k: [
                    stress(p, targets, anchor, cash0, bps, capture=bps == 0)
                    for bps in (0, 5, 10, 20)
                ]
                for k, targets in fixed.items()
            }
            check["paths"] = {
                k: cases[0].pop("nav") for k, cases in check["stress"].items()
            }
            check["unpriced"] = {
                k: cases[0].pop("unpriced") for k, cases in check["stress"].items()
            }
            check["benchmark"] = float(bench.iloc[-1] / bench.loc[dates[anchor]] - 1)
            extensions["allocation"]["frozen"] = check
    if recovery_states:
        extensions["recovery"] = recovery.report(protection, paths)
    if protection:
        extensions["defense"] = dict(
            books=protection, referenceAverage=float(np.mean(reference_exposure))
        )
    if styled:
        final_scores = quality.score(p, len(dates) - 1, frame)[0]
        newest = style.tilt(p, len(dates) - 1, final_scores)
        if "guidance" in p:
            current = outlook.plans(p, len(dates) - 1, final_scores)
            if p.get("blend"):
                blended = blend.plans(p, len(dates) - 1, current[0]["T"])
                if guarded_states:
                    extensions["sectorCycle"] = sector_cycle.report(
                        sector_cycle.plans(p, len(dates) - 1, blended[0]["QF"]),
                        [v[1].pop("sectorCycle") for v in experiments.values()],
                        paths,
                        protection["DR"]["history"],
                    )
                extensions["blend"] = blend.report(
                    blended,
                    [v[1].pop("blend") for v in experiments.values()],
                    paths,
                    protection["U"]["history"],
                )
            extensions["outlook"] = outlook.report(
                current,
                [v[1].pop("outlook") for v in experiments.values()],
            )
        extensions["style"] = style.report(
            newest,
            [v[1].pop("style") for v in experiments.values()],
            [
                dict(book=k, **event)
                for k, b in stop_books.items()
                if k not in risk_budget.EXITS
                for event in b.events
            ],
        )
    if enhanced:
        extensions["quality"] = quality.latest_report(
            p, frame, [v[1] for v in experiments.values()]
        )
    return dict(
        target=target,
        **extensions,
        validation=validation_report(paths),
        trend=dict(
            risk=trend_risk,
            history=exposure,
            picks=json.loads(trend_rows.to_json(orient="records")),
        ),
        annual={name: annual_windows(nav, target) for name, nav in paths.items()},
        comparison=comparison,
        adaptivePicks=list(adaptive.index),
        explanations=why,
        factors=factor_report(ic, len(dates) - 1, dates),
        rotation=json.loads(
            rotation_table.reset_index(names="industry").to_json(orient="records")
        ),
        reviews=rebalance_review(p["close"], snapshots, p.get("swaps")),
        before=before,
        after=after,
        external=holdings is not None,
        dates=bench.index.strftime("%Y-%m-%d").tolist(),
        stats=reports,
        periods=periods(paths),
        stress=stress_cases,
        paths={k: v.round(7).tolist() for k, v in paths.items()},
        picks=json.loads(latest.reset_index(names="code").to_json(orient="records")),
        industry=latest.groupby("industry").weight.sum().to_dict(),
        correlation=corr.round(3).values.tolist(),
        attribution=pnl,
        orders=orders,
    )


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--csv", type=Path)
    mode.add_argument(
        "--cache", action="store_true", help="仅加载本机可信的 data/ 缓存"
    )
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--holdings", type=Path, help="独立只读持仓 CSV，包含 code 和 shares"
    )
    parser.add_argument("--cash", type=float, help="与持仓文件对应的现金余额（元）")
    parser.add_argument(
        "--target", type=float, default=20, help="年化比较线，单位为百分数，默认 20"
    )
    parser.add_argument(
        "--as-of",
        type=dt.date.fromisoformat,
        help="仅分析截至指定行情日的数据 YYYY-MM-DD",
    )
    parser.add_argument(
        "--refresh-demo",
        action="store_true",
        help="仅供开发者使用，更新仓库内的合成示例",
    )
    args = parser.parse_args()
    if args.refresh_demo and (not args.demo or args.as_of or args.target != 20):
        parser.error("只有标准 --demo 可以更新内置示例")
    if not 0 < args.target <= 100:
        parser.error("年化目标应在 0 至 100 之间")
    if (args.holdings is None) != (args.cash is None) or (args.demo and args.holdings):
        parser.error("导入持仓需配合 --cash 和非示例行情")
    if args.demo and args.baseline:
        parser.error("示例与真实基准不可混用")
    excluded = 0
    if args.cache:
        data, excluded = cache_history(ROOT / "data", as_of=args.as_of)
    else:
        data = (
            demo(days=1061) if args.demo else pd.read_csv(args.csv, dtype={"code": str})
        )
    if args.as_of:
        cutoff = pd.Timestamp(args.as_of)
        dates = pd.to_datetime(data.date)
        if not dates.eq(cutoff).any():
            parser.error("指定日期没有行情，请选择实际记录日")
        data = data.loc[dates <= cutoff]
    base = (
        pd.read_csv(args.baseline, index_col=0, parse_dates=True)["strategy"]
        if args.baseline
        else None
    )
    if base is not None and (
        not isinstance(base.index, pd.DatetimeIndex) or not base.index.is_unique
    ):
        parser.error("原版净值日期无效或重复")
    prepared = prepare(data)
    holdings = (
        read_holdings(args.holdings, args.cash, prepared["close"].iloc[-1])
        if args.holdings
        else None
    )
    result = run(prepared, base, target=args.target / 100, holdings=holdings)
    result["source"] = dict(
        cache=args.cache,
        excluded=excluded,
        stocks=len(prepared["close"].columns),
        days=len(prepared["close"]),
        rows=len(data),
    )
    result["demo"] = args.demo
    out = (
        ROOT
        / "output"
        / ("v3-demo" if args.demo else "v3-cache" if args.cache else "v3")
    )
    if holdings is not None:
        out = out / "holdings"
    if args.as_of:
        out = out / "archive" / args.as_of.isoformat()
    write_report(result, out, args.refresh_demo)


def write_report(result, out, refresh_demo=False):
    (out / "daily").mkdir(parents=True, exist_ok=True)
    result["briefing"] = daily_report(result)
    raw = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    pd.DataFrame(result["paths"], index=result["dates"]).to_csv(
        out / "nav.csv", index_label="date", encoding="utf-8-sig"
    )
    history = pd.DataFrame(result["trend"]["history"]).drop(columns=["checks"])
    history.to_csv(out / "exposure.csv", index=False, encoding="utf-8-sig")
    if "quality" in result:
        pd.DataFrame(result["quality"]["history"]).to_csv(
            out / "quality.csv", index=False, encoding="utf-8-sig"
        )
    if "allocation" in result:
        mix = result["allocation"]
        rows = []
        for entry in mix["history"]:
            row = {
                key: value
                for key, value in entry.items()
                if key not in ("base", "adjusted")
            }
            for key in ("base", "adjusted"):
                row.update({key + "_" + k: v for k, v in entry[key].items()})
            rows.append(row)
        pd.DataFrame(rows).to_csv(
            out / "allocation.csv", index=False, encoding="utf-8-sig"
        )
        if "frozen" in mix:
            frozen = mix["frozen"]
            pd.DataFrame(
                frozen["paths"], index=result["dates"][-(frozen["days"] + 1) :]
            ).to_csv(out / "frozen_nav.csv", index_label="date", encoding="utf-8-sig")
            pd.DataFrame(
                [
                    dict(book=k, **case)
                    for k, cases in mix["frozen"]["stress"].items()
                    for case in cases
                ]
            ).to_csv(out / "frozen.csv", index=False, encoding="utf-8-sig")
    if "riskBudget" in result:
        risk_budget.export(result["riskBudget"], result["dates"], out)
    if "expect" in result:
        expectations.export(result["expect"], out)
    if "neutral" in result:
        neutral.export(result["neutral"], out)
    if "regimeMix" in result:
        regime_mix.export(result["regimeMix"], out)
    if "retention" in result:
        retention.export(result["retention"], out)
    if "flow" in result:
        flow.export(result["flow"], out)
    if "shield" in result:
        shield.export(result["shield"], result["dates"], out)
    if "growth" in result:
        growth.export(result["growth"], out)
    if "focus" in result:
        focus.export(result["focus"], out)
    if "learning" in result:
        learning.export(result["learning"], out)
    if "recovery" in result:
        records = result["defense"]["books"]
        pd.DataFrame(
            [
                v
                for k in recovery.STAGED
                for v in records[k]["history"]
                if v["action"] == "补仓"
            ],
            columns=[
                "book",
                "signal",
                "executed",
                "stage",
                "budget",
                "before",
                "actual",
                "bought",
                "breadth",
                "mid20",
                "large20",
            ],
        ).to_csv(out / "recovery_buys.csv", index=False, encoding="utf-8-sig")
    if "sectorCycle" in result:
        for key in ("history", "sectors", "picks"):
            pd.DataFrame(result["sectorCycle"][key]).to_csv(
                out / f"rotation_{key}.csv", index=False, encoding="utf-8-sig"
            )
    if "blend" in result:
        for field, filename in (
            ("history", "blend.csv"),
            ("picks", "blend_candidates.csv"),
        ):
            pd.DataFrame(result["blend"][field]).to_csv(
                out / filename, index=False, encoding="utf-8-sig"
            )
    if "defense" in result:
        pd.DataFrame(
            [
                row
                for book in result["defense"]["books"].values()
                for row in book["history"]
            ]
        ).to_csv(out / "defense.csv", index=False, encoding="utf-8-sig")
    if "outlook" in result:
        pd.DataFrame(result["outlook"]["history"]).to_csv(
            out / "outlook.csv", index=False, encoding="utf-8-sig"
        )
    if "style" in result:
        pd.DataFrame(result["style"]["history"]).to_csv(
            out / "style.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(
            result["style"]["events"],
            columns=[
                "book",
                "code",
                "sellCode",
                "shares",
                "signal",
                "peak",
                "close",
                "band",
                "drop",
                "delays",
                "status",
                "executed",
                "price",
                "fee",
            ],
        ).to_csv(out / "stops.csv", index=False, encoding="utf-8-sig")
    blocks = result["validation"]["blocks"]
    pd.DataFrame(
        [
            dict(
                start=b["start"],
                end=b["end"],
                days=b["days"],
                complete=b["complete"],
                **b["returns"],
            )
            for b in blocks
        ],
        columns=[
            "start",
            "end",
            "days",
            "complete",
            *result["validation"]["full"]["metrics"],
        ],
    ).to_csv(out / "holdout.csv", index=False, encoding="utf-8-sig")
    daily_path = out / "daily" / (result["dates"][-1] + ".md")
    daily_path.write_text(result["briefing"], encoding="utf8")
    print(daily_path)
    (out / "results.json").write_text(raw, encoding="utf8")
    template = (ROOT / "v3_dashboard.html").read_text(encoding="utf8")
    script = "window.alphaForgeResearch=" + raw.replace("<", "\\u003c") + ";"
    if refresh_demo:
        (ROOT / "assets/research-demo.js").write_text(
            "// Generated synthetic data: python research.py --demo --refresh-demo\n"
            + script
            + "\n",
            encoding="utf8",
        )
    html = template.replace(
        '<script src="assets/echarts.min.js"></script>',
        "<script>"
        + (ROOT / "assets/echarts.min.js").read_text(encoding="utf8")
        + "</script>",
    ).replace(
        '<script src="assets/research-demo.js"></script>',
        "<script>" + script + "</script>",
    )
    temp = out / "index.html.tmp"
    temp.write_text(html, encoding="utf8")
    temp.replace(out / "index.html")
    print(out / "index.html")


if __name__ == "__main__":
    main()
