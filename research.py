"""Rolling V3 comparisons. Never reads or writes the simulation account."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from costs import fee_of
from dual import CFG, ROOT, V3, STEP, RF, RISK, demo, prepare, portfolio, scores


def execute(p, i, plan, held, cash):
    """T+1 close. Sell first; locked inventory uses both cash and exposure headroom."""
    prices = p["close"].iloc[i]
    industry = p["industry"].iloc[i]
    if prices.reindex(held).isna().any():
        raise ValueError(f"持仓缺价，停止回测 {prices.name}")
    equity = cash + sum(prices[s] * q for s, q in held.items())
    target = {
        s: int(equity * w / prices[s] // 100) * 100
        for s, w in plan.weight.items()
        if pd.notna(prices[s])
    }
    turnover = fees = 0.0
    for s, q in list(held.items()):
        sell = max(0, q - target.get(s, 0))
        if sell and p["sellable"].iat[i, prices.index.get_loc(s)]:
            amount = sell * prices[s]
            fee = fee_of(amount, "sell")
            cash += amount - fee
            fees += fee
            turnover += amount
            held[s] -= sell
            if not held[s]:
                del held[s]
    for s, q in target.items():
        if not p["buyable"].iat[i, prices.index.get_loc(s)]:
            continue
        used = sum(prices[k] * n for k, n in held.items() if industry[k] == industry[s])
        room = min(
            cash - equity * (1 - plan.weight.sum()),
            equity * RISK["industry_cap"] - used,
            equity * RISK["max_pos_weight"] - held.get(s, 0) * prices[s],
        )
        buy = min(q - held.get(s, 0), int(room / prices[s] // 100) * 100)
        while buy > 0 and buy * prices[s] + fee_of(buy * prices[s], "buy") > cash:
            buy -= 100
        if buy > 0:
            amount = buy * prices[s]
            fee = fee_of(amount, "buy")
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


def run(p, baseline=None):
    dates = p["close"].index
    start = 300  # 预热后首次在索引 300 的收盘时生成目标。
    signals = {t: scores(p, t) for t in range(start, len(dates) - 1, STEP)}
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
    for name in V3["portfolios"]:
        held, cash, fees, turn = {}, cash0, 0.0, 0.0
        nav = [1.0]
        attribution = np.zeros(4)
        loadings = {}
        alerts = []
        high = 1.0
        for i in range(start + 1, len(dates)):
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
            if i - 1 in signals:
                plan = portfolio(signals[i - 1], name, p["timing"].votes.iloc[i - 1])
                cash, cost, change = execute(p, i, plan, held, cash)
                if name == "E":
                    loadings.update({s: (r.beta, r.sector) for s, r in plan.iterrows()})
                    attribution[3] -= cost / cash0
                fees += cost
                turn += change
            px = p["close"].iloc[i]
            value = cash + sum(px[k] * n for k, n in held.items())
            if not np.isfinite(value):
                raise ValueError(f"持仓缺价 {dates[i]}，请补全停牌估值或退市结算")
            point = value / cash0
            high = max(high, point)
            risk = CFG["v1"]["risk"]
            if (
                point / nav[-1] - 1 <= risk["daily_loss_alert"]
                or point / high - 1 <= risk["drawdown_alert"]
            ):
                alerts.append(str(dates[i].date()))
            nav.append(point)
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
        if name == "E":
            last_held = held.copy()
            pnl = attribution.tolist()
            if not np.isclose(sum(pnl), nav[-1] - 1):
                raise ValueError("收益归因与净值不平")
    paths["基准"] = bench
    frame = scores(p, len(dates) - 1)
    latest = portfolio(frame, "E", p["timing"].votes.iloc[-1])
    codes = list(latest.index)
    corr = p["ret"].iloc[-60:][codes].corr().fillna(0)
    risk = p["ret"].iloc[-60:][codes].cov().fillna(0) @ latest.weight
    contribution = latest.weight * risk
    latest["risk"] = (
        contribution / contribution.sum() if contribution.sum() > 0 else 0.0
    )
    prices = p["close"].iloc[-1]
    equity = paths["E"].iloc[-1] * cash0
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
    return dict(
        dates=bench.index.strftime("%Y-%m-%d").tolist(),
        stats=reports,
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
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.demo and args.baseline:
        parser.error("示例与真实基准不可混用")
    data = demo() if args.demo else pd.read_csv(args.csv, dtype={"code": str})
    base = (
        pd.read_csv(args.baseline, index_col=0, parse_dates=True)["strategy"]
        if args.baseline
        else None
    )
    result = run(prepare(data), base)
    result["demo"] = args.demo
    out = ROOT / "output" / ("v3-demo" if args.demo else "v3")
    out.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(result, ensure_ascii=False, allow_nan=False)
    (out / "results.json").write_text(raw, encoding="utf8")
    template = (ROOT / "v3_dashboard.html").read_text(encoding="utf8")
    html = template.replace("/*DATA*/null", raw.replace("<", "\\u003c"))
    html = html.replace(
        "/*ECHARTS*/", (ROOT / "assets/echarts.min.js").read_text(encoding="utf8")
    )
    (out / "index.html").write_text(html, encoding="utf8")
    print(out / "index.html")


if __name__ == "__main__":
    main()
