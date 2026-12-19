"""Daily risk budgets for V3.9. See V39_PROTOCOL.md for the fixed rules."""

import numpy as np
import pandas as pd

import blend
import sector_cycle
import recovery

BOOKS = ("U", "V", "W")


def environments(p, start):
    """Daily breadth uses contemporaneous membership, even between rebalances."""
    close, market = p["close"], p["market"]
    ma = close.rolling(60).mean()
    active = ma.notna() & p["volume"].gt(0)
    if p.get("members") is not None:
        active &= p["members"]
    counts = active.sum(axis=1)
    breadth = (active & close.gt(ma)).sum(axis=1) / counts.where(counts > 0)
    index = (1 + market).cumprod()
    trend = index / index.rolling(120).mean() - 1
    vol = market.rolling(20).std() * np.sqrt(252)
    ceiling = vol.shift(1).rolling(250).quantile(0.8)
    data = pd.DataFrame(
        dict(
            trend=trend,
            breadth=breadth,
            volatility=vol,
            ceiling=ceiling,
            candidates=counts,
        )
    ).iloc[start:]
    if not data.index.equals(close.index[start:]) or not np.isfinite(data).all().all():
        raise ValueError("防御信号缺少基准历史或当日有效成分")
    data["votes"] = (
        (data.trend > 0).astype(int)
        + (data.breadth >= 0.5).astype(int)
        + (data.volatility <= data.ceiling).astype(int)
    )
    data["signal"] = data.index.strftime("%Y-%m-%d")
    return dict(enumerate(data.to_dict("records"), start))


def budget(book, votes, drawdown):
    if book == "U":
        return 1.0 if votes >= 2 else 0.30
    cap = (0.10, 0.30, 0.65, 1.0)[votes]
    if book == "V":
        return cap
    if book != "W":
        raise ValueError("未知防御组合")
    loss = -drawdown + 1e-12
    limit = (
        0.0 if loss >= 0.13 else 0.2 if loss >= 0.10 else 0.5 if loss >= 0.06 else 1.0
    )
    return min(cap, limit)


class Controller:
    """One instance per book and cost scenario. Signals use the previous close."""

    def __init__(self, book, states):
        self.book = book
        self.states = states
        self.actual = 0.0
        self.history = []

    def signal(self, t, nav, rebalance):
        state = self.states[t]
        dd = nav[-1] / max(nav[-120:]) - 1
        if self.book in (*blend.BOOKS, *sector_cycle.BOOKS, *recovery.BOOKS):
            b = state["breadth"]
            cap = b + (1 - b) * budget("U", state["votes"], dd)
            if self.book in (*sector_cycle.GUARDED, "LD") and state["guard"]:
                cap = min(cap, 0.10)
            elif self.book in recovery.RESPONSIVE and state["guard"]:
                cap = min(cap, state["stage"] / 100)
        else:
            cap = budget(self.book, state["votes"], dd)
        trim = self.actual > (cap + 0.02 if cap else 0)
        action = "调仓" if rebalance else "减仓" if trim else "维持"
        if (
            not rebalance
            and self.book in recovery.STAGED
            and state["upgrade"]
            and self.actual < cap - 0.02
        ):
            action = "补仓"
        return dict(
            **state,
            book=self.book,
            drawdown=dd,
            budget=cap,
            before=self.actual,
            action=action
        )

    def observe(self, signal, day, cash, value):
        self.actual = float(1 - cash / value)
        self.history.append(
            dict(**signal, executed=str(day.date()), actual=self.actual)
        )

    def report(self, t, nav, rebalance):
        return dict(
            latest=self.signal(t, nav, rebalance),
            history=self.history,
            average=float(np.mean([r["actual"] for r in self.history])),
        )


def target(plan, signal, held, prices, cash):
    """After individual stops, never open or increase positions between reviews."""
    cap = signal["budget"]
    if plan is not None:
        return plan.assign(weight=plan.weight * cap)
    if signal["action"] != "减仓" or not held:
        return None
    values = prices.reindex(held) * pd.Series(held)
    invested = values.sum()
    if invested <= cap * (cash + invested):
        return None
    return pd.DataFrame({"weight": values * (cap / invested)})
