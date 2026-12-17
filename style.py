"""Historical size tilts and delayed, executable volatility stops (V37_PROTOCOL.md)."""

import json
from decimal import Decimal

import numpy as np
import pandas as pd

from costs import fee_of
from dual import portfolio


def regime(market, large, t):
    """Relative index returns through the signal close; no forward returns."""
    if not market.index.equals(large.index) or t < 60:
        raise ValueError("沪深 300 和中证 500 交易日不一致或历史不足")
    window = large.iloc[t - 60 : t + 1]
    returns = market.iloc[t - 59 : t + 1]
    if (
        not np.isfinite(window).all()
        or (window <= 0).any()
        or not np.isfinite(returns).all()
    ):
        raise ValueError("风格指数行情缺失")
    spreads = [
        float((1 + returns.tail(n)).prod() - window.iloc[-1] / window.iloc[-1 - n])
        for n in (20, 60)
    ]
    mode = (
        "小盘" if min(spreads) > 1e-12 else "大盘" if max(spreads) < -1e-12 else "分歧"
    )
    return mode, *spreads


def tilt(p, t, frame):
    caps, large = p["style"]
    day = p["close"].index[t - 2]
    size = caps.loc[caps["asof"].eq(day)].set_index("code").cap.reindex(frame.index)
    n = int(size.count())
    if n < 2 or n < 0.9 * len(frame):
        raise ValueError(f"{day.date()} 流通市值覆盖不足 90% 或有效数量不足两只")
    big = ((size.rank() - 1) / (n - 1)).fillna(0.5)
    mode, short, long = regime(p["market"], large, t)
    f = frame.assign(cap=size, small=1 - big)
    f["N"] = 0.8 * f.L + 0.2 * f.small
    f["O"] = f.N if mode == "小盘" else 0.8 * f.L + 0.2 * big if mode == "大盘" else f.L
    books = {name: portfolio(f.assign(Alpha=f[name]), "C", 0) for name in ("N", "O")}
    books["P"] = books["O"]
    info = dict(
        signal=str(p["close"].index[t].date()),
        capDay=str(day.date()),
        coverage=n / len(f),
        mode=mode,
        short=short,
        long=long,
        selected=len(books["O"]),
        target=float(books["O"].weight.sum()),
    )
    return books, info


def report(latest, history, events):
    plans, info = latest
    picks = plans["O"][["industry", "cap", "small", "L", "O", "weight"]].reset_index(
        names="code"
    )
    return dict(
        latest=info,
        history=history,
        events=events,
        picks=json.loads(picks.to_json(orient="records")),
    )


def thresholds(returns):
    return (returns.rolling(20, min_periods=20).std() * (1.5 * np.sqrt(20))).clip(
        0.08, 0.20
    )


class Stops:
    """Track closing peaks and pending sales separately for each simulation."""

    def __init__(self, bands):
        self.bands = bands
        self.previous = set()
        self.peaks = {}
        self.pending = {}
        self.events = []

    def before_trade(self, p, i, held, cash, bps=0):
        """Called after cash/stock conversions, before executing yesterday's target."""
        day = p["close"].index[i]
        px = p["close"].iloc[i]
        for old, new, ratio in p.get("swaps", {}).get(day, ()):
            self.peaks.pop(old, None)
            for event in self.pending.pop(old, []):
                event["shares"] = int(event["shares"] * Decimal(str(ratio)))
                event["sellCode"] = new
                if event["shares"]:
                    self.pending.setdefault(new, []).append(event)
                else:
                    event["status"] = "已结算"
        blocked = set(self.pending)
        fees = turnover = 0.0
        if blocked:
            equity = cash + sum(px[k] * q for k, q in held.items())
        for code, orders in list(self.pending.items()):
            if code not in held:
                for event in orders:
                    event["status"] = "已结算"
            elif not p["sellable"].at[day, code]:
                for event in orders:
                    event["delays"] += 1
                continue
            else:
                qty = sum(e["shares"] for e in orders)
                if qty > held[code]:
                    raise ValueError("待止损数量超过持仓")
                amount = qty * px[code]
                paid = fee_of(amount, "sell") + amount * bps / 10000
                cash += amount - paid
                fees += paid
                turnover += amount / (2 * equity)
                held[code] -= qty
                if not held[code]:
                    del held[code]
                for event in orders:
                    event.update(
                        status="已卖出",
                        executed=str(day.date()),
                        price=float(px[code]),
                        fee=float(paid * event["shares"] / qty),
                    )
            del self.pending[code]
        return cash, fees, turnover, blocked

    def observe(self, p, i, held):
        """An order triggered at this close cannot trade until a later close."""
        day = p["close"].index[i]
        self.previous = set(held)
        self.peaks = {k: v for k, v in self.peaks.items() if k in held}
        for code, qty in held.items():
            if code in self.pending or not p["volume"].at[day, code] > 0:
                continue
            px = float(p["close"].at[day, code])
            peak = self.peaks[code] = max(px, self.peaks.get(code, px))
            band = float(self.bands.at[day, code])
            if not np.isfinite(band) or px > peak * (1 - band) + 1e-12:
                continue
            event = dict(
                code=code,
                sellCode=code,
                shares=int(qty),
                signal=str(day.date()),
                peak=peak,
                close=px,
                band=band,
                drop=px / peak - 1,
                delays=0,
                status="待卖出",
                executed=None,
                price=None,
                fee=None,
            )
            self.events.append(event)
            self.pending[code] = [event]
