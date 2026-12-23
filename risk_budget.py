"""V5.3 common PD rosters, volatility sizing and close-only exit orders."""

import json

import pandas as pd

from neutral import windows
from style import Stops

BOOKS = ("BC", "BV", "BS", "BT", "BX")
ALL = ("PD", *BOOKS)
EXITS = ("BS", "BT", "BX")
PAIRS = dict(BC="PD", BV="BC", BS="PD", BT="BS", BX="PD")
BUDGET = 0.005


def distances(p):
    valid = p["ret"].where(p["volume"].gt(0))
    return (valid.rolling(20, min_periods=15).std() * 4).clip(0.06, 0.18).fillna(0.18)


def size(plan, bands):
    f = plan[["industry", "weight"]].copy()
    f["distance"] = bands.reindex(f.index)
    f["budget"] = (BUDGET / f.distance).clip(upper=f.weight)
    f["equal"] = f.budget.mean()
    return f


def targets(f, book):
    col = "budget" if book in ("BV", "BX") else "equal" if book == "BC" else "weight"
    return f[["industry", col]].rename(columns={col: "weight"})


class Trailing(Stops):
    """Reuse delayed fills, suspension and conversion handling from style.Stops."""

    def __init__(self, bands, tighten):
        super().__init__(bands)
        self.tighten = tighten
        self.entries = {}
        self.levels = {}

    def before_trade(self, p, i, held, cash, bps=0):
        for old, _, _ in p.get("swaps", {}).get(p["close"].index[i], ()):
            self.entries.pop(old, None)
            self.levels.pop(old, None)
        return super().before_trade(p, i, held, cash, bps)

    def observe(self, p, i, held):
        day = p["close"].index[i]
        for code in self.entries.keys() - held.keys():
            del self.entries[code], self.levels[code], self.peaks[code]
        for code, shares in held.items():
            if code in self.pending or not p["volume"].at[day, code] > 0:
                continue
            price = float(p["close"].at[day, code])
            entry = self.entries.setdefault(code, price)
            peak = self.peaks[code] = max(price, self.peaks.get(code, price))
            tight = self.tighten and peak + 1e-12 >= entry * 1.12
            band = float(self.bands.at[day, code]) * (0.5 if tight else 1)
            level = self.levels[code] = max(self.levels.get(code, 0), peak * (1 - band))
            if price > level + 1e-12:
                continue
            event = dict(
                code=code,
                sellCode=code,
                shares=int(shares),
                signal=str(day.date()),
                entry=entry,
                peak=peak,
                close=price,
                band=band,
                level=level,
                tight=tight,
                delays=0,
                status="待卖出",
                executed=None,
                price=None,
                fee=None,
            )
            self.events.append(event)
            self.pending[code] = [event]


class Study:
    def __init__(self, p):
        self.bands = distances(p)
        self.rosters = {}
        self.allocations = []
        self.trades = []
        self.exposure = {}
        self.events = []
        self.current = []

    def capture(self, bps, t, plan):
        f = size(plan, self.bands.iloc[t])
        self.rosters.setdefault(bps, {})[t] = f
        if bps == 0:
            self.allocations.extend(self.rows(t, f))

    def rows(self, t, f):
        return json.loads(
            f.assign(signal=str(self.bands.index[t].date()))
            .reset_index(names="code")
            .to_json(orient="records")
        )

    def plans(self, book, bps):
        return {t: targets(f, book) for t, f in self.rosters[bps].items()}

    def exits(self, book):
        return Trailing(self.bands, book != "BS") if book in EXITS else None

    def record(self, book, i, held, cash, value, turnover, fees, regular):
        exposure = float(1 - cash / value)
        self.exposure.setdefault(book, []).append(exposure)
        if regular or turnover:
            dates = self.bands.index
            self.trades.append(
                dict(
                    book=book,
                    # An execution day can combine several delayed exit signals.
                    signal=str(dates[i - 1].date()) if regular else None,
                    executed=str(dates[i].date()),
                    regular=regular,
                    count=len(held),
                    exposure=exposure,
                    turnover=float(turnover),
                    fees=float(fees),
                )
            )

    def finish(self, book, stops):
        if not stops:
            return
        self.events.extend(dict(book=book, **e) for e in stops.events)
        for c, entry in stops.entries.items():
            self.current.append(
                dict(
                    book=book,
                    code=c,
                    entry=entry,
                    peak=stops.peaks[c],
                    level=stops.levels[c],
                    pending=c in stops.pending,
                )
            )

    def report(self, paths, preview):
        return dict(
            pairs=PAIRS,
            allocations=self.allocations,
            orders=self.trades,
            exposure=self.exposure,
            events=self.events,
            current=self.current,
            picks=self.rows(-1, size(preview, self.bands.iloc[-1])),
            windows=windows(paths, ALL),
        )


def export(report, dates, out):
    common = ["code", "industry", "weight", "distance", "budget", "equal", "signal"]
    for name, cols in [
        ("allocations", common),
        ("picks", common),
        (
            "events",
            [
                "book",
                "code",
                "sellCode",
                "shares",
                "signal",
                "entry",
                "peak",
                "close",
                "band",
                "level",
                "tight",
                "delays",
                "status",
                "executed",
                "price",
                "fee",
            ],
        ),
        (
            "orders",
            [
                "book",
                "signal",
                "executed",
                "regular",
                "count",
                "exposure",
                "turnover",
                "fees",
            ],
        ),
        ("current", ["book", "code", "entry", "peak", "level", "pending"]),
        ("windows", ["start", "end", *ALL]),
    ]:
        pd.DataFrame(report[name], columns=cols).to_csv(
            out / ("risk_" + name + ".csv"), index=False, encoding="utf-8-sig"
        )
    pd.DataFrame(report["exposure"], index=dates[1:]).to_csv(
        out / "risk_exposure.csv", index_label="date", encoding="utf-8-sig"
    )
