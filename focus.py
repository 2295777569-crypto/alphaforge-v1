"""V4.5 top-eight experiments. See V45_PROTOCOL.md."""

from collections import deque
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

import learning
import outlook
import quality
from dual import portfolio

BOOKS = ("FT", "FC", "FR", "FB")
RANKINGS = ("E", "MG", "FT", "FC")


def target(outcome):
    """Split the final seats across all stocks tied at the cutoff."""
    above = outcome.rank(method="min", ascending=False) - 1
    tied = outcome.groupby(outcome).transform("size")
    return ((8 - above) / tied).clip(0, 1)


def evaluate(picks, outcome, truth):
    realized = outcome.reindex(picks)
    if len(picks) != 8 or realized.isna().any():
        return None, None
    return float(realized.mean() - outcome.mean()), float(truth.loc[picks].mean())


@dataclass
class Buffer:
    frame: pd.DataFrame
    budget: float

    def select(self, held):
        # Rank on the original scores. Beta's shortlist excludes the chosen Alphas.
        chosen = []
        for side, count, limit in (("Alpha", 8, 12), ("Beta", 12, 18)):
            top = self.frame[side].drop(index=chosen).dropna().nlargest(limit).index
            ordered = [s for s in top if s in held] + [s for s in top if s not in held]
            chosen.extend(ordered[:count])
        # Keep the two sleeves disjoint when recomputing the standard risk caps.
        f = self.frame.loc[chosen].copy()
        f.loc[chosen[8:], "Alpha"] = np.nan
        plan = portfolio(f, "E", 0)
        plan["weight"] *= self.budget
        return plan


class Study:
    """Consume the same matured labels and screening decisions as V4.4."""

    def __init__(self, p, risks):
        self.p = p
        self.risks = risks
        self.batches = deque(maxlen=learning.LOOKBACK)
        self.pending = {}
        self.history = []
        self.records = {}
        self.evaluation = []
        self.plans = {}

    def observe(self, batch, frame, outcome):
        y = target(outcome)
        x = learning.features(frame).loc[outcome.index].fillna(0.5).to_numpy()
        cross = (x - x.mean(axis=0)).T @ (y - y.mean()).to_numpy() / len(y)
        self.batches.append(replace(batch, cross=cross))
        forecasts = self.pending.pop(batch.signal, None)
        if forecasts is not None:
            dates = self.p["close"].index
            entry = dict(
                signal=str(dates[batch.signal].date()), end=str(dates[batch.end].date())
            )
            for k, picks in forecasts.items():
                entry[k], entry[k + "Hit"] = evaluate(picks, outcome, y)
            self.evaluation.append(entry)

    def decide(self, t, frame, scores, row, last):
        day = self.p["close"].index[t]
        known = quality.known_finance(self.p["focus"], day)
        climate, sectors = outlook.climate(
            self.p, t, frame.join(known[["YSTZ", "SJLTZ"]])
        )
        risk = self.risks[t]
        ft, coef = frame.Alpha, {}
        if row["ready"]:
            active = [k for k in learning.FEATURES if k not in row["disabled"]]
            ft, coef = learning.fit(
                learning.features(frame), self.batches, active, frame.Alpha
            )
        fc = 0.8 * ft.rank(pct=True) + 0.2 * climate if coef else frame.Alpha
        ranked = frame.assign(Alpha=fc, FT=ft, climate=climate)
        plan = portfolio(ranked, "E", 0)
        budget = risk["budget"]
        info = dict(
            signal=row["signal"],
            asOf=row["asOf"],
            batches=row["batches"],
            coefficients=coef,
            sectors=sectors,
            votes=risk["votes"],
            budget=budget,
            checks=risk["checks"],
            breadth=risk["breadth"],
            trend=risk["trend"],
            volatility=risk["volatility"],
            ceiling=risk["ceiling"],
        )
        if last:
            self.latest = info
            self.preview = Buffer(ranked, budget)
            return
        self.plans[t] = {
            "FT": portfolio(frame.assign(Alpha=ft), "E", 0),
            "FC": plan,
            "FR": plan.assign(weight=plan.weight * budget),
            "FB": Buffer(ranked, budget),
        }
        self.history.append(info)
        self.records[t] = info
        if row["ready"]:
            values = dict(E=scores["E"], MG=scores["MG"], FT=ft, FC=fc)
            self.pending[t] = {
                k: v.dropna().nlargest(8).index for k, v in values.items()
            }

    def record(self, t, held, plan):
        base = self.plans[t]["FR"]
        extra = [s for s in plan.index if s in held and s not in base.index]
        self.records[t].update(
            retained=sum(s in held for s in plan.index),
            extra=extra,
            selected=list(plan.index),
            target=float(plan.weight.sum()),
        )

    def report(self, held):
        summary = {}
        for k in RANKINGS:
            valid = [v for v in self.evaluation if v[k] is not None]
            summary[k] = dict(
                n=len(valid),
                spread=float(np.mean([v[k] for v in valid])) if valid else None,
                positive=float(np.mean([v[k] > 0 for v in valid])) if valid else None,
                hit=float(np.mean([v[k + "Hit"] for v in valid])) if valid else None,
            )
        picks = self.preview.select(held)
        picks = picks.assign(retained=picks.index.isin(held))
        return dict(
            history=self.history,
            latest=self.latest,
            summary=summary,
            evaluation=self.evaluation,
            picks=picks[["industry", "side", "FT", "climate", "weight", "retained"]]
            .reset_index(names="code")
            .to_dict("records"),
        )


def export(report, out):
    rows = []
    for item in report["history"]:
        row = item.copy()
        row.update({"coef_" + k: row["coefficients"].get(k) for k in learning.FEATURES})
        del row["coefficients"]
        row["trendOK"], row["breadthOK"], row["volatilityOK"] = row.pop("checks")
        for k in ("extra", "selected"):
            row[k] = " ".join(row[k])
        rows.append(row)
    for name, data in [
        ("focus", pd.DataFrame(rows)),
        (
            "focus_top8",
            pd.DataFrame(
                report["evaluation"],
                columns=["signal", "end", *RANKINGS, *(k + "Hit" for k in RANKINGS)],
            ),
        ),
        (
            "focus_latest",
            pd.DataFrame(report["picks"]).assign(signal=report["latest"]["signal"]),
        ),
    ]:
        data.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
