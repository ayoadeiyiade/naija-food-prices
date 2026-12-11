"""Build the site's data files from the raw WFP prices and NBS tables.

    python scripts/build.py              # prices, ranges, range backtest
    python scripts/build.py --evaluate   # also re-run the full model comparison (slow, ~5 min)

Writes public/data/prices.json (state prices and ranges), public/data/nbs.json
(the Nigeria overview) and, with
--evaluate, public/data/evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import model as M  # noqa: E402
import nbs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "wfp_food_prices_nga.csv"
NBS_RAW = ROOT / "data" / "raw" / "nbs"
OUT = ROOT / "public" / "data"
HISTORY_MONTHS = 60
LIVE_WITHIN_MONTHS = 3   # a series counts as current if it has a price this recent


def unit_label(unit: str) -> str:
    u = unit.strip()
    if u.upper() == "KG":
        return "per kg"
    if u.upper() == "L":
        return "per litre"
    if u.lower() == "unit":
        return "each"
    if u.lower().endswith("pcs"):
        return f"per {u.split()[0]}"
    return f"per {u.lower().replace(' kg', ' kg').replace(' g', ' g')}"


def r0(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else int(round(x))


def build(evaluate: bool = False) -> dict:
    raw = M.load_raw(RAW)
    df = M.add_features(M.monthly_series(raw))
    latest_month = df["month"].max()
    table = M.range_table(df, latest_month)

    series = []
    for (state, com, unit), g in df.groupby(["state", "commodity", "unit"], sort=True):
        g = g.sort_values("month")
        obs = g[g["observed"]]
        if obs.empty:
            continue
        last = obs.iloc[-1]
        last_row = g[g["month"] == last["month"]]
        live = last["month"] >= latest_month - pd.DateOffset(months=LIVE_WITHIN_MONTHS - 1)
        hist = g[g["month"] > last["month"] - pd.DateOffset(months=HISTORY_MONTHS)]
        price = float(np.exp(last["logp"]))

        def change(k):
            prev = g[g["month"] == last["month"] - pd.DateOffset(months=k)]
            if prev.empty or not np.isfinite(prev["logp"].iloc[0]):
                return None
            return round((price / float(np.exp(prev["logp"].iloc[0])) - 1) * 100, 1)

        item = {
            "state": state, "commodity": com, "unit": unit_label(unit),
            "live": bool(live), "last_month": last["month"].strftime("%Y-%m"),
            "price": r0(price), "change_1m": change(1), "change_12m": change(12),
            "vs_12m_avg": round(float(np.exp(last["vs_mean_12"]) - 1) * 100, 1) if np.isfinite(last["vs_mean_12"]) else None,
            "history": [[m.strftime("%Y-%m"), r0(np.exp(p)) if np.isfinite(p) else None, int(o)]
                        for m, p, o in zip(hist["month"], hist["logp"], hist["observed"])],
        }
        if live:
            rng = M.price_ranges(last_row, table).iloc[0]
            item["ranges"] = []
            for h in M.HORIZONS:
                lo, hi = float(np.exp(rng[f"lo_{h}"])), float(np.exp(rng[f"hi_{h}"]))
                useful = hi <= M.USEFUL_HIGH and lo >= M.USEFUL_LOW
                item["ranges"].append({
                    "month": (last["month"] + pd.DateOffset(months=h)).strftime("%Y-%m"),
                    "low": r0(price * lo) if useful else None,
                    "high": r0(price * hi) if useful else None,
                    "too_uncertain": not useful,
                })
        series.append(item)

    payload = {
        "updated": date.today().isoformat(),
        "latest_data_month": latest_month.strftime("%Y-%m"),
        "source": "World Food Programme market prices, via the Humanitarian Data Exchange (CC BY-IGO)",
        "range_backtest": M.backtest_ranges(df),
        "series": series,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prices.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"prices.json: {len(series)} series, {sum(s['live'] for s in series)} current, latest month {payload['latest_data_month']}")
    print("range backtest:", payload["range_backtest"])

    overview = nbs.build_overview(NBS_RAW) if NBS_RAW.exists() else None
    if overview:
        overview["updated"] = date.today().isoformat()
        (OUT / "nbs.json").write_text(json.dumps(overview, separators=(",", ":")), encoding="utf-8")
        print(f"nbs.json: {len(overview['items'])} foods, {overview['months'][0]} to {overview['latest_month']}")

    if evaluate:
        bt = M.backtest(df, start="2019-01-01", step_months=3, max_iter=200)
        ev = {"generated": date.today().isoformat(), "point_forecasts": M.summarise(bt)}
        (OUT / "evaluation.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")
        print("evaluation:", ev["point_forecasts"])
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", action="store_true")
    build(ap.parse_args().evaluate)
