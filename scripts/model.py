"""Cleaning, features and the forecasting model.

Series: one per (state, commodity, unit) = monthly median retail price across
that state's markets. Targets: log price change 1, 2 and 3 months ahead.
Model: one gradient-boosted model per horizon and quantile, trained across all
series at once, so states with short histories borrow strength from the rest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZONS = (1, 2, 3)
QUANTILES = (0.1, 0.5, 0.9)
FUEL = "Fuel (petrol-gasoline)"


# ---------------------------------------------------------------- data

def load_raw(path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df = df[df["date"] != "#date"]  # HDX files carry a tag row under the header
    df = df.assign(date=pd.to_datetime(df["date"]), price=pd.to_numeric(df["price"], errors="coerce"))
    return df


def monthly_series(raw: pd.DataFrame) -> pd.DataFrame:
    """Median retail price per state, commodity and month, on a regular monthly grid.

    Gaps of up to two months are filled by interpolation in log space; longer
    gaps stay empty so the model never learns from invented stretches.
    """
    r = raw[(raw["pricetype"] == "Retail") & (raw["currency"] == "NGN") & (raw["price"] > 0)].copy()
    r["month"] = r["date"].dt.to_period("M").dt.to_timestamp()
    g = (r.groupby(["admin1", "commodity", "unit", "month"])["price"].median()
           .rename("price").reset_index().rename(columns={"admin1": "state"}))

    out = []
    for (state, com, unit), s in g.groupby(["state", "commodity", "unit"]):
        s = s.set_index("month")["price"].sort_index()
        if len(s) < 12:
            continue
        idx = pd.date_range(s.index.min(), s.index.max(), freq="MS")
        raw_log = np.log(s.reindex(idx))
        filled = raw_log.interpolate(limit_area="inside")
        # only fill gaps of at most two months; pandas' `limit` would half-fill longer ones
        gap_id = raw_log.notna().cumsum()
        gap_len = raw_log.isna().groupby(gap_id).transform("sum")
        logp = filled.where(raw_log.notna() | (gap_len <= 2))
        out.append(pd.DataFrame({"state": state, "commodity": com, "unit": unit, "month": idx,
                                 "logp": logp.values, "observed": s.reindex(idx).notna().values}))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- features

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["state", "commodity", "unit", "month"]).copy()
    key = ["state", "commodity", "unit"]
    gp = df.groupby(key, sort=False)["logp"]
    for k in (1, 2, 3, 6, 12):
        df[f"ret_{k}"] = df["logp"] - gp.shift(k)
    df["vs_mean_12"] = df["logp"] - gp.transform(lambda x: x.rolling(12, min_periods=6).mean())
    df["vol_6"] = df.groupby(key, sort=False)["ret_1"].transform(lambda x: x.rolling(6, min_periods=3).std())
    df["month_of_year"] = df["month"].dt.month

    # what all states are seeing for this commodity, and fuel prices in this state
    nat = df.groupby(["commodity", "month"])[["ret_1", "ret_3"]].mean().add_prefix("all_").reset_index()
    df = df.merge(nat, on=["commodity", "month"], how="left")
    fuel = (df[df["commodity"] == FUEL].groupby(["state", "month"])[["ret_1", "ret_3"]].mean()
              .add_prefix("fuel_").reset_index())
    df = df.merge(fuel, on=["state", "month"], how="left")

    for h in HORIZONS:
        df[f"y_{h}"] = df.groupby(key, sort=False)["logp"].shift(-h) - df["logp"]
    df["commodity_code"] = df["commodity"].astype("category").cat.codes
    df["state_code"] = df["state"].astype("category").cat.codes
    return df


FEATURES = ["ret_1", "ret_2", "ret_3", "ret_6", "ret_12", "vs_mean_12", "vol_6", "month_of_year",
            "all_ret_1", "all_ret_3", "fuel_ret_1", "fuel_ret_3", "commodity_code", "state_code"]
CATEGORICAL = [FEATURES.index("commodity_code"), FEATURES.index("state_code"), FEATURES.index("month_of_year")]


# ---------------------------------------------------------------- model

def _X(rows: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix. A feature with no data at all (say, no fuel prices this
    run) is set to 0 rather than breaking the model."""
    X = rows[FEATURES]
    empty = [c for c in FEATURES if X[c].isna().all()]
    return X.fillna({c: 0.0 for c in empty}) if empty else X


@dataclass
class Forecaster:
    models: dict

    @classmethod
    def fit(cls, train: pd.DataFrame, max_iter: int = 300, random_state: int = 0, horizons=HORIZONS) -> "Forecaster":
        models = {}
        for h in horizons:
            d = train.dropna(subset=[f"y_{h}", "ret_1", "logp"])
            for q in QUANTILES:
                m = HistGradientBoostingRegressor(
                    loss="quantile", quantile=q, max_iter=max_iter, learning_rate=0.05,
                    max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
                    categorical_features=CATEGORICAL, random_state=random_state)
                m.fit(_X(d), d[f"y_{h}"])
                models[(h, q)] = m
        return cls(models)

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        out = rows[["state", "commodity", "unit", "month", "logp"]].copy()
        for h in sorted({h for h, _ in self.models}):
            preds = np.column_stack([self.models[(h, q)].predict(_X(rows)) for q in QUANTILES])
            preds.sort(axis=1)  # keep the quantiles from crossing
            for j, q in enumerate(QUANTILES):
                out[f"q{int(q * 100)}_{h}"] = preds[:, j]
        return out


# ---------------------------------------------------------------- backtest

def backtest(df: pd.DataFrame, start: str = "2019-01-01", step_months: int = 3, max_iter: int = 300) -> pd.DataFrame:
    """Rolling-origin evaluation: at each origin, train only on targets already
    known by then, forecast 1 to 3 months ahead, and compare with what happened.

    Returns one row per forecast with model and baseline errors.
    """
    origins = pd.date_range(start, df["month"].max() - pd.DateOffset(months=1), freq=f"{step_months}MS")
    rows = []
    for origin in origins:
        test = df[(df["month"] == origin) & df["ret_1"].notna()]
        if test.empty:
            continue
        fc_models = {}
        for h in HORIZONS:
            # a target y_h at month m is only known at m + h, which must be <= origin
            tr = df[df["month"] <= origin - pd.DateOffset(months=h)]
            fc_models[h] = Forecaster.fit(tr, max_iter=max_iter, horizons=(h,))
        for h in HORIZONS:
            t = test.dropna(subset=[f"y_{h}"])
            if t.empty:
                continue
            p = fc_models[h].predict(t)
            actual = np.exp(t["logp"] + t[f"y_{h}"])
            last = np.exp(t["logp"])
            pred = np.exp(t["logp"] + p[f"q50_{h}"])
            drift = np.exp(t["logp"] + t["ret_3"].fillna(0) * h / 3)
            rows.append(pd.DataFrame({
                "origin": origin, "h": h, "state": t["state"].values, "commodity": t["commodity"].values,
                "actual": actual.values,
                "ape_model": (abs(pred - actual) / actual).values,
                "ape_naive": (abs(last - actual) / actual).values,
                "ape_drift": (abs(drift - actual) / actual).values,
                "covered": ((t[f"y_{h}"].values >= p[f"q10_{h}"].values) & (t[f"y_{h}"].values <= p[f"q90_{h}"].values)),
                "dir_right": (np.sign(p[f"q50_{h}"].values) == np.sign(t[f"y_{h}"].values)),
            }))
    return pd.concat(rows, ignore_index=True)


def summarise(bt: pd.DataFrame) -> dict:
    out = {}
    for h, g in bt.groupby("h"):
        out[int(h)] = {
            "n": int(len(g)),
            "mape_model": round(float(g["ape_model"].mean() * 100), 2),
            "mape_naive": round(float(g["ape_naive"].mean() * 100), 2),
            "mape_drift": round(float(g["ape_drift"].mean() * 100), 2),
            "median_ape_model": round(float(g["ape_model"].median() * 100), 2),
            "median_ape_naive": round(float(g["ape_naive"].median() * 100), 2),
            "interval_coverage": round(float(g["covered"].mean() * 100), 1),
            "direction_accuracy": round(float(g["dir_right"].mean() * 100), 1),
        }
    return out


# ---------------------------------------------------------------- price ranges

# How far each food's price has actually moved over h months, recently. The
# range for a price today is today's price times those past moves. Quantiles
# were chosen by backtest so that about 80% of real prices land inside the
# range, including the volatile 2023-26 period (see README).
RANGE_QUANTILES = {1: (0.075, 0.925), 2: (0.06, 0.94), 3: (0.05, 0.95)}
RANGE_WINDOW_MONTHS = 36
# A range wider than this (high more than double, or low less than half the
# current price) is too wide to help anyone, so the site says so instead.
USEFUL_HIGH, USEFUL_LOW = 2.0, 0.5


def range_table(df: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    """Per horizon: commodity -> (low, high) log change, from moves already known at `as_of`."""
    table = {}
    for h in HORIZONS:
        qlo, qhi = RANGE_QUANTILES[h]
        k = df[(df["month"] <= as_of - pd.DateOffset(months=h)) &
               (df["month"] > as_of - pd.DateOffset(months=h + RANGE_WINDOW_MONTHS))].dropna(subset=[f"y_{h}"])
        by = k.groupby("commodity")[f"y_{h}"].quantile([qlo, qhi]).unstack()
        table[h] = {"_all": (float(k[f"y_{h}"].quantile(qlo)), float(k[f"y_{h}"].quantile(qhi))),
                    **{c: (float(r[qlo]), float(r[qhi])) for c, r in by.iterrows()}}
    return table


def price_ranges(rows: pd.DataFrame, table: dict) -> pd.DataFrame:
    """Low and high log changes for each row and horizon."""
    out = pd.DataFrame(index=rows.index)
    for h in HORIZONS:
        out[f"lo_{h}"] = rows["commodity"].map(lambda c: table[h].get(c, table[h]["_all"])[0])
        out[f"hi_{h}"] = rows["commodity"].map(lambda c: table[h].get(c, table[h]["_all"])[1])
    return out


def backtest_ranges(df: pd.DataFrame, start: str = "2019-01-01") -> dict:
    origins = pd.date_range(start, df["month"].max() - pd.DateOffset(months=1), freq="MS")
    rec = []
    for origin in origins:
        test = df[(df["month"] == origin) & df["ret_1"].notna()]
        if test.empty:
            continue
        rng = price_ranges(test, range_table(df, origin))
        for h in HORIZONS:
            ok = test[f"y_{h}"].notna()
            y = test.loc[ok, f"y_{h}"]
            lo, hi = rng.loc[ok, f"lo_{h}"], rng.loc[ok, f"hi_{h}"]
            useful = (np.exp(hi) <= USEFUL_HIGH) & (np.exp(lo) >= USEFUL_LOW)
            rec.append(pd.DataFrame({
                "h": h, "late": origin >= pd.Timestamp("2023-01-01"),
                "covered": (y >= lo) & (y <= hi), "useful": useful,
                "width": np.exp(hi) - np.exp(lo),
            }))
    r = pd.concat(rec)
    out = {}
    for h, g in r.groupby("h"):
        u = g[g["useful"]]
        out[int(h)] = {
            "n": int(len(g)),
            "coverage": round(float(g["covered"].mean() * 100), 1),
            "coverage_2023_on": round(float(g.loc[g["late"], "covered"].mean() * 100), 1),
            "shown_share": round(float(g["useful"].mean() * 100), 1),
            "coverage_shown": round(float(u["covered"].mean() * 100), 1),
            "median_width_pct": round(float(u["width"].median() * 100), 1),
        }
    return out
