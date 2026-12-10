import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build as B  # noqa: E402
import model as M  # noqa: E402


def make_raw(months=48, states=("Borno", "Yobe"), commodities=("Rice (local)", "Beans (white)"), seed=0):
    """Synthetic WFP-shaped data: a few markets per state, one row per market and month."""
    rng = np.random.default_rng(seed)
    rows = [{"date": "#date", "admin1": "#adm1+name", "market": "#loc+market", "commodity": "#item+name",
             "unit": "#item+unit", "pricetype": "#item+type", "currency": "#currency", "price": "#value"}]
    dates = pd.date_range("2020-01-15", periods=months, freq="MS") + pd.Timedelta(days=14)
    for s in states:
        for c in commodities:
            level = 1000.0
            for d in dates:
                level *= np.exp(rng.normal(0.01, 0.04))
                for m in ("A", "B", "C"):
                    rows.append({"date": d.strftime("%Y-%m-%d"), "admin1": s, "market": m, "commodity": c,
                                 "unit": "2.5 KG", "pricetype": "Retail", "currency": "NGN",
                                 "price": round(level * rng.uniform(0.95, 1.05), 2)})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def frame(tmp_path_factory):
    path = tmp_path_factory.mktemp("d") / "raw.csv"
    make_raw().to_csv(path, index=False)
    return M.add_features(M.monthly_series(M.load_raw(path)))


def test_tag_row_dropped_and_median_used(tmp_path):
    raw = make_raw(months=14)
    path = tmp_path / "r.csv"
    raw.to_csv(path, index=False)
    loaded = M.load_raw(path)
    assert (loaded["date"].dt.year >= 2020).all()
    s = M.monthly_series(loaded)
    first = loaded[(loaded.admin1 == "Borno") & (loaded.commodity == "Rice (local)")].sort_values("date").head(3)
    got = np.exp(s[(s.state == "Borno") & (s.commodity == "Rice (local)")].iloc[0]["logp"])
    assert got == pytest.approx(first["price"].median())


def test_wholesale_rows_ignored(tmp_path):
    raw = make_raw(months=14)
    extra = raw.iloc[1:4].copy()
    extra["pricetype"], extra["price"] = "Wholesale", 1e9
    path = tmp_path / "r.csv"
    pd.concat([raw, extra]).to_csv(path, index=False)
    s = M.monthly_series(M.load_raw(path))
    assert np.exp(s["logp"]).max() < 1e7


def test_short_gaps_filled_long_gaps_left(tmp_path):
    raw = make_raw(months=30, states=("Borno",), commodities=("Rice (local)",))
    d = pd.to_datetime(raw["date"], errors="coerce")
    drop = d.isin(pd.to_datetime(["2020-06-15", "2020-07-15", "2021-01-15", "2021-02-15", "2021-03-15", "2021-04-15"]))
    path = tmp_path / "r.csv"
    raw[~drop].to_csv(path, index=False)
    s = M.monthly_series(M.load_raw(path)).set_index("month")
    assert np.isfinite(s.loc["2020-06-01", "logp"]) and not s.loc["2020-06-01", "observed"]
    assert np.isnan(s.loc["2021-02-01", "logp"])


def test_targets_line_up_with_future(frame):
    g = frame[(frame.state == "Borno") & (frame.commodity == "Rice (local)")].reset_index(drop=True)
    assert g.loc[5, "y_2"] == pytest.approx(g.loc[7, "logp"] - g.loc[5, "logp"])
    assert g.loc[5, "ret_3"] == pytest.approx(g.loc[5, "logp"] - g.loc[2, "logp"])


def test_ranges_use_only_past_data(frame):
    as_of = pd.Timestamp("2022-06-01")
    t1 = M.range_table(frame, as_of)
    future_changed = frame.copy()
    future_changed.loc[future_changed.month > as_of, ["y_1", "y_2", "y_3"]] = 5.0
    assert M.range_table(future_changed, as_of) == t1


def test_ranges_bracket_zero_and_widen_with_horizon(frame):
    t = M.range_table(frame, frame.month.max())
    for c in ("Rice (local)", "Beans (white)"):
        lo1, hi1 = t[1][c]
        lo3, hi3 = t[3][c]
        assert lo1 < hi1 and (hi3 - lo3) > (hi1 - lo1)


def test_range_backtest_reports_all_horizons(frame):
    bt = M.backtest_ranges(frame, start="2021-06-01")
    assert set(bt) == {1, 2, 3}
    for v in bt.values():
        assert 0 <= v["coverage"] <= 100 and v["n"] > 0


def test_forecaster_quantiles_do_not_cross(frame):
    fc = M.Forecaster.fit(frame, max_iter=30, horizons=(1,))
    p = fc.predict(frame.dropna(subset=["ret_1"]).tail(20))
    assert (p["q10_1"] <= p["q50_1"]).all() and (p["q50_1"] <= p["q90_1"]).all()


@pytest.mark.parametrize("unit, label", [
    ("KG", "per kg"), ("L", "per litre"), ("Unit", "each"), ("30 pcs", "per 30"), ("2.5 KG", "per 2.5 kg"), ("400 G", "per 400 g"),
])
def test_unit_labels(unit, label):
    assert B.unit_label(unit) == label
