"""Parse the NBS Selected Food Price Watch Excel tables into one national view.

Each monthly file has two sheets:
  "Selected Food <month>": item, avg same month last year, avg last month,
      avg this month, MoM %, YoY %, highest state "(price)", lowest state "(price)"
  "Zone All item": item and the average in each of the six geopolitical zones

The sheet names are sometimes copied from an older month, so the month comes
from the header ("Average of May-26"). NBS changed its basket in January 2025
(new item names and units), so files dated before that are skipped.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

FIRST_MONTH = pd.Period("2025-01", "M")   # first month of the current NBS basket
ZONES = ["NORTH CENTRAL", "NORTH EAST", "NORTH WEST", "SOUTH EAST", "SOUTH SOUTH", "SOUTH WEST"]
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}

# Display names and units. NBS gives most items per kg; where the label names a
# size the price is for that. Anything not listed falls back to a cleaned label.
NAMES = {
    "Agric hen eggs,": ("Eggs", "each"),
    "Agric hen eggs, (a Crate of 30 pieces)": ("Eggs, crate of 30", "per crate"),
    "Beans Brown": ("Beans, brown", "per kg"),
    "Beans white": ("Beans, white", "per kg"),
    "Beef Boneless": ("Beef, boneless", "per kg"),
    "Bread (sliced), 450g": ("Bread, sliced", "per 450g loaf"),
    "Bread (unsliced), 450g": ("Bread, unsliced", "per 450g loaf"),
    "Carrots, fresh": ("Carrots", "per kg"),
    "Cat fresh fish": ("Catfish, fresh", "per kg"),
    "Chicken feet": ("Chicken feet", "per kg"),
    "Chicken meat (Frozen)": ("Chicken, frozen", "per kg"),
    "Chicken Wings": ("Chicken wings", "per kg"),
    "Cray fish small white": ("Crayfish", "per kg"),
    "Dried fish, Bonga": ("Bonga fish, dried", "per kg"),
    "Garri white": ("Garri, white", "per kg"),
    "Garri Yellow": ("Garri, yellow", "per kg"),
    "Ginger, fresh": ("Ginger", "per kg"),
    "Goat Meat Bone in": ("Goat meat", "per kg"),
    "Groundnut oil, 75cl": ("Groundnut oil", "per 75cl bottle"),
    "Groundnuts, roasted,75cl bottle": ("Groundnuts, roasted", "per 75cl bottle"),
    "Irish Potatoe": ("Irish potatoes", "per kg"),
    "Local Rice (Broken)": ("Rice, local broken", "per kg"),
    "Mackerel, Frozen": ("Mackerel, frozen", "per kg"),
    "Maize (Corn) Grains (White) sold loose": ("Maize, white", "per kg"),
    "Onions, fresh": ("Onions", "per kg"),
    "Palm oil, 75cl": ("Palm oil", "per 75cl bottle"),
    "Plantain (ripe)": ("Plantain, ripe", "per kg"),
    "Plantain (unripe)": ("Plantain, unripe", "per kg"),
    "Rice Local, short-Grained": ("Rice, local short grain", "per kg"),
    "Rice Long-Grained (Imported)": ("Rice, imported long grain", "per kg"),
    "Semovita, Prepacked (1kg)": ("Semovita", "per 1kg pack"),
    "Smoked fish (Mackerel)": ("Mackerel, smoked", "per kg"),
    "Sweet potatoes": ("Sweet potatoes", "per kg"),
    "Tilapia fresh fish (Epiya)": ("Tilapia, fresh", "per kg"),
    "Tin Milk-Evaporated, Peak Milk, 150g": ("Peak milk, 150g tin", "per tin"),
    "Tin Milk-Evaporated, Three Crown Milk, 150g": ("Three Crown milk, 150g tin", "per tin"),
    "Tin Milk-Evaporated, Three Crown Milk, 160g": ("Three Crown milk, 160g tin", "per tin"),
    "Titus, frozen": ("Titus, frozen", "per kg"),
    "Tomatoes, fresh": ("Tomatoes", "per kg"),
    "Vegetable Oil, 75cl": ("Vegetable oil", "per 75cl bottle"),
    "Watermelon whole, medium size fresh": ("Watermelon, medium", "each"),
    "Wheat Flour, Prepacked (2kg)": ("Wheat flour", "per 2kg pack"),
    "Yam Tuber": ("Yam", "per kg"),
}


def norm(label) -> str:
    """Item labels drift by whitespace and trailing commas between months."""
    return re.sub(r"[\s,]+$", "", re.sub(r"\s+", " ", str(label))).strip().lower()


_LOOKUP = {norm(k): v for k, v in NAMES.items()}


def display(label: str) -> tuple[str, str]:
    return _LOOKUP.get(norm(label), (re.sub(r"[\s,]+$", "", str(label)).strip(), ""))


def header_month(text) -> pd.Period | None:
    """'Average of May-26', 'Average of September-25', 'Average of feb-24'."""
    m = re.search(r"([A-Za-z]+)\.?\s*-\s*(\d{2,4})", str(text))
    if not m or m.group(1)[:3].lower() not in MONTHS:
        return None
    year = int(m.group(2))
    year = year + 2000 if year < 100 else year
    return pd.Period(year=year, month=MONTHS[m.group(1)[:3].lower()], freq="M")


def state_price(text) -> tuple[str | None, float | None]:
    """'Oyo (1941.78)' -> ('Oyo', 1941.78). 'Abuja' is the FCT."""
    m = re.match(r"\s*(.+?)\s*\(\s*([\d.,]+)\s*\)", str(text))
    if not m:
        return None, None
    return m.group(1).strip(), float(m.group(2).replace(",", ""))


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) and v > 0 else np.nan


def read_file(path: Path) -> dict | None:
    """One monthly file -> {month, prev_month, rows: {norm label: {...}}}, or
    None if it is from before the current basket or not in the usual layout."""
    xl = pd.ExcelFile(path)
    main_sheet = next((s for s in xl.sheet_names if "selected food" in s.lower()), None)
    zone_sheet = next((s for s in xl.sheet_names if "zone" in s.lower()), None)
    if main_sheet is None:
        return None
    main = xl.parse(main_sheet, header=None)
    month, prev = header_month(main.iloc[0, 3]), header_month(main.iloc[0, 2])
    if month is None or month < FIRST_MONTH:
        return None
    rows = {}
    for r in main.iloc[1:].itertuples(index=False):
        if pd.isna(r[0]) or not str(r[0]).strip():
            continue
        hs, hp = state_price(r[6])
        ls, lp = state_price(r[7])
        rows[norm(r[0])] = {"label": str(r[0]), "now": _num(r[3]), "prev": _num(r[2]),
                            "high": (hs, hp), "low": (ls, lp), "zones": {}}
    if zone_sheet is not None:
        z = xl.parse(zone_sheet, header=None)
        cols = [str(c).strip().upper() for c in z.iloc[0]]
        for r in z.iloc[1:].itertuples(index=False):
            key = norm(r[0])
            if key in rows:
                rows[key]["zones"] = {c: _num(v) for c, v in zip(cols, r) if c in ZONES}
    return {"month": month, "prev_month": prev, "rows": rows, "file": path.name}


def load(folder: Path) -> list[dict]:
    files = [f for f in (read_file(p) for p in sorted(folder.glob("*.xlsx"))) if f]
    # if NBS ever posts the same month twice, keep the later download
    by_month = {}
    for f in sorted(files, key=lambda f: f["file"]):
        by_month[f["month"]] = f
    return [by_month[m] for m in sorted(by_month)]


def national_series(files: list[dict]) -> pd.DataFrame:
    """Rows: item key. Columns: months. A month's own file wins; the next
    month's 'last month' column fills a month with no file of its own."""
    own, backfill = {}, {}
    for f in files:
        for key, r in f["rows"].items():
            own.setdefault(key, {})[f["month"]] = r["now"]
            if f["prev_month"] is not None:
                backfill.setdefault(key, {})[f["prev_month"]] = r["prev"]
    months = sorted({m for d in (own, backfill) for v in d.values() for m in v})
    if not months:
        return pd.DataFrame()
    idx = pd.period_range(months[0], months[-1], freq="M")
    out = {}
    for key in own:
        s = pd.Series(backfill.get(key, {}), dtype=float).reindex(idx)
        s.update(pd.Series(own[key], dtype=float).reindex(idx).dropna())
        out[key] = s
    return pd.DataFrame(out).T


def pct(new, old):
    return None if not (np.isfinite(new) and np.isfinite(old) and old > 0) else round(100 * (new / old - 1), 1)


def r0(x):
    return None if x is None or not np.isfinite(x) else int(round(x))


def build_overview(folder: Path) -> dict | None:
    files = load(folder)
    if not files:
        return None
    latest = files[-1]
    series = national_series(files)
    months = list(series.columns)
    m_now = latest["month"]
    items = []
    for key, r in latest["rows"].items():
        name, unit = display(r["label"])
        s = series.loc[key] if key in series.index else pd.Series(dtype=float)
        now = s.get(m_now, np.nan)
        last = s.get(m_now - 1, np.nan)
        year = s.get(m_now - 12, np.nan)
        items.append({
            "key": key, "name": name, "unit": unit,
            "price": r0(now),
            "mom": pct(now, last), "yoy": pct(now, year),
            "history": [r0(s.get(m, np.nan)) for m in months],
            "high": {"state": r["high"][0], "price": r0(r["high"][1] if r["high"][1] is not None else np.nan)},
            "low": {"state": r["low"][0], "price": r0(r["low"][1] if r["low"][1] is not None else np.nan)},
            "zones": {z.title(): r0(r["zones"].get(z, np.nan)) for z in ZONES},
        })
    items.sort(key=lambda i: i["name"].lower())
    return {
        "source": "National Bureau of Statistics, Selected Food Price Watch",
        "source_url": "https://microdata.nigerianstat.gov.ng/index.php/catalog/162",
        "latest_month": str(m_now),
        "months": [str(m) for m in months],
        "zones": [z.title() for z in ZONES],
        "items": items,
    }
