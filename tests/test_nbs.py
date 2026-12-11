import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import nbs  # noqa: E402

ZONE_HDR = ["Item Label"] + nbs.ZONES


def write(folder, name, sheet, hdr, rows, zones=None):
    """rows: (label, last_year, last_month, this_month, high, low)"""
    main = pd.DataFrame([["Item Label", *hdr, "MoM", "YoY", "Highest", "Lowest"]] +
                        [[l, a, b, c, 0, 0, h, lo] for l, a, b, c, h, lo in rows])
    z = pd.DataFrame([ZONE_HDR] + (zones or [[r[0], 1, 2, 3, 4, 5, 6] for r in rows]))
    with pd.ExcelWriter(folder / name) as w:
        main.to_excel(w, sheet_name=sheet, header=False, index=False)
        z.to_excel(w, sheet_name="Zone All item", header=False, index=False)


@pytest.mark.parametrize("text,expect", [
    ("Average of May-26", "2026-05"), ("Average of September-25", "2025-09"),
    ("Average of feb-24", "2024-02"), ("Average of Feb. -2025", "2025-02"), ("Row Labels", None)])
def test_header_month(text, expect):
    m = nbs.header_month(text)
    assert (str(m) if m is not None else None) == expect


def test_state_price():
    assert nbs.state_price("Oyo (1941.78)") == ("Oyo", 1941.78)
    assert nbs.state_price("Akwa Ibom (1,200)") == ("Akwa Ibom", 1200.0)
    assert nbs.state_price("nan") == (None, None)


def test_label_normalising_and_names():
    assert nbs.norm("Agric hen eggs, ") == nbs.norm("Agric hen eggs")
    assert nbs.display("Agric hen eggs ,") == ("Eggs", "each")
    assert nbs.display("Some New Food,")[0] == "Some New Food"


def test_month_comes_from_header_and_old_basket_is_skipped(tmp_path):
    write(tmp_path, "1.xlsx", "Selected Food Dec 2024", ["Average of Apr-24", "Average of Mar-25", "Average of Apr-25"],
          [("Beans Brown", 900, 2000, 2100, "Oyo (2500)", "Taraba (1500)")])
    write(tmp_path, "0.xlsx", "Selected Food Dec 2024", ["Average of Dec-23", "Average of Nov-24", "Average of Dec-24"],
          [("Beans brown,sold loose", 800, 2700, 2500, "Bauchi (3500)", "Yobe (1700)")])
    files = nbs.load(tmp_path)
    assert [str(f["month"]) for f in files] == ["2025-04"]


def test_series_backfills_missing_month_and_prefers_own_file(tmp_path):
    write(tmp_path, "a.xlsx", "x Selected Food Jan", ["Average of Jan-24", "Average of Dec-24", "Average of Jan-25"],
          [("Yam Tuber", 1, 1000, 1100, "Delta (1500)", "Jigawa (800)")])
    # Feb missing; March file's "last month" gives Feb. Jan's own value wins over any revision.
    write(tmp_path, "b.xlsx", "Selected Food Mar", ["Average of Mar-24", "Average of Feb-25", "Average of Mar-25"],
          [("Yam Tuber", 1, 1200, 1250, "Delta (1600)", "Jigawa (900)")])
    files = nbs.load(tmp_path)
    s = nbs.national_series(files).loc[nbs.norm("Yam Tuber")]
    assert list(s.index.astype(str)) == ["2024-12", "2025-01", "2025-02", "2025-03"]
    assert list(s.values) == [1000, 1100, 1200, 1250]


def test_selected_food_sheet_is_required(tmp_path):
    pd.DataFrame([[1]]).to_excel(tmp_path / "junk.xlsx", header=False, index=False)
    assert nbs.load(tmp_path) == []


def test_overview(tmp_path):
    months = pd.period_range("2025-01", "2026-01", freq="M")
    for k, m in enumerate(months):
        prev, last_year = m - 1, m - 12
        hdr = [f"Average of {last_year.strftime('%b-%y')}", f"Average of {prev.strftime('%b-%y')}", f"Average of {m.strftime('%B-%y')}"]
        write(tmp_path, f"{k:02d}.xlsx", "Selected Food", hdr,
              [("Tomatoes, fresh", 0, 1000 + 10 * (k - 1), 1000 + 10 * k, "Lagos (2000)", "Ekiti (900)")],
              zones=[["Tomatoes, fresh", 1100, 900, 950, 1200, 1300, 1400]])
    o = nbs.build_overview(tmp_path)
    assert o["latest_month"] == "2026-01" and o["months"][0] == "2024-12"
    t = o["items"][0]
    assert t["name"] == "Tomatoes" and t["unit"] == "per kg" and t["price"] == 1120
    assert t["mom"] == round(100 * (1120 / 1110 - 1), 1)
    assert t["yoy"] == round(100 * (1120 / 1000 - 1), 1)
    assert t["low"] == {"state": "Ekiti", "price": 900} and t["zones"]["North East"] == 900
    assert len(t["history"]) == len(o["months"])


def test_real_files_if_present():
    folder = Path(__file__).resolve().parent.parent / "data" / "raw" / "nbs"
    if not any(folder.glob("*.xlsx")):
        pytest.skip("no NBS files")
    o = nbs.build_overview(folder)
    assert len(o["items"]) >= 30
    assert all(i["unit"] for i in o["items"]), [i["name"] for i in o["items"] if not i["unit"]]
    assert sum(i["price"] is not None for i in o["items"]) >= 30
