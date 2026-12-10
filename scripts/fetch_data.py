"""Download the WFP market price dataset for Nigeria from HDX.

Source: World Food Programme, "Nigeria - Food Prices", Humanitarian Data
Exchange (https://data.humdata.org/dataset/wfp-food-prices-for-nigeria),
licensed CC BY-IGO. Looked up through HDX's public CKAN API so a renamed file
is still found.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

API = "https://data.humdata.org/api/3/action/package_show?id=wfp-food-prices-for-nigeria"
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "wfp_food_prices_nga.csv"
UA = {"User-Agent": "naija-food-prices/1.0 (+https://github.com/ayoadeiyiade/naija-food-prices)"}


def get(url: str, timeout: int = 180) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def main() -> None:
    meta = json.loads(get(API))["result"]
    csvs = [r for r in meta["resources"] if r.get("format", "").lower() == "csv" or r.get("url", "").endswith(".csv")]
    pick = next((r for r in csvs if "wfp_food_prices_nga" in r.get("url", "") and "qc" not in r.get("url", "")), None) or (csvs[0] if csvs else None)
    if not pick:
        sys.exit("No CSV resource found on the HDX dataset page")
    body = get(pick["url"])
    lines = body.count(b"\n")
    if lines < 1000:
        sys.exit(f"Download looks too small ({lines} lines); keeping the previous file")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(body)
    print(f"saved {OUT.name}: {len(body) / 1e6:.1f} MB, {lines} lines, from {pick['url']}")


if __name__ == "__main__":
    main()
