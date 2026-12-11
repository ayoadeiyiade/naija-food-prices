"""Download the NBS Selected Food Price Watch spreadsheets.

NBS publishes each month as a download on microdata catalogue 162, usually a
ZIP holding a PDF report and an Excel table. We keep only the Excel tables, in
data/raw/nbs/<download id>.xlsx, and remember which downloads we have already
looked at (data/raw/nbs/manifest.json) so a weekly run only fetches new months.

    python scripts/fetch_nbs.py
"""

from __future__ import annotations

import io
import json
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "raw" / "nbs"
MANIFEST = DEST / "manifest.json"
CATALOG = "https://microdata.nigerianstat.gov.ng/index.php/catalog/162"
UA = {"User-Agent": "naija-food-prices/1.0 (+https://github.com/ayoadeiyiade/naija-food-prices)"}


def get(url: str, timeout: int = 300) -> tuple[str, bytes]:
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.headers.get("Content-Type") or "", r.read()
        except Exception as e:  # NBS is slow and sometimes drops connections
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last!r}")


def download_ids(html: str) -> list[str]:
    return sorted(set(re.findall(r"catalog/162/download/(\d+)", html)), key=int)


def excel_payloads(body: bytes) -> list[bytes]:
    """Excel files inside a download: the download itself if it is an xlsx,
    or every xlsx inside it if it is a ZIP. PDFs and anything else give []."""
    if body[:2] != b"PK":
        return []
    z = zipfile.ZipFile(io.BytesIO(body))
    names = z.namelist()
    if "[Content_Types].xml" in names:  # the download is itself an xlsx
        return [body]
    return [z.read(n) for n in sorted(names)
            if n.lower().endswith(".xlsx") and not n.split("/")[-1].startswith("~$")]


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    _, page = get(CATALOG + "/related-materials", timeout=120)
    ids = download_ids(page.decode("utf-8", "ignore"))
    print(f"{len(ids)} downloads listed, {len(manifest)} already checked")
    new = 0
    for did in ids:
        if did in manifest:
            continue
        try:
            _, body = get(f"{CATALOG}/download/{did}")
        except RuntimeError as e:
            print(f"  {did}: {e}")  # try again next week, do not record it
            continue
        files = []
        for i, data in enumerate(excel_payloads(body)):
            name = f"{did}.xlsx" if i == 0 else f"{did}_{i}.xlsx"
            (DEST / name).write_bytes(data)
            files.append(name)
        manifest[did] = files
        new += 1
        print(f"  {did}: {files or 'no Excel file'}")
    MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"checked {new} new downloads")
    return 0


if __name__ == "__main__":
    sys.exit(main())
