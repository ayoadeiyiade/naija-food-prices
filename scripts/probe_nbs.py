"""One-off check: can a GitHub runner reach the NBS microdata catalogue, and
what do the Selected Food Price Watch files look like? Prints only."""
import io, re, sys, urllib.request, zipfile
import pandas as pd

BASE = "https://microdata.nigerianstat.gov.ng/index.php/catalog/162"
UA = {"User-Agent": "naija-food-prices/1.0 (+https://github.com/ayoadeiyiade/naija-food-prices)"}

def get(url, timeout=120):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.status, r.headers.get("Content-Type"), r.read()

for page in ("", "/related-materials"):
    try:
        st, ct, body = get(BASE + page)
        html = body.decode("utf-8", "ignore")
        links = sorted(set(re.findall(r"catalog/162/download/(\d+)", html)), key=int)
        titles = re.findall(r"Selected Food Price Watch[^<\"]{0,40}", html)
        print(f"PAGE {page or '/'}: {st} {ct} {len(body)} bytes, {len(links)} download ids, newest ids {links[-6:]}")
        print("  titles:", sorted(set(t.strip() for t in titles))[:40])
    except Exception as e:
        print(f"PAGE {page or '/'}: FAILED {e!r}")
        links = []

ids = sorted(set(re.findall(r"catalog/162/download/(\d+)", get(BASE + "/related-materials")[2].decode("utf-8", "ignore"))), key=int)
for did in ids[-3:] + ["1240"]:
    try:
        st, ct, body = get(f"{BASE}/download/{did}", timeout=300)
        print(f"\nDOWNLOAD {did}: {st} {ct} {len(body)} bytes, starts {body[:4]!r}")
        files = {}
        if body[:2] == b"PK" and (ct or "").find("sheet") < 0:
            z = zipfile.ZipFile(io.BytesIO(body))
            print("  zip:", z.namelist())
            files = {n: z.read(n) for n in z.namelist() if n.lower().endswith(".xlsx")}
        elif body[:2] == b"PK":
            files = {f"{did}.xlsx": body}
        for name, data in files.items():
            xl = pd.ExcelFile(io.BytesIO(data))
            print(f"  {name}: sheets {xl.sheet_names}")
            for sh in xl.sheet_names[:2]:
                df = xl.parse(sh, header=None, nrows=14)
                print(f"  --- sheet {sh}: shape(first rows) {df.shape}")
                print(df.iloc[:14, :10].to_string(max_colwidth=28))
    except Exception as e:
        print(f"DOWNLOAD {did}: FAILED {e!r}")
