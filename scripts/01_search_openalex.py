"""Step 1: retrieve candidate papers on vanadium-based layered cathodes for Mg batteries from OpenAlex.
Output: literature/candidates.csv (one row per unique DOI, with OA status and PDF URL if any)."""
import json, re, time, csv, urllib.parse, urllib.request, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "literature" / "candidates.csv"
MAILTO = "your.email@example.com"  # replace with your e-mail (OpenAlex polite pool)

QUERIES = [
    "magnesium battery vanadium oxide cathode",
    "magnesium ion battery V2O5",
    "magnesium battery vanadate cathode",
    "Mg battery layered vanadium",
    "magnesium storage vanadium oxide interlayer",
    "magnesium ion hydrated vanadium pentoxide",
    "Mg2+ intercalation V2O5",
    "magnesium battery bilayer V2O5",
    "magnesium battery pre-intercalated vanadium",
    "rechargeable magnesium battery vanadium cathode",
    "magnesium ion battery NH4V4O10",
    "magnesium battery VO2 cathode",
    "magnesium battery V3O7 cathode",
    "magnesium battery V6O13",
    "magnesium battery VOPO4",
]
TITLE_MG = re.compile(r"magnesium|\bMg\b|Mg2\+|Mg-ion|Mg ion|Mg‐ion|Mg batter", re.I)
TITLE_V = re.compile(r"vanad|V2O5|V\s?2\s?O\s?5|V3O7|V6O13|VO2|V4O10|V3O8|VOPO4|V2O3|V5O12|VOx", re.I)

def get(url):
    for k in range(4):
        try:
            with urllib.request.urlopen(url, timeout=40) as r:
                return json.load(r)
        except Exception as e:
            time.sleep(2 + 3 * k)
    raise RuntimeError(url)

rows = {}
for q in QUERIES:
    for page in (1, 2, 3):  # up to 600 per query (cursor paging needs an API key)
        params = {
            "search": q,
            "filter": "from_publication_date:2015-01-01,type:article",
            "per-page": "200", "page": str(page), "mailto": MAILTO,
            "select": "id,doi,title,publication_year,primary_location,open_access,best_oa_location,authorships,cited_by_count",
        }
        d = get("https://api.openalex.org/works?" + urllib.parse.urlencode(params))
        for w in d["results"]:
            t = w.get("title") or ""
            if not (TITLE_MG.search(t) and TITLE_V.search(t)):
                continue
            doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
            key = doi or w["id"]
            if key in rows:
                continue
            src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "")
            oa = w.get("open_access") or {}
            best = w.get("best_oa_location") or {}
            au = w.get("authorships") or []
            rows[key] = dict(
                doi=doi, title=t, year=w.get("publication_year"), journal=src,
                first_author=(au[0]["author"]["display_name"] if au else ""),
                cited_by=w.get("cited_by_count"), is_oa=oa.get("is_oa"),
                oa_status=oa.get("oa_status"), pdf_url=best.get("pdf_url") or "",
                landing_url=best.get("landing_page_url") or "", openalex_id=w["id"],
            )
        if len(d["results"]) < 200:
            break
    print(f"{q!r}: total unique so far {len(rows)}", flush=True)

OUT.parent.mkdir(exist_ok=True, parents=True)
with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    wr = csv.DictWriter(f, fieldnames=list(next(iter(rows.values())).keys()))
    wr.writeheader()
    for r in sorted(rows.values(), key=lambda r: (-(r["year"] or 0), r["title"])):
        wr.writerow(r)
print("saved", OUT, len(rows))
