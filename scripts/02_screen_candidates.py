"""Step 2: rule-based title screening of candidates.csv -> literature/screened.csv
Columns added: auto_include (Y/N/?), exclude_reason, system_guess, needs_manual_check.
Rules are conservative; the user should still glance at every '?' row."""
import re, pathlib, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "literature/candidates.csv")

EXCL = [
    (r"zinc|Zn-ion|Zn‐ion|Zn2\+|Zn\)|Zn ion|zinc-ion", "Zn battery (Mg only as dopant)"),
    (r"hydrogen (storage|sorption)|hydride|photocataly|corrosion|alloy|coating|optical|glasses|compressibility|thermodynamic properties|supercapacitor|potassium ion batter|electrochromic", "not a Mg-battery cathode study"),
    (r"\breview\b|critical review|modification strategies", "review"),
    (r"ab initio|first-principles|DFT and AIMD|molecular dynamics study", "computation only"),
    (r"anode for aqueous|as the anode", "used as anode"),
]
SYS = [(r"aqueous", "aqueous"), (r"Mg[-–/ ]?Li|magnesium[-–]lithium|Mg/Li|lithium-ion hybrid|Mg–Li", "hybrid Mg/Li"),
       (r"Mg[-–/ ]?Na|magnesium[-–]sodium|magnesium/sodium|Mg–Na|Magnesium–Sodium", "hybrid Mg/Na")]

inc, why, sysg = [], [], []
for t in d.title.fillna(""):
    r = next((m for p, m in EXCL if re.search(p, t, re.I)), "")
    if r == "Zn battery (Mg only as dopant)" and re.search(r"magnesium[- ]ion batter|Mg-ion batter|zinc \(magnesium\)|zinc/magnesium", t, re.I):
        r = ""  # dual Zn/Mg study: keep for manual check
    s = next((m for p, m in SYS if re.search(p, t, re.I)), "non-aqueous Mg (default)")
    inc.append("N" if r else ("?" if re.search(r"sulfide|VS4|VS2|selenide|spinel|tunnel|glass|VO2|V2O3|V6O13", t, re.I) else "Y"))
    why.append(r); sysg.append(s)
d["auto_include"], d["exclude_reason"], d["system_guess"] = inc, why, sysg
# de-duplicate same title (OpenAlex sometimes has preprint + VoR)
d["tkey"] = d.title.str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
d = d.sort_values("is_oa", ascending=False).drop_duplicates("tkey").drop(columns="tkey")
d["needs_manual_check"] = (d.auto_include != "N")
d = d.sort_values(["auto_include", "year"], ascending=[False, False])
d.to_csv(ROOT / "literature/screened.csv", index=False, encoding="utf-8-sig")
print(d.auto_include.value_counts().to_dict(), d.system_guess.value_counts().to_dict())
print("OA among Y/?:", d[d.auto_include != "N"].is_oa.value_counts().to_dict())
