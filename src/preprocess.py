"""Load the Excel database and build model-ready matrices."""
import json, pathlib, numpy as np, pandas as pd
from .schema import FIELDS, GUEST_RADIUS_PM, GUEST_CHARGE

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config/model_config.json").read_text())
NUMERIC = [f[0] for f in FIELDS if f[2] in ("float", "int")]

def load_database(path):
    df = pd.read_excel(path, sheet_name="samples", skiprows=[1])  # row 2 holds units
    if "verified" in df and (df["verified"].astype(str).str.upper() == "X").any():
        df = df[df["verified"].astype(str).str.upper() != "X"]   # user marks wrong/unusable rows with X
    df = df.dropna(how="all")
    df = df[df["ref_id"].notna()].copy()
    for c in NUMERIC:
        if c in df: df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def validate(df):
    """Return a list of human-readable problems (empty list = OK)."""
    probs = []
    req = [f[0] for f in FIELDS if f[6]]
    for c in req:
        if c not in df: probs.append(f"missing column {c}"); continue
        n = df[c].isna().sum()
        if n: probs.append(f"{c}: {n} empty required cells")
    for f in FIELDS:
        if f[4] and f[0] in df:
            bad = set(df[f[0]].dropna().astype(str)) - set(f[4].split("|"))
            if bad: probs.append(f"{f[0]}: values not in vocabulary {sorted(bad)[:5]}")
    if "d_interlayer_nm" in df:
        out = df[(df.d_interlayer_nm < 0.3) | (df.d_interlayer_nm > 3)]
        if len(out): probs.append(f"d_interlayer_nm outside 0.3–3 nm in rows {list(out.index[:10])} (Å entered as nm?)")
    if "capacity_mAhg" in df:
        out = df[df.capacity_mAhg > 600]
        if len(out): probs.append(f"capacity > 600 mAh/g in rows {list(out.index[:10])} — check")
    return probs

def engineer(df):
    df = df.copy()
    if "system" in df:  # core set: Mg2+ as charge carrier (hybrid Li/Na cells excluded)
        df = df[~df["system"].isin(CFG.get("exclude_systems", []))]
    df["guest_radius_pm"] = df["guest_species"].map(GUEST_RADIUS_PM)
    df["guest_charge"] = df["guest_species"].map(GUEST_CHARGE)
    df["log10_current"] = np.log10(df["current_mAg"].clip(lower=1))
    df["log10_cycles"] = np.log10(df["cycles_N"].clip(lower=1)) if "cycles_N" in df else np.nan
    df["contains_Cl"] = df["contains_Cl"].map({"Y": 1.0, "N": 0.0})          # unknown stays NaN -> imputed
    df["is_aqueous"] = df["water_in_electrolyte"].map({"aqueous": 1.0, "wet_additive": 0.0, "dry": 0.0})
    if "anneal_T_C" in df: df["anneal_T_C"] = df["anneal_T_C"].fillna(0)
    return df

def task_frame(df, task):
    t = CFG["tasks"][task]
    d = df[df["record_type"].isin(t["record_type"]) & df[t["target"]].notna()].copy()
    feats = CFG["structure_features"] + CFG["synthesis_features"] + CFG["test_features"]
    if task == "retention": feats = feats + CFG["retention_extra_features"]
    X = d[feats].astype(float)
    for c in CFG["categorical_onehot"]:
        X = X.join(pd.get_dummies(d[c].astype(str), prefix=c, dtype=float))
    y = d[t["target"]].astype(float).values
    return X, y, d["ref_id"].astype(str).values, d["year"].astype(int).values, d
