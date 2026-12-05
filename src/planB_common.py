"""Shared helpers for the plan-B analyses (heterogeneity, paired within-paper effects, rate exponent)."""
import pathlib, numpy as np, pandas as pd
from .preprocess import load_database, engineer, ROOT
OUT = ROOT / "results/B"; OUT.mkdir(parents=True, exist_ok=True)
S_FEATS = ["d_interlayer_nm", "water_n_per_V", "guest_x_per_V", "guest_radius_pm", "guest_charge", "ssa_m2g", "anneal_T_C"]
T_FEATS = ["log10_current", "contains_Cl", "is_aqueous", "temperature_C", "V_low", "V_high"]
ONEHOT = ["host_family", "electrolyte_class"]
METAL = {"Li+", "Na+", "K+", "NH4+", "Mg2+", "Ca2+", "Mn2+", "Zn2+", "Al3+", "Cu2+", "Fe3+", "H+", "multiple"}

def rate_rows(path=None):
    """Rate-type capacity rows of Mg2+-carrier systems (hybrid Li/Na cells removed by engineer())."""
    df = engineer(load_database(path or ROOT / "data/MgV_database.xlsx"))
    r = df[(df.record_type == "rate") & df.capacity_mAhg.notna() & df.current_mAg.notna() & (df.capacity_mAhg > 0)].copy()
    r["log10_cap"] = np.log10(r.capacity_mAhg)
    r["series"] = (r.ref_id + "|" + r.sample_id.astype(str) + "|" + r.electrolyte_formula.astype(str) + "|" + r.temperature_C.astype(str))
    return r, df

def design(d, feats, onehot=ONEHOT):
    X = d[feats].astype(float)
    for c in onehot: X = X.join(pd.get_dummies(d[c].astype(str), prefix=c, dtype=float))
    return X

def cluster_boot_mean(values, groups, n=4000, seed=0):
    """Mean of paper-level means with a cluster (paper) bootstrap 95% CI."""
    s = pd.Series(values).groupby(np.asarray(groups)).mean()
    rng = np.random.default_rng(seed); v = s.values
    if len(v) < 2: return float(v.mean()) if len(v) else np.nan, np.nan, np.nan, len(v)
    b = rng.choice(v, (n, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(v)
