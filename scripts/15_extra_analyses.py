"""B4. Additional analyses for the expanded manuscript (light ones; heavy ones in 16_*).
 (a) database landscape stats, (b) temporal trends, (c) within-paper electrolyte swaps,
 (d) b-normalised capacities: does current normalisation remove between-paper variance?, (e) sensitivity of paired results.
Outputs results/B/B4_*.json/csv"""
import sys, json, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, mannwhitneyu
from src.planB_common import rate_rows, cluster_boot_mean, OUT
r, full = rate_rows(); res = {}
db = pd.read_excel(ROOT / "data/MgV_database.xlsx", sheet_name="samples", skiprows=[1])
# (a) landscape
inc = db.groupby("ref_id").year.first()
res["papers_per_year"] = inc.value_counts().sort_index().to_dict()
cov_cols = ["d_interlayer_nm", "water_n_per_V", "guest_x_per_V", "ssa_m2g", "v4_fraction", "anneal_T_C", "loading_mgcm2", "active_wt_pct", "V_low", "V_high", "contains_Cl", "electrolyte_class"]
res["coverage_rate_rows_pct"] = (r[cov_cols].notna().mean() * 100).round(1).to_dict()
res["coverage_papers_pct"] = (r.groupby("ref_id")[cov_cols].apply(lambda d: d.notna().any()).mean() * 100).round(1).to_dict()
res["value_origin"] = db.value_origin.value_counts().to_dict()
res["confidence_papers"] = db.groupby("ref_id").confidence.first().value_counts().to_dict()
res["anode"] = r.anode.value_counts().to_dict()
# (b) temporal trends
b = r[(r.current_mAg >= 50) & (r.current_mAg <= 200)]
rho = spearmanr(b.year, b.capacity_mAhg); pm = b.groupby("ref_id").agg(year=("year", "first"), cap=("capacity_mAhg", "median"))
rho2 = spearmanr(pm.year, pm.cap)
P = pd.read_csv(OUT / "B2_pairs.csv"); pp = P.groupby("ref_id").agg(year=("year", "first"), lnRR=("lnRR", "mean"), ctrl=("capacity_mAhg_c", "median"))
res["trend"] = dict(cap_50_200_vs_year_paper=[float(rho2.statistic), float(rho2.pvalue), len(pm)],
                    gain_vs_year_paper=[float(spearmanr(pp.year, pp.lnRR).statistic), float(spearmanr(pp.year, pp.lnRR).pvalue), len(pp)],
                    ctrl_vs_year_paper=[float(spearmanr(pp.year, pp.ctrl).statistic), float(spearmanr(pp.year, pp.ctrl).pvalue), len(pp)])
pm.to_csv(OUT / "B4_paper_capacity_by_year.csv")
# (c) within-paper electrolyte swaps: same sample, current, temperature; different electrolyte
k = ["ref_id", "sample_id", "current_mAg", "temperature_C"]
E = []
for key, d in r.groupby(k):
    d = d.drop_duplicates("electrolyte_formula")
    if len(d) < 2: continue
    rows = d.to_dict("records")
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, c = rows[i], rows[j]
            wa = a["water_in_electrolyte"] != "dry"; wc = c["water_in_electrolyte"] != "dry"
            if wa != wc: kind, num, den = "water (wet/aqueous vs dry)", (a if wa else c), (c if wa else a)
            elif a["contains_Cl"] != c["contains_Cl"] and pd.notna(a["contains_Cl"]) and pd.notna(c["contains_Cl"]):
                kind, num, den = "chloride (Cl vs Cl-free)", (a if a["contains_Cl"] == 1 else c), (c if a["contains_Cl"] == 1 else a)
            else:
                kind = "solvent/salt"; num, den = (a, c) if a["capacity_mAhg"] >= c["capacity_mAhg"] else (c, a)
            E.append(dict(ref_id=key[0], sample_id=key[1], current_mAg=key[2], kind=kind, el_num=num["electrolyte_formula"], el_den=den["electrolyte_formula"],
                          lnR=np.log(num["capacity_mAhg"] / den["capacity_mAhg"])))
E = pd.DataFrame(E); E.to_csv(OUT / "B4_electrolyte_swaps.csv", index=False)
res["electrolyte_swaps"] = {"n": len(E), "papers": int(E.ref_id.nunique()), "median_abs_fold": float(np.exp(E.lnR.abs().median())),
                            "max_abs_fold": float(np.exp(E.lnR.abs().max()))}
for kd, d in E.groupby("kind"):
    m, lo, hi, n = cluster_boot_mean(d.lnR, d.ref_id); res["electrolyte_swaps"][kd] = dict(papers=n, pairs=len(d), ratio=float(np.exp(m)), lo=float(np.exp(lo)) if n > 1 else None, hi=float(np.exp(hi)) if n > 1 else None)
# (d) normalisation by rate exponent
B = pd.read_csv(OUT / "B3_rate_exponents.csv"); bmed = B.b.median()
r["log10_C100_univ"] = r.log10_cap + bmed * (np.log10(100) - r.log10_current)
d1 = r.groupby("series").agg(ref_id=("ref_id", "first"), y=("log10_C100_univ", "mean"))
B["log10_C100_own"] = B.a + B.b * 2
def icc(df, y, form=None):
    f = smf.mixedlm(f"{y} ~ 1", df, groups=df.ref_id).fit(reml=True); vp = float(f.cov_re.iloc[0, 0]); ve = float(f.scale); return dict(ICC=vp / (vp + ve), var_paper=vp, var_resid=ve, n=len(df), papers=int(df.ref_id.nunique()))
res["icc_normalised"] = {"records_universal_b": icc(r.assign(yy=r.log10_C100_univ), "yy"),
                         "series_mean_universal_b": icc(d1.reset_index(), "y"),
                         "series_own_fit": icc(B, "log10_C100_own")}
r[["ref_id", "series", "current_mAg", "capacity_mAhg", "log10_C100_univ"]].to_csv(OUT / "B4_normalised_capacity.csv", index=False)
# (e) sensitivity of paired analysis
S = pd.read_excel(ROOT / "data/MgV_database.xlsx", sheet_name="paper_status")
low = set(S[S.confidence == "low"].ref_id); chk = db[["ref_id", "sample_id", "current_mAg", "electrolyte_formula", "chk_capacity"]]
P2 = P.merge(chk.rename(columns={"chk_capacity": "chk"}).drop_duplicates(["ref_id", "sample_id", "current_mAg", "electrolyte_formula"]), on=["ref_id", "sample_id", "current_mAg", "electrolyte_formula"], how="left")
P2["ln_ctrl"] = np.log(P2.capacity_mAhg_c)
scen = {"main": P2, "non-aqueous only": P2[P2.water_in_electrolyte != "aqueous"], "excl. low-confidence papers": P2[~P2.ref_id.isin(low)],
        "values found verbatim only": P2[P2.chk == "ok"], "one pair per paper (lowest current)": P2.sort_values("current_mAg").drop_duplicates("ref_id"),
        "currents ≤ 500 mA g⁻¹": P2[P2.current_mAg <= 500], "excl. R023": P2[P2.ref_id != "R023"]}
SEN = []
for nm, d in scen.items():
    m, lo, hi, n = cluster_boot_mean(d.lnRR, d.ref_id); row = dict(scenario=nm, papers=n, pairs=len(d), ratio=np.exp(m), lo=np.exp(lo), hi=np.exp(hi))
    try:
        f = smf.mixedlm("lnRR ~ ln_ctrl", d, groups=d.ref_id).fit(reml=True); row.update(ctrl_coef=f.params["ln_ctrl"], ctrl_p=f.pvalues["ln_ctrl"])
    except Exception: pass
    pp = d.groupby("ref_id")[["ln_ctrl", "lnRR"]].mean(); row["paper_rho"] = spearmanr(pp.ln_ctrl, pp.lnRR).statistic
    SEN.append(row)
SEN = pd.DataFrame(SEN); SEN.to_csv(OUT / "B4_sensitivity_paired.csv", index=False)
# retention pairs by strategy
RP = pd.read_csv(OUT / "B2_retention_pairs.csv")
st = P.drop_duplicates(["ref_id", "sample_id"])[["ref_id", "sample_id", "strategy"]]
RP = RP.merge(st, on=["ref_id", "sample_id"], how="left"); RP.strategy = RP.strategy.fillna("unmatched"); RP.to_csv(OUT / "B4_retention_pairs_strategy.csv", index=False)
res["retention_by_strategy"] = RP.groupby("strategy").agg(pairs=("d_ret", "size"), papers=("ref_id", "nunique"), median=("d_ret", "median")).to_dict("index")
json.dump(res, open(OUT / "B4_summary.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float)); print(SEN.round(3).to_string())
