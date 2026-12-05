"""B2. Within-paper paired effects: modified sample vs the paper's own control, same current, electrolyte and temperature.
Effect size lnRR = ln(C_mod / C_ctrl). Paper is the unit of inference (cluster bootstrap, mixed models).
Outputs results/B/B2_*.csv/json"""
import sys, json, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from src.planB_common import rate_rows, cluster_boot_mean, METAL, OUT
from src.preprocess import load_database, engineer, ROOT as R0
r, full = rate_rows()
KEY = ["ref_id", "current_mAg", "electrolyte_formula", "temperature_C"]
ctrl = r[r.is_control == "Y"]; mod = r[r.is_control != "Y"]
STRUCT = ["guest_species", "water_n_per_V", "d_interlayer_nm", "ssa_m2g", "carbon_composite", "oxygen_vacancy", "morphology", "host_family", "anneal_T_C", "guest_x_per_V"]
c = ctrl[KEY + ["sample_id", "capacity_mAhg"] + STRUCT].drop_duplicates(KEY)
P = mod.merge(c, on=KEY, suffixes=("", "_c"))
P["lnRR"] = np.log(P.capacity_mAhg / P.capacity_mAhg_c)
P["d_d"] = P.d_interlayer_nm - P.d_interlayer_nm_c
P["d_water"] = P.water_n_per_V - P.water_n_per_V_c
P["d_lnSSA"] = np.log(P.ssa_m2g) - np.log(P.ssa_m2g_c)

def strategy(x):
    g, gc = str(x.guest_species), str(x.guest_species_c)
    if g != gc and g in METAL: return "metal-ion pre-intercalation"
    if g != gc and g in ("organic_small", "polymer"): return "organic/polymer pillaring"
    if (g != gc and g == "H2O_only") or (pd.notna(x.d_water) and abs(x.d_water) > 0.05): return "hydration / water content"
    if str(x.carbon_composite) != str(x.carbon_composite_c) and str(x.carbon_composite) not in ("none", "nan"): return "conductive compositing"
    if str(x.oxygen_vacancy) == "Y" and str(x.oxygen_vacancy_c) != "Y": return "defect engineering"
    if str(x.host_family) != str(x.host_family_c): return "phase change"
    return "morphology / other"
P["strategy"] = P.apply(strategy, axis=1)
P.to_csv(OUT / "B2_pairs.csv", index=False)

res = {"n_pairs": len(P), "n_papers": int(P.ref_id.nunique()), "share_pairs_positive": float((P.lnRR > 0).mean()),
       "share_papers_positive": float((P.groupby("ref_id").lnRR.mean() > 0).mean())}
m, lo, hi, k = cluster_boot_mean(P.lnRR, P.ref_id); res["overall_lnRR"] = [m, lo, hi, k]; res["overall_ratio"] = [float(np.exp(v)) for v in (m, lo, hi)]
F = []
for s, d in P.groupby("strategy"):
    m, lo, hi, k = cluster_boot_mean(d.lnRR, d.ref_id)
    F.append(dict(strategy=s, papers=k, pairs=len(d), lnRR=m, lo=lo, hi=hi, ratio=np.exp(m), ratio_lo=np.exp(lo), ratio_hi=np.exp(hi)))
F = pd.DataFrame(F).sort_values("lnRR")
F = F.merge(P.groupby("strategy").capacity_mAhg_c.median().rename("median_ctrl_mAhg").reset_index(), on="strategy"); F.to_csv(OUT / "B2_forest_by_strategy.csv", index=False)

# meta-regressions with random paper intercept
P["log10_I"] = np.log10(P.current_mAg)
MR = {}
for lab, form, sub in [("current", "lnRR ~ log10_I", P),
                       ("delta_d", "lnRR ~ d_d", P.dropna(subset=["d_d"])),
                       ("delta_water", "lnRR ~ d_water", P.dropna(subset=["d_water"])),
                       ("delta_lnSSA", "lnRR ~ d_lnSSA", P.dropna(subset=["d_lnSSA"])),
                       ("delta_d+current", "lnRR ~ d_d + log10_I", P.dropna(subset=["d_d"]))]:
    if sub.ref_id.nunique() < 5: continue
    try:
        f = smf.mixedlm(form, sub, groups=sub.ref_id).fit(reml=True)
        MR[lab] = {"n": len(sub), "papers": int(sub.ref_id.nunique()),
                   **{k: dict(coef=float(f.params[k]), se=float(f.bse[k]), p=float(f.pvalues[k])) for k in f.params.index if k not in ("Group Var",)}}
    except Exception as e: MR[lab] = str(e)
    pp = sub.groupby("ref_id").mean(numeric_only=True); x = form.split("~")[1].split("+")[0].strip()
    if x in pp and pp[x].notna().sum() > 4:
        rho = spearmanr(pp[x], pp.lnRR, nan_policy="omit"); MR[lab]["paper_level_spearman"] = [float(rho.statistic), float(rho.pvalue), int(pp[x].notna().sum())]
# baseline-strength check: are large gains reported against weak controls?
P["ln_ctrl"] = np.log(P.capacity_mAhg_c)
f = smf.mixedlm("lnRR ~ ln_ctrl + log10_I", P, groups=P.ref_id).fit(reml=True)
MR["control_strength"] = {"n": len(P), "papers": int(P.ref_id.nunique()), **{k: dict(coef=float(f.params[k]), se=float(f.bse[k]), p=float(f.pvalues[k])) for k in ("ln_ctrl", "log10_I")}}
pp = P.groupby("ref_id")[["ln_ctrl", "lnRR"]].mean(); rho = spearmanr(pp.ln_ctrl, pp.lnRR)
MR["control_strength"]["paper_level_spearman"] = [float(rho.statistic), float(rho.pvalue), len(pp)]
# strategy effects adjusted for control strength (evaluated at median control capacity)
P["ln_ctrl_c"] = P.ln_ctrl - np.log(P.capacity_mAhg_c.median())
keep = P.groupby("strategy").ref_id.nunique(); Q = P[P.strategy.isin(keep[keep >= 3].index)]
fa = smf.mixedlm("lnRR ~ 0 + C(strategy) + ln_ctrl_c", Q, groups=Q.ref_id).fit(reml=True)
ci = fa.conf_int()
ADJ = pd.DataFrame([dict(strategy=k.split("[")[1].rstrip("]"), lnRR_adj=fa.params[k], lo=ci.loc[k, 0], hi=ci.loc[k, 1], p=fa.pvalues[k])
                    for k in fa.params.index if k.startswith("C(strategy)")])
ADJ["ratio_adj"] = np.exp(ADJ.lnRR_adj); ADJ["ratio_lo"] = np.exp(ADJ.lo); ADJ["ratio_hi"] = np.exp(ADJ.hi)
ADJ.to_csv(OUT / "B2_forest_adjusted_for_control.csv", index=False); print(ADJ.round(3).to_string())
sub = P.dropna(subset=["d_d"]); fd = smf.mixedlm("lnRR ~ d_d + ln_ctrl", sub, groups=sub.ref_id).fit(reml=True)
MR["delta_d+control"] = {"n": len(sub), "papers": int(sub.ref_id.nunique()), **{k: dict(coef=float(fd.params[k]), se=float(fd.bse[k]), p=float(fd.pvalues[k])) for k in ("d_d", "ln_ctrl")}}
lopo = []
for rid in sub.ref_id.unique():
    t = sub[sub.ref_id != rid]; ft = smf.mixedlm("lnRR ~ d_d + ln_ctrl", t, groups=t.ref_id).fit(reml=True)
    lopo.append(dict(dropped=rid, coef=float(ft.params["d_d"]), p=float(ft.pvalues["d_d"])))
pd.DataFrame(lopo).to_csv(OUT / "B2_delta_d_leave_one_paper_out.csv", index=False)
t = sub[sub.d_d.abs() < 1]; ft = smf.mixedlm("lnRR ~ d_d + ln_ctrl", t, groups=t.ref_id).fit(reml=True)
MR["delta_d+control"]["LOPO_max_p"] = max(x["p"] for x in lopo); MR["delta_d+control"]["LOPO_min_coef"] = min(x["coef"] for x in lopo)
MR["delta_d+control"]["abs_dd_lt_1nm"] = dict(n=len(t), papers=int(t.ref_id.nunique()), coef=float(ft.params["d_d"]), p=float(ft.pvalues["d_d"]))
print("delta_d+control", MR["delta_d+control"])
F2 = P.groupby("strategy").capacity_mAhg_c.median().rename("median_control_capacity")
res["meta_regression"] = MR

# within-series current dependence: slope of lnRR vs log10 I for pairs measured at >=3 currents
S = []
for (rid, sid, el), d in P.groupby(["ref_id", "sample_id", "electrolyte_formula"]):
    if d.current_mAg.nunique() >= 3:
        b = np.polyfit(np.log10(d.current_mAg), d.lnRR, 1)[0]; S.append(dict(ref_id=rid, sample_id=sid, slope=b, strategy=d.strategy.iloc[0], n=len(d)))
S = pd.DataFrame(S); S.to_csv(OUT / "B2_gain_vs_current_slopes.csv", index=False)
if len(S): m, lo, hi, k = cluster_boot_mean(S.slope, S.ref_id); res["gain_slope_per_decade_current"] = [m, lo, hi, k, len(S)]

# cycling retention pairs
cy = engineer(load_database(R0 / "data/MgV_database.xlsx"))
cy = cy[(cy.record_type == "cycling") & cy.retention_pct.notna() & cy.current_mAg.notna()]
cc = cy[cy.is_control == "Y"][["ref_id", "current_mAg", "electrolyte_formula", "retention_pct", "cycles_N"]].drop_duplicates(["ref_id", "current_mAg", "electrolyte_formula"])
RP = cy[cy.is_control != "Y"].merge(cc, on=["ref_id", "current_mAg", "electrolyte_formula"], suffixes=("", "_c"))
RP = RP[(RP.cycles_N.isna()) | (RP.cycles_N_c.isna()) | (RP.cycles_N == RP.cycles_N_c)]
RP["d_ret"] = RP.retention_pct - RP.retention_pct_c; RP.to_csv(OUT / "B2_retention_pairs.csv", index=False)
if len(RP): m, lo, hi, k = cluster_boot_mean(RP.d_ret, RP.ref_id); res["retention_gain_pct_points"] = [m, lo, hi, k, len(RP)]
json.dump(res, open(OUT / "B2_summary.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print(F.round(3).to_string()); print(P.strategy.value_counts().to_dict())
