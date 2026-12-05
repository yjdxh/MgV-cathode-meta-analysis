"""B3. Rate exponent b per sample: log10 C = a + b·log10 I (samples with >=3 currents spanning >=0.5 decade).
b is a within-paper, dimensionless kinetic descriptor (less affected by paper-level capacity offsets).
 (a) is b predictable across papers from structure/test features?  (RF, paper-grouped CV, permutation test)
 (b) interpretable associations: paper-level Spearman + mixed models; SHAP on RF
Outputs results/B/B3_*"""
import sys, json, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score, cross_val_predict
import statsmodels.formula.api as smf
import shap
from src.planB_common import rate_rows, design, S_FEATS, OUT
r, _ = rate_rows()
rows = []
for k, d in r.groupby("series"):
    d = d.groupby("current_mAg", as_index=False).capacity_mAhg.mean()
    if len(d) < 3: continue
    x = np.log10(d.current_mAg.values); y = np.log10(d.capacity_mAhg.values)
    if x.max() - x.min() < 0.5: continue
    b, a = np.polyfit(x, y, 1); pred = a + b * x; r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    meta = r[r.series == k].iloc[0]
    rows.append(dict(series=k, b=b, a=a, fit_R2=r2, n_cur=len(d), I_min=d.current_mAg.min(), I_max=d.current_mAg.max(),
                     C_at_100=10 ** (a + 2 * b), **{c: meta[c] for c in ["ref_id", "sample_id", "is_control", "host_family", "guest_species", "electrolyte_class",
                     "contains_Cl", "is_aqueous", "temperature_C", "carbon_composite", "morphology"] + S_FEATS}))
B = pd.DataFrame(rows); B["log10_Imin"] = np.log10(B.I_min); B["log10_span"] = np.log10(B.I_max / B.I_min)
B.to_csv(OUT / "B3_rate_exponents.csv", index=False)
res = {"n_series": len(B), "papers": int(B.ref_id.nunique()), "b_median": float(B.b.median()), "b_IQR": [float(B.b.quantile(.25)), float(B.b.quantile(.75))],
       "fit_R2_median": float(B.fit_R2.median())}
# (a) predictability
feats = S_FEATS + ["contains_Cl", "is_aqueous", "temperature_C", "log10_Imin", "log10_span"]
X = design(B, feats, onehot=["host_family"]); y = B.b.values; g = B.ref_id.values
m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), RandomForestRegressor(500, min_samples_leaf=3, max_features=0.5, random_state=0, n_jobs=-1))
cv = GroupKFold(5); sc = cross_val_score(m, X, y, groups=g, cv=cv, scoring="r2")
rng = np.random.default_rng(0); perm = []
for _ in range(30):  # permutation null: shuffle b across papers
    perm.append(cross_val_score(m, X, rng.permutation(y), groups=g, cv=cv, scoring="r2").mean())
res["RF_groupCV_R2"] = [float(sc.mean()), float(sc.std())]; res["perm_null_R2_95pct"] = float(np.percentile(perm, 95))
res["perm_p"] = float((np.array(perm) >= sc.mean()).mean())
# SHAP on full fit
m.fit(X, y); Xt = m[:-1].transform(X); sv = shap.TreeExplainer(m[-1]).shap_values(Xt)[:, :X.shape[1]]
imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False); imp.to_csv(OUT / "B3_shap_importance.csv", header=["mean_abs_shap"])
pd.DataFrame(sv, columns=X.columns).to_csv(OUT / "B3_shap_values.csv", index=False)
# (b) associations
A = {}
for f in ["d_interlayer_nm", "water_n_per_V", "guest_radius_pm", "ssa_m2g", "log10_Imin", "contains_Cl"]:
    s = B[[f, "b"]].dropna()
    if len(s) > 6: rho = spearmanr(s[f], s.b); A[f] = dict(n=len(s), papers=int(B.loc[s.index].ref_id.nunique()), spearman=float(rho.statistic), p=float(rho.pvalue))
for f in ["d_interlayer_nm", "water_n_per_V"]:
    s = B.dropna(subset=[f])
    try:
        fit = smf.mixedlm(f"b ~ {f} + log10_Imin", s, groups=s.ref_id).fit(reml=True)
        A[f]["mixed_coef"] = float(fit.params[f]); A[f]["mixed_p"] = float(fit.pvalues[f])
    except Exception as e: A[f]["mixed_err"] = str(e)
res["associations"] = A
res["b_by_host"] = B.groupby("host_family").b.agg(["count", "median"]).round(3).to_dict("index")
json.dump(res, open(OUT / "B3_summary.json", "w"), indent=1); print(json.dumps(res, indent=1)); print(imp.head(8))
