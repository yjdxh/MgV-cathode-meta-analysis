"""B1. Between-paper heterogeneity of reported capacities.
 (a) 7 models: random 5-fold CV vs paper-grouped 5-fold CV (3 repeats each) on log10 capacity
 (b) leakage control: paper identity + current only, random CV
 (c) mixed model: share of variance attributable to the paper (ICC) after test conditions
 (d) spread of pristine orthorhombic V2O5 controls across papers
Usage: python scripts/11_heterogeneity.py [--subset all|nonaqueous] ; cached per model in results/B/cache"""
import sys, json, time, argparse, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import statsmodels.formula.api as smf
from src.planB_common import rate_rows, design, S_FEATS, T_FEATS, OUT
ap = argparse.ArgumentParser(); ap.add_argument("--subset", default="all"); a = ap.parse_args()
r, _ = rate_rows()
if a.subset == "nonaqueous": r = r[r.is_aqueous != 1]
X = design(r, S_FEATS + T_FEATS); y = r.log10_cap.values; g = r.ref_id.values
imp = lambda: SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
MODELS = {
 "RF": make_pipeline(imp(), RandomForestRegressor(500, min_samples_leaf=2, max_features=0.5, random_state=42, n_jobs=-1)),
 "XGB": make_pipeline(imp(), XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, verbosity=0)),
 "LGBM": make_pipeline(imp(), LGBMRegressor(n_estimators=400, num_leaves=15, learning_rate=0.05, min_child_samples=8, subsample=0.8, subsample_freq=1, random_state=42, verbose=-1, n_jobs=4)),
 "CatBoost": make_pipeline(imp(), CatBoostRegressor(iterations=400, depth=5, learning_rate=0.05, random_state=42, verbose=0, thread_count=4, allow_writing_files=False)),
 "GBDT": make_pipeline(imp(), GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)),
 "SVR": make_pipeline(imp(), StandardScaler(), SVR(C=3, gamma="scale", epsilon=0.05)),
 "KNN": make_pipeline(imp(), StandardScaler(), KNeighborsRegressor(7, weights="distance")),
}
cache = OUT / "cache"; cache.mkdir(exist_ok=True)
def cvs(model, X, y, groups=None, reps=3):
    out = []
    for k in range(reps):
        if groups is None: cv = KFold(5, shuffle=True, random_state=k); out += list(cross_val_score(model, X, y, cv=cv, scoring="r2"))
        else:
            # shuffle group labels so GroupKFold folds differ between repeats
            u = np.unique(groups); perm = dict(zip(u, np.random.default_rng(k).permutation(len(u))))
            gg = np.array([perm[v] for v in groups]); out += list(cross_val_score(model, X, y, groups=gg, cv=GroupKFold(5), scoring="r2"))
    return np.mean(out), np.std(out)
import os; BUDGET = float(os.environ.get("TIME_BUDGET", "inf"))  # seconds; results are cached per model, so a run can be resumed
rows = []; T0 = time.time()
for name, m in MODELS.items():
    f = cache / f"cv_{a.subset}_{name}.json"
    if f.exists(): rows.append(json.load(open(f))); continue
    if time.time() - T0 > BUDGET: print("time budget reached; rerun to continue"); break
    rm, rs = cvs(m, X, y); gm, gs = cvs(m, X, y, g)
    d = dict(model=name, random_R2=rm, random_sd=rs, group_R2=gm, group_sd=gs); json.dump(d, open(f, "w")); rows.append(d); print(d, flush=True)
if len(rows) == len(MODELS):
    CVT = pd.DataFrame(rows); CVT["gap"] = CVT.random_R2 - CVT.group_R2
    # leakage control: only paper identity + current
    Xp = pd.get_dummies(r.ref_id, dtype=float).assign(log10_current=r.log10_current.values)
    lm, ls = cvs(make_pipeline(RandomForestRegressor(500, min_samples_leaf=2, random_state=42, n_jobs=-1)), Xp, y)
    tm, ts = cvs(MODELS["RF"], r[["log10_current"]].values, y); tg, _ = cvs(MODELS["RF"], r[["log10_current"]].values, y, g)
    CVT = pd.concat([CVT, pd.DataFrame([dict(model="RF: paper-ID + current only", random_R2=lm, random_sd=ls, group_R2=np.nan),
                                    dict(model="RF: current only", random_R2=tm, random_sd=ts, group_R2=tg)])])
    CVT.to_csv(OUT / f"B1_cv_comparison_{a.subset}.csv", index=False); print(CVT.round(3).to_string())
    # mixed model ICC
    d = r.copy(); d["el"] = d.electrolyte_class.fillna("unk"); d["hf"] = d.host_family.fillna("unk"); d["is_aqueous"] = d.is_aqueous.fillna(0)
    res = {}
    for lab, form in [("null", "log10_cap ~ log10_current"), ("test+host", "log10_cap ~ log10_current + C(el) + C(hf)" + (" + is_aqueous" if d.is_aqueous.nunique() > 1 else ""))]:
        mm = smf.mixedlm(form, d, groups=d.ref_id).fit(reml=True)
        vp = float(mm.cov_re.iloc[0, 0]); ve = float(mm.scale); res[lab] = dict(var_paper=vp, var_resid=ve, ICC=vp / (vp + ve), n=len(d), papers=d.ref_id.nunique())
    json.dump(res, open(OUT / f"B1_icc_{a.subset}.json", "w"), indent=1); print(res)
    # pristine ortho-V2O5 controls
    v = r[(r.is_control == "Y") & (r.host_family == "V2O5_ortho")][["ref_id", "sample_id", "current_mAg", "capacity_mAhg", "electrolyte_class", "source_loc"]]
    v.sort_values(["current_mAg", "ref_id"]).to_csv(OUT / "B1_pristine_V2O5_controls.csv", index=False)
