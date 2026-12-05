"""Additional analyses added during peer review (Supplementary Tables S9-S15 and new numbers in Sections 3.2-3.8).
Outputs results/B/revision/R*.csv|json. Run after scripts 11-16.
Usage: python scripts/19_revision_analyses.py [part ...]   (no argument = all parts)
Parts: iccsub metrics hyper missing pairs strategy electrolyte control power icc misc
Optional: SUBSETS=all or SUBSETS=nonaqueous to run "metrics" for one subset (results are merged).
Table S8 (search recall check) is not produced here; it records a manual OpenAlex query, see results/B/revision/R11_*."""
import sys, json, time, pathlib, re; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.model_selection import GroupKFold, KFold, cross_validate, RandomizedSearchCV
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
from scipy.stats import spearmanr, norm
from src.planB_common import rate_rows, design, S_FEATS, T_FEATS, OUT, cluster_boot_mean
R = OUT / "revision"; R.mkdir(exist_ok=True)
PARTS = sys.argv[1:] or ["iccsub", "metrics", "hyper", "missing", "pairs", "strategy", "electrolyte", "control", "power", "icc", "misc"]
r_all, full = rate_rows()
imp = lambda: SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
def models():  # identical to scripts/11_heterogeneity.py
    return {
     "RF": make_pipeline(imp(), RandomForestRegressor(500, min_samples_leaf=2, max_features=0.5, random_state=42, n_jobs=-1)),
     "XGB": make_pipeline(imp(), XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, verbosity=0)),
     "LGBM": make_pipeline(imp(), LGBMRegressor(n_estimators=400, num_leaves=15, learning_rate=0.05, min_child_samples=8, subsample=0.8, subsample_freq=1, random_state=42, verbose=-1, n_jobs=4)),
     "CatBoost": make_pipeline(imp(), CatBoostRegressor(iterations=400, depth=5, learning_rate=0.05, random_state=42, verbose=0, thread_count=4, allow_writing_files=False)),
     "GBDT": make_pipeline(imp(), GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)),
     "SVR": make_pipeline(imp(), StandardScaler(), SVR(C=3, gamma="scale", epsilon=0.05)),
     "KNN": make_pipeline(imp(), StandardScaler(), KNeighborsRegressor(7, weights="distance")),
    }
def defaults():  # library defaults (sensitivity)
    return {
     "RF": make_pipeline(imp(), RandomForestRegressor(random_state=42, n_jobs=-1)),
     "XGB": make_pipeline(imp(), XGBRegressor(random_state=42, n_jobs=4, verbosity=0)),
     "LGBM": make_pipeline(imp(), LGBMRegressor(random_state=42, verbose=-1, n_jobs=4)),
     "CatBoost": make_pipeline(imp(), CatBoostRegressor(random_state=42, verbose=0, thread_count=4, allow_writing_files=False)),
     "GBDT": make_pipeline(imp(), GradientBoostingRegressor(random_state=42)),
     "SVR": make_pipeline(imp(), StandardScaler(), SVR()),
     "KNN": make_pipeline(imp(), StandardScaler(), KNeighborsRegressor()),
    }
SC = {"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}
def folds(groups, reps=3, n=None):
    """Same fold scheme as scripts/11_heterogeneity.py (random KFold seeds 0-2; GroupKFold after label permutation seeds 0-2)."""
    out = []
    for k in range(reps):
        if groups is None: out.append((KFold(5, shuffle=True, random_state=k), None))
        else:
            u = np.unique(groups); perm = dict(zip(u, np.random.default_rng(k).permutation(len(u))))
            out.append((GroupKFold(5), np.array([perm[v] for v in groups])))
    return out
def cvm(model, X, y, groups=None, reps=3):
    s = {k: [] for k in SC}
    for cv, gg in folds(groups, reps):
        res = cross_validate(model, X, y, groups=gg, cv=cv, scoring=SC)
        for k in SC: s[k] += list(res["test_" + k] * (-1 if k != "r2" else 1))
    return {f"{k}_{st}": float(getattr(np, st)(v)) for k, v in s.items() for st in ("mean", "std")}
def save(name, obj):
    if isinstance(obj, pd.DataFrame): obj.to_csv(R / f"{name}.csv", index=False)
    else: json.dump(obj, open(R / f"{name}.json", "w"), indent=1, default=float)
    print("saved", name, flush=True)

# ---------- 1. R2 + MAE + RMSE for all learners (all and non-aqueous)
if "metrics" in PARTS:
    rows = []
    import os
    for subset in os.environ.get("SUBSETS", "all,nonaqueous").split(","):
        r = r_all if subset == "all" else r_all[r_all.is_aqueous != 1]
        X = design(r, S_FEATS + T_FEATS); y = r.log10_cap.values; g = r.ref_id.values
        for name, m in models().items():
            for scheme, gr in (("random", None), ("study-grouped", g)):
                rows.append(dict(subset=subset, model=name, scheme=scheme, n=len(y), studies=len(set(g)), **cvm(m, X, y, gr)))
        Xp = pd.get_dummies(r.ref_id, dtype=float).assign(log10_current=r.log10_current.values)
        rows.append(dict(subset=subset, model="RF: study ID + current only", scheme="random", n=len(y), studies=len(set(g)),
                         **cvm(make_pipeline(RandomForestRegressor(500, min_samples_leaf=2, random_state=42, n_jobs=-1)), Xp, y)))
        for scheme, gr in (("random", None), ("study-grouped", g)):
            rows.append(dict(subset=subset, model="RF: current only", scheme=scheme, n=len(y), studies=len(set(g)), **cvm(models()["RF"], r[["log10_current"]].values, y, gr)))
        # trivial baseline: predict training-fold mean
        from sklearn.dummy import DummyRegressor
        for scheme, gr in (("random", None), ("study-grouped", g)):
            rows.append(dict(subset=subset, model="training mean (no model)", scheme=scheme, n=len(y), studies=len(set(g)), **cvm(DummyRegressor(), X, y, gr)))
        print(subset, "done", flush=True)
    M = pd.DataFrame(rows)
    if (R / "R1_cv_metrics.csv").exists(): M = pd.concat([pd.read_csv(R / "R1_cv_metrics.csv").query("subset not in @M.subset.unique()"), M])
    M["fold_error_rmse"] = 10 ** M.rmse_mean; M["fold_error_mae"] = 10 ** M.mae_mean
    save("R1_cv_metrics", M)

# ---------- 2. hyperparameter sensitivity: library defaults and nested tuning (study-grouped inner and outer)
if "hyper" in PARTS:
    r = r_all; X = design(r, S_FEATS + T_FEATS); y = r.log10_cap.values; g = r.ref_id.values
    rows = []
    for name, m in defaults().items():
        for scheme, gr in (("random", None), ("study-grouped", g)):
            rows.append(dict(setting="library defaults", model=name, scheme=scheme, **cvm(m, X, y, gr)))
    SP = {"RF": (make_pipeline(imp(), RandomForestRegressor(300, random_state=42, n_jobs=-1)),
                 {"randomforestregressor__max_depth": [3, 5, 8, None], "randomforestregressor__min_samples_leaf": [1, 2, 4, 8], "randomforestregressor__max_features": [0.3, 0.5, 0.8, 1.0]}),
          "LGBM": (make_pipeline(imp(), LGBMRegressor(random_state=42, verbose=-1, n_jobs=4, subsample_freq=1)),
                   {"lgbmregressor__n_estimators": [100, 200, 400], "lgbmregressor__num_leaves": [4, 8, 15, 31], "lgbmregressor__learning_rate": [0.02, 0.05, 0.1],
                    "lgbmregressor__min_child_samples": [5, 10, 20], "lgbmregressor__subsample": [0.7, 0.9, 1.0]}),
          "SVR": (make_pipeline(imp(), StandardScaler(), SVR()),
                  {"svr__C": [0.1, 0.3, 1, 3, 10, 30], "svr__gamma": ["scale", 0.003, 0.01, 0.03, 0.1], "svr__epsilon": [0.01, 0.05, 0.1, 0.2]})}
    for name, (pipe, grid) in SP.items():
        for scheme in ("random", "study-grouped"):
            s = {k: [] for k in SC}
            for k, (cv, gg) in enumerate(folds(None if scheme == "random" else g, reps=1)):
                for tr, te in (cv.split(X, y, gg) if gg is not None else cv.split(X, y)):
                    inner = GroupKFold(3) if scheme == "study-grouped" else KFold(3, shuffle=True, random_state=k)
                    rs = RandomizedSearchCV(pipe, grid, n_iter=12, cv=inner, scoring="r2", random_state=k, n_jobs=1)
                    rs.fit(X.iloc[tr], y[tr], **({"groups": g[tr]} if scheme == "study-grouped" else {}))
                    p = rs.predict(X.iloc[te]); e = y[te] - p
                    s["r2"].append(1 - (e ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()); s["mae"].append(np.abs(e).mean()); s["rmse"].append(np.sqrt((e ** 2).mean()))
            rows.append(dict(setting="nested random search (12 candidates, 3-fold inner CV of the same type, 5 outer folds)", model=name, scheme=scheme,
                             **{f"{kk}_{st}": float(getattr(np, st)(v)) for kk, v in s.items() for st in ("mean", "std")}))
            print(name, scheme, rows[-1]["r2_mean"], flush=True)
    save("R2_hyperparameter_sensitivity", pd.DataFrame(rows))

# ---------- 3. missing descriptors: effect on CV and on ICC
if "missing" in PARTS:
    r = r_all; y = r.log10_cap.values; g = r.ref_id.values; rf = models()["RF"]; cb = models()["CatBoost"]
    cov = (r[S_FEATS + T_FEATS].notna().mean() * 100).round(1).to_dict()
    sets = {"main (all descriptors, median imputation + indicators)": (r, S_FEATS + T_FEATS),
            "without sparse descriptors (d, surface area)": (r, [f for f in S_FEATS if f not in ("d_interlayer_nm", "ssa_m2g")] + T_FEATS),
            "test conditions + host/electrolyte only": (r, T_FEATS),
            "records with d reported (complete d)": (r[r.d_interlayer_nm.notna()], S_FEATS + T_FEATS),
            "records with d and cut-offs reported": (r[r.d_interlayer_nm.notna() & r.V_low.notna()], S_FEATS + T_FEATS)}
    rows = []
    for lab, (d, f) in sets.items():
        X = design(d, f); yy = d.log10_cap.values; gg = d.ref_id.values
        for mn, m in (("RF", rf), ("CatBoost", cb)):
            for scheme, gr in (("random", None), ("study-grouped", gg)):
                rows.append(dict(scenario=lab, model=mn, scheme=scheme, n=len(yy), studies=len(set(gg)), **cvm(m, X, yy, gr)))
        dd = d.copy(); fz = smf.mixedlm("log10_cap ~ log10_current", dd, groups=dd.ref_id).fit(reml=True)
        vp = float(fz.cov_re.iloc[0, 0]); ve = float(fz.scale); rows.append(dict(scenario=lab, model="mixed model (current only)", scheme="ICC", n=len(yy), studies=len(set(gg)), r2_mean=vp / (vp + ve)))
        print(lab, flush=True)
    # missingness itself: does reporting of d / SSA relate to capacity within the mixed model?
    d = r.copy(); d["has_d"] = d.d_interlayer_nm.notna().astype(float); d["has_ssa"] = d.ssa_m2g.notna().astype(float); d["has_cut"] = d.V_low.notna().astype(float)
    f = smf.mixedlm("log10_cap ~ log10_current + has_d + has_ssa + has_cut", d, groups=d.ref_id).fit(reml=True)
    miss = {k: dict(coef=float(f.params[k]), se=float(f.bse[k]), p=float(f.pvalues[k])) for k in ("has_d", "has_ssa", "has_cut")}
    save("R3_missing_data", pd.DataFrame(rows)); save("R3_missingness_vs_capacity", {"coverage_rate_records_pct": cov, "mixed_model_reporting_flags": miss})

# ---------- 3b. ICC in subsets with more complete reporting
if "iccsub" in PARTS:
    r = r_all; rows = []
    for lab, d in (("all rate records", r), ("d reported", r[r.d_interlayer_nm.notna()]), ("cut-offs reported", r[r.V_low.notna()]),
                   ("surface area reported", r[r.ssa_m2g.notna()]), ("d and cut-offs reported", r[r.d_interlayer_nm.notna() & r.V_low.notna()])):
        f = smf.mixedlm("log10_cap ~ log10_current", d, groups=d.ref_id).fit(reml=True); vp = float(f.cov_re.iloc[0, 0])
        rows.append(dict(subset=lab, records=len(d), studies=int(d.ref_id.nunique()), ICC=vp / (vp + float(f.scale))))
    save("R3b_icc_subsets", pd.DataFrame(rows))

# ---------- 4. comparability of test conditions within pairs (modified vs control) and electrolyte swaps
if "pairs" in PARTS:
    r = r_all; KEY = ["ref_id", "current_mAg", "electrolyte_formula", "temperature_C"]
    EXTRA = ["loading_mgcm2", "V_low", "V_high", "active_wt_pct", "anode", "cycle_no"]
    P = pd.read_csv(OUT / "B2_pairs.csv")
    c = r[r.is_control == "Y"][KEY + ["capacity_mAhg"] + EXTRA].drop_duplicates(KEY)
    m = r[r.is_control != "Y"][KEY + ["sample_id", "capacity_mAhg"] + EXTRA]
    Q = m.merge(c, on=KEY, suffixes=("", "_c")); assert len(Q) == len(P), (len(Q), len(P))
    Q = Q.reset_index(drop=True)  # same construction and row order as scripts/12_paired_effects.py
    assert np.allclose(Q.capacity_mAhg_c.values, P.capacity_mAhg_c.values) and (Q.sample_id.values == P.sample_id.values).all()
    Q["lnRR"] = P.lnRR.values; Q["strategy"] = P.strategy.values
    out = {"n_pairs": len(Q), "temperature": "identical by construction (pairing key)", "electrolyte": "identical by construction", "current": "identical by construction"}
    def cmp(a, b, tol):
        both = Q[a].notna() & Q[b].notna(); same = both & (np.abs(Q[a].astype(float) - Q[b].astype(float)) <= tol)
        return int(both.sum()), int(same.sum()), int((Q[a].isna() & Q[b].isna()).sum()), int((Q[a].isna() ^ Q[b].isna()).sum())
    for lab, a, tol in (("mass loading", "loading_mgcm2", 0.05), ("lower cut-off", "V_low", 0.011), ("upper cut-off", "V_high", 0.011), ("active fraction", "active_wt_pct", 0.5)):
        both, same, neither, one = cmp(a, a + "_c", tol); out[lab] = dict(both_reported=both, identical=same, neither_reported=neither, one_reported=one)
    sa = (Q.anode.astype(str) == Q.anode_c.astype(str)); out["counter electrode"] = dict(identical=int(sa.sum()), differ=int((~sa).sum()))
    diff = np.zeros(len(Q), bool)
    for a, tol in (("loading_mgcm2", 0.05), ("V_low", 0.011), ("V_high", 0.011), ("active_wt_pct", 0.5)):
        both = Q[a].notna() & Q[a + "_c"].notna(); diff |= (both & (np.abs(Q[a] - Q[a + "_c"]) > tol)).values
    diff |= (~sa).values
    out["pairs_with_documented_difference"] = int(diff.sum()); out["studies_with_documented_difference"] = int(Q[diff].ref_id.nunique())
    S = Q[~diff]; mm, lo, hi, k = cluster_boot_mean(S.lnRR, S.ref_id)
    pp = S.groupby("ref_id")[["lnRR"]].mean().join(np.log(S.groupby("ref_id").capacity_mAhg_c.mean()).rename("lc"))
    out["excluding_documented_differences"] = dict(pairs=len(S), studies=k, ratio=float(np.exp(mm)), lo=float(np.exp(lo)), hi=float(np.exp(hi)),
                                                   ctrl_rho=float(spearmanr(pp.lc, pp.lnRR).statistic))
    S2 = S.copy(); S2["ln_ctrl"] = np.log(S2.capacity_mAhg_c); S2["log10_I"] = np.log10(S2.current_mAg)
    f = smf.mixedlm("lnRR ~ ln_ctrl + log10_I", S2, groups=S2.ref_id).fit(reml=True); out["excluding_documented_differences"]["ctrl_coef"] = [float(f.params["ln_ctrl"]), float(f.pvalues["ln_ctrl"])]
    full_both = Q[Q.loading_mgcm2.notna() & Q.loading_mgcm2_c.notna() & Q.V_low.notna() & Q.V_low_c.notna()]
    out["pairs_with_loading_and_cutoffs_reported_for_both"] = dict(pairs=len(full_both), studies=int(full_both.ref_id.nunique()))
    Q.to_csv(R / "R4_pairs_with_conditions.csv", index=False)
    # electrolyte swaps: same sample; cut-off windows
    E = pd.read_csv(OUT / "B4_electrolyte_swaps.csv")
    ke = ["ref_id", "sample_id", "current_mAg"]
    w = r[ke + ["electrolyte_formula", "V_low", "V_high", "loading_mgcm2", "anode"]].drop_duplicates(ke + ["electrolyte_formula"])
    E2 = E.merge(w.rename(columns={"electrolyte_formula": "el_num"}), on=ke + ["el_num"]).merge(w.rename(columns={"electrolyte_formula": "el_den"}), on=ke + ["el_den"], suffixes=("", "_d"))
    sw = {}
    for a in ("V_low", "V_high", "loading_mgcm2"):
        both = E2[a].notna() & E2[a + "_d"].notna(); sw[a] = dict(both_reported=int(both.sum()), identical=int((both & (np.abs(E2[a] - E2[a + "_d"]) < 0.011)).sum()))
    sw["counter electrode identical"] = int((E2.anode.astype(str) == E2.anode_d.astype(str)).sum()); sw["n"] = len(E2)
    out["electrolyte_swaps"] = sw
    save("R4_pair_conditions", out)

# ---------- 5. uncertainty of the strategy ranking
if "strategy" in PARTS:
    P = pd.read_csv(OUT / "B2_pairs.csv"); keep = P.groupby("strategy").ref_id.nunique(); keep = keep[keep >= 3].index; Q = P[P.strategy.isin(keep)]
    # study-level means per strategy
    SM = Q.groupby(["strategy", "ref_id"]).lnRR.mean().reset_index()
    rng = np.random.default_rng(7); B = 4000; strat = sorted(keep); boot = np.zeros((B, len(strat)))
    for b in range(B):
        for j, s in enumerate(strat):
            v = SM[SM.strategy == s].lnRR.values; boot[b, j] = rng.choice(v, len(v)).mean()
    rank1 = pd.Series((boot.argmax(1)[:, None] == np.arange(len(strat))).mean(0), index=strat)
    ranks = pd.DataFrame((-boot).argsort(1).argsort(1) + 1, columns=strat)
    pol = strat.index("organic/polymer pillaring")
    diffs = {s: [float(np.exp(np.percentile(boot[:, pol] - boot[:, j], q))) for q in (50, 2.5, 97.5)] for j, s in enumerate(strat) if j != pol}
    # leave-one-study-out within polymer pillaring
    v = SM[SM.strategy == "organic/polymer pillaring"].set_index("ref_id").lnRR
    loso = {rid: float(np.exp(v.drop(rid).mean())) for rid in v.index}
    others_max = max(float(np.exp(SM[SM.strategy == s].lnRR.mean())) for s in strat if s != "organic/polymer pillaring")
    # pairs where more than one rule would apply (combined modifications)
    METAL = {"Li+", "Na+", "K+", "NH4+", "Mg2+", "Ca2+", "Mn2+", "Zn2+", "Al3+", "Cu2+", "Fe3+", "H+", "multiple"}
    def rules(x):
        g, gc = str(x.guest_species), str(x.guest_species_c); h = []
        if g != gc and g in METAL: h.append("metal")
        if g != gc and g in ("organic_small", "polymer"): h.append("organic")
        if (g != gc and g == "H2O_only") or (pd.notna(x.d_water) and abs(x.d_water) > 0.05): h.append("hydration")
        if str(x.carbon_composite) != str(x.carbon_composite_c) and str(x.carbon_composite) not in ("none", "nan"): h.append("composite")
        if str(x.oxygen_vacancy) == "Y" and str(x.oxygen_vacancy_c) != "Y": h.append("defect")
        if str(x.host_family) != str(x.host_family_c): h.append("phase")
        return h
    P["rules"] = P.apply(rules, axis=1); P["n_rules"] = P.rules.str.len()
    multi = P[P.n_rules > 1]
    # alternative: drop multi-rule pairs
    Q2 = P[(P.n_rules <= 1) & P.strategy.isin(keep)]
    alt = []
    for s, d in Q2.groupby("strategy"):
        mm, lo, hi, k = cluster_boot_mean(d.lnRR, d.ref_id); alt.append(dict(strategy=s, studies=k, pairs=len(d), ratio=np.exp(mm), lo=np.exp(lo), hi=np.exp(hi)))
    out = dict(strategies=strat, n_studies={s: int((SM.strategy == s).sum()) for s in strat}, prob_rank1=rank1.round(3).to_dict(),
               median_rank={s: float(ranks[s].median()) for s in strat}, rank_95={s: [float(ranks[s].quantile(.025)), float(ranks[s].quantile(.975))] for s in strat},
               polymer_vs_other_ratio_median_95CI=diffs, polymer_leave_one_study_out=dict(min=min(loso.values()), max=max(loso.values()), next_best_raw=others_max),
               multi_rule_pairs=dict(pairs=len(multi), studies=int(multi.ref_id.nunique()), by_assigned=multi.strategy.value_counts().to_dict(),
                                     combos=multi.rules.astype(str).value_counts().to_dict()))
    save("R5_strategy_uncertainty", out); save("R5_strategy_single_rule_only", pd.DataFrame(alt))

# ---------- 6. robustness of the electrolyte comparison
if "electrolyte" in PARTS:
    E = pd.read_csv(OUT / "B4_electrolyte_swaps.csv"); P = pd.read_csv(OUT / "B2_pairs.csv")
    E["a"] = E.lnR.abs(); P["a"] = P.lnRR.abs()
    def study_median(d, col):  # median over studies of the study-mean |ln ratio|
        return float(np.exp(d.groupby("ref_id")[col].mean().median()))
    rng = np.random.default_rng(11); B = 4000
    se = E.groupby("ref_id").a.mean().values; sp = P.groupby("ref_id").a.mean().values
    be = np.array([np.median(rng.choice(se, len(se))) for _ in range(B)]); bp = np.array([np.median(rng.choice(sp, len(sp))) for _ in range(B)])
    # record-level median (as in paper) with study bootstrap
    ge = {k: d.a.values for k, d in E.groupby("ref_id")}; gp = {k: d.a.values for k, d in P.groupby("ref_id")}
    def boot_rec(gr):
        keys = list(gr); out = []
        for _ in range(B):
            s = rng.choice(keys, len(keys)); out.append(np.median(np.concatenate([gr[k] for k in s])))
        return np.array(out)
    bre, brp = boot_rec(ge), boot_rec(gp)
    loso = [float(np.exp(E[E.ref_id != k].a.median())) for k in E.ref_id.unique()]
    out = dict(swaps=len(E), swap_studies=int(E.ref_id.nunique()), pairs=len(P), pair_studies=int(P.ref_id.nunique()),
               record_median_fold=dict(electrolyte=float(np.exp(E.a.median())), electrolyte_CI=[float(np.exp(np.percentile(bre, q))) for q in (2.5, 97.5)],
                                       modification=float(np.exp(P.a.median())), modification_CI=[float(np.exp(np.percentile(brp, q))) for q in (2.5, 97.5)],
                                       ratio_CI=[float(np.exp(np.percentile(bre - brp, q))) for q in (50, 2.5, 97.5)]),
               study_median_fold=dict(electrolyte=study_median(E, "a"), electrolyte_CI=[float(np.exp(np.percentile(be, q))) for q in (2.5, 97.5)],
                                      modification=study_median(P, "a"), modification_CI=[float(np.exp(np.percentile(bp, q))) for q in (2.5, 97.5)]),
               leave_one_study_out_median_fold=[min(loso), max(loso)],
               largest_study_share=float(E.ref_id.value_counts().iloc[0] / len(E)), pairs_per_study=E.ref_id.value_counts().to_dict())
    save("R6_electrolyte_robustness", out)

# ---------- 7. is the control-capacity effect explained by test conditions or cell format?
if "control" in PARTS:
    Q = pd.read_csv(R / "R4_pairs_with_conditions.csv") if (R / "R4_pairs_with_conditions.csv").exists() else None
    P = pd.read_csv(OUT / "B2_pairs.csv"); P["ln_ctrl"] = np.log(P.capacity_mAhg_c); P["log10_I"] = np.log10(P.current_mAg)
    P["aq"] = P.is_aqueous.fillna(0); P["ce"] = P.anode.fillna("not stated").astype(str); P["el"] = P.electrolyte_class.fillna("unk").astype(str); P["hf"] = P.host_family_c.astype(str)
    res = {}
    for lab, form in [("base", "lnRR ~ ln_ctrl + log10_I"), ("+ aqueous + counter electrode", "lnRR ~ ln_ctrl + log10_I + aq + C(ce)"),
                      ("+ electrolyte class", "lnRR ~ ln_ctrl + log10_I + C(el)"), ("+ host family of control", "lnRR ~ ln_ctrl + log10_I + C(hf)"),
                      ("+ strategy", "lnRR ~ ln_ctrl + log10_I + C(strategy)")]:
        f = smf.mixedlm(form, P, groups=P.ref_id).fit(reml=True); res[lab] = dict(coef=float(f.params["ln_ctrl"]), se=float(f.bse["ln_ctrl"]), p=float(f.pvalues["ln_ctrl"]))
    if Q is not None:
        q = Q.dropna(subset=["loading_mgcm2_c"]).copy(); q["ln_ctrl"] = np.log(q.capacity_mAhg_c); q["log10_I"] = np.log10(q.current_mAg); q["ll"] = np.log(q.loading_mgcm2_c)
        if q.ref_id.nunique() >= 5:
            f = smf.mixedlm("lnRR ~ ln_ctrl + log10_I + ll", q, groups=q.ref_id).fit(reml=True)
            res["+ control mass loading (subset)"] = dict(coef=float(f.params["ln_ctrl"]), p=float(f.pvalues["ln_ctrl"]), loading_coef=float(f.params["ll"]), loading_p=float(f.pvalues["ll"]), n=len(q), studies=int(q.ref_id.nunique()))
    # regression-to-the-mean expectation: simulate independent noise with the observed within-study SD
    save("R7_control_capacity_adjusted", res)

# ---------- 8. power of the rate-exponent correlations
if "power" in PARTS:
    S3 = json.load(open(OUT / "B3_summary.json"))
    za, zb = norm.ppf(0.975), norm.ppf(0.8)
    mdr = lambda n: float(np.tanh((za + zb) / np.sqrt(n - 3)))
    out = {k: dict(n=v["n"], rho=v["spearman"], minimal_detectable_rho_80pct=mdr(v["n"])) for k, v in S3["associations"].items() if isinstance(v, dict) and "n" in v and "spearman" in v}
    save("R8_rate_exponent_power", out)

# ---------- 9. confidence intervals for the ICC (study bootstrap)
if "icc" in PARTS:
    out = {}
    for subset in ("all", "nonaqueous"):
        r = r_all if subset == "all" else r_all[r_all.is_aqueous != 1]
        d0 = r.copy(); d0["el"] = d0.electrolyte_class.fillna("unk"); d0["hf"] = d0.host_family.fillna("unk"); d0["aq"] = d0.is_aqueous.fillna(0)
        forms = {"null": "log10_cap ~ log10_current", "test+host": "log10_cap ~ log10_current + C(el) + C(hf)" + (" + aq" if d0.aq.nunique() > 1 else "")}
        studies = d0.ref_id.unique(); rng = np.random.default_rng(3)
        for lab, form in forms.items():
            vals = []
            for b in range(200):
                s = rng.choice(studies, len(studies)); parts = []
                for i, k in enumerate(s): t = d0[d0.ref_id == k].copy(); t["ref_id"] = f"{k}_{i}"; parts.append(t)
                bb = pd.concat(parts)
                try:
                    f = smf.mixedlm(form, bb, groups=bb.ref_id).fit(reml=True); vp = float(f.cov_re.iloc[0, 0]); vals.append(vp / (vp + float(f.scale)))
                except Exception: pass
            f = smf.mixedlm(form, d0, groups=d0.ref_id).fit(reml=True); vp = float(f.cov_re.iloc[0, 0]); est = vp / (vp + float(f.scale))
            out[f"{subset}_{lab}"] = dict(ICC=est, CI=[float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], n_boot=len(vals))
            print(subset, lab, out[f"{subset}_{lab}"], flush=True)
    save("R9_icc_ci", out)

# ---------- 10. database checks: duplicates, publishers, confidence, figure-only reporting
if "misc" in PARTS:
    db = pd.read_excel(ROOT / "data/MgV_database.xlsx", sheet_name="samples", skiprows=[1]); db = db[db.ref_id.notna()]
    ps = pd.read_excel(ROOT / "data/MgV_database.xlsx", sheet_name="paper_status"); inc = ps[ps.include == "Y"]
    refs = pd.read_excel(ROOT / "data/MgV_database.xlsx", sheet_name="references"); refs = refs[refs.ref_id.isin(inc.ref_id)]
    k = ["ref_id", "sample_id", "record_type", "current_mAg", "electrolyte_formula", "temperature_C", "cycle_no", "cycles_N"]
    dup = db.duplicated(k, keep=False); exact = db.duplicated(k + ["capacity_mAhg", "retention_pct"], keep=False)
    PFX = {"10.1016": "Elsevier", "10.1021": "American Chemical Society", "10.1002": "Wiley", "10.1039": "Royal Society of Chemistry", "10.1007": "Springer",
           "10.1149": "Electrochemical Society/IOP", "10.3390": "MDPI", "10.1038": "Springer Nature", "10.1088": "IOP", "10.1080": "Taylor & Francis"}
    pub = refs.doi.astype(str).str.extract(r"^(10\.\d+)")[0].map(PFX).fillna("other").value_counts().to_dict()
    fig = inc.figure_only_values.fillna("").astype(str)
    ctrl_fig = fig.str.contains(r"control|pristine|bare|unmodified|commercial|pure|undoped", case=False)
    out = dict(records=len(db), same_key_rows_distinct_values=int(dup.sum()), same_key_groups=int(db[dup].groupby(k, dropna=False).ngroups), exact_duplicate_rows=int(exact.sum()), publishers=pub, confidence=inc.confidence.value_counts().to_dict(),
               studies_with_figure_only_values=int((fig != "").sum()), studies_where_figure_only_mentions_control=int(ctrl_fig.sum()),
               value_origin=db.value_origin.value_counts().to_dict(), years=[int(refs.year.min()), int(refs.year.max())])
    save("R10_database_checks", out)
print("all done")
