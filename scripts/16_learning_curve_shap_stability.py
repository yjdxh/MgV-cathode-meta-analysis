"""B5. (a) learning curve: grouped vs random R2 as the number of training papers grows;
(b) stability of a Sun-style SHAP 'design window' for d: refit on record-bootstrap vs paper-bootstrap resamples.
Resumable: results cached in results/B/cache/B5_*.json. Usage: python scripts/16_learning_curve_shap_stability.py [time_budget_seconds, default unlimited]"""
import sys, json, time, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
import shap
from statsmodels.nonparametric.smoothers_lowess import lowess
from src.planB_common import rate_rows, design, S_FEATS, T_FEATS, OUT
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else float("inf"); T0 = time.time()
r, _ = rate_rows(); X = design(r, S_FEATS + T_FEATS); y = r.log10_cap.values; g = r.ref_id.values; papers = np.unique(g)
mk = lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), RandomForestRegressor(200, min_samples_leaf=2, max_features=0.5, random_state=0, n_jobs=-1))
C = OUT / "cache"; C.mkdir(exist_ok=True)
# (a) learning curve: 14 test papers held out; training papers subsampled
fa = C / "B5_learning.json"; L = json.load(open(fa)) if fa.exists() else []
done = {(x["n_train_papers"], x["rep"]) for x in L}
for rep in range(8):
    rng = np.random.default_rng(100 + rep); perm = rng.permutation(papers); test_p = perm[:14]; pool = perm[14:]
    te = np.isin(g, test_p)
    for n in (10, 20, 30, 40, len(pool)):
        if (n, rep) in done: continue
        if time.time() - T0 > BUDGET: break
        tr = np.isin(g, pool[:n]); m = mk().fit(X[tr], y[tr]); grp = r2_score(y[te], m.predict(X[te]))
        idx = np.where(tr)[0]; rng2 = np.random.default_rng(rep); sh = rng2.permutation(idx); cut = int(.8 * len(sh))
        m2 = mk().fit(X.iloc[sh[:cut]], y[sh[:cut]]); rnd = r2_score(y[sh[cut:]], m2.predict(X.iloc[sh[cut:]]))
        L.append(dict(n_train_papers=n, rep=rep, n_train_records=int(tr.sum()), grouped_R2=grp, random_R2=rnd))
json.dump(L, open(fa, "w"))
# (b) SHAP window for d under two resampling schemes
def window(model, Xs):
    Xt = model[:-1].transform(Xs); sv = shap.TreeExplainer(model[-1]).shap_values(Xt)[:, list(Xs.columns).index("d_interlayer_nm")]
    x = Xs.d_interlayer_nm.values; mm = ~np.isnan(x); fit = lowess(sv[mm], x[mm], frac=0.6, return_sorted=True)
    idx = np.where(fit[:, 1] > 0)[0]
    if len(idx) == 0: return None
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1); best = max(runs, key=lambda q: fit[q[-1], 0] - fit[q[0], 0])
    return [float(fit[best[0], 0]), float(fit[best[-1], 0])], fit[:, 0].tolist(), fit[:, 1].tolist()
fb = C / "B5_windows.json"; W = json.load(open(fb)) if fb.exists() else {"full": None, "record": [], "paper": []}
if W["full"] is None:
    w = window(mk().fit(X, y), X); W["full"] = {"win": w[0], "x": w[1], "s": w[2]}
for b in range(30):
    for scheme in ("record", "paper"):
        if len(W[scheme]) > b: continue
        if time.time() - T0 > BUDGET: break
        rng = np.random.default_rng(1000 + b)
        if scheme == "record": idx = rng.integers(0, len(y), len(y))
        else:
            ps = rng.choice(papers, len(papers), replace=True); idx = np.concatenate([np.where(g == p)[0] for p in ps])
        Xs = X.iloc[idx].reset_index(drop=True); m = mk().fit(Xs, y[idx]); w = window(m, Xs)
        W[scheme].append({"win": w[0] if w else None, "x": w[1][::5] if w else [], "s": w[2][::5] if w else []})
json.dump(W, open(fb, "w"))
print("learning rows", len(L), "| windows record", len(W["record"]), "paper", len(W["paper"]), "| full window", W["full"]["win"], "| t", round(time.time() - T0))
