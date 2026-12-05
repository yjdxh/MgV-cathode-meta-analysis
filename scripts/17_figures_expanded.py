"""Figures for the expanded manuscript -> results/figures (or $FIGOUT) (main Fig1–8, SI FigS1–S4)."""
import sys, json, pathlib, shutil; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import figfix  # noqa
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src.planB_common import rate_rows, OUT
import os
F = pathlib.Path(os.environ.get("FIGOUT", OUT.parent / "figures")); F.mkdir(exist_ok=True, parents=True); DPI = int(os.environ.get("FIGDPI", 300)); CA = OUT / "cache"
plt.rcParams.update({"font.family": [os.environ.get("FIGFONT", "DejaVu Sans"), "DejaVu Sans"], "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5})
lab = lambda ax, s: ax.text(-0.16, 1.05, s, transform=ax.transAxes, fontsize=12, fontweight="bold")
r, full = rate_rows(); S4 = json.load(open(OUT / "B4_summary.json")); S2 = json.load(open(OUT / "B2_summary.json")); S3 = json.load(open(OUT / "B3_summary.json"))

HOST = {"V2O5_bilayer_xerogel": "bilayer V₂O₅·nH₂O", "metal_vanadate": "metal vanadates", "other_V": "other V compounds", "V2O5_ortho": "orthorhombic V₂O₅",
        "V_sulfide": "V sulfides/selenides", "VOPO4": "VOPO₄", "VO2_B": "VO₂(B)", "NH4_vanadate": "NH₄ vanadates", "V3O7_H2V3O8": "V₃O₇/H₂V₃O₈", "V6O13": "V₆O₁₃"}

# ---------- Fig 2 landscape
fig = plt.figure(figsize=(12, 6.4)); gs = fig.add_gridspec(2, 3)
a = fig.add_subplot(gs[0, 0]); py = pd.Series(S4["papers_per_year"]); a.bar(py.index.astype(int), py.values, color="#4a78b5"); a.set_xticks(range(2015, 2027, 2)); a.set_xlabel("Publication year"); a.set_ylabel("Included studies"); lab(a, "a")
b = fig.add_subplot(gs[0, 1]); hf = r.host_family.value_counts()[::-1]; b.barh([HOST.get(h, h) for h in hf.index], hf.values, color="#7fa7d6")
b.set_xlabel("Rate records"); lab(b, "b")
c = fig.add_subplot(gs[0, 2]); el = r.electrolyte_class.fillna("not stated").value_counts()[::-1]
ELN = {"Mg(ClO4)2_or_Mg(TFSI)2_AN_PC": "Mg(ClO₄)₂/Mg(TFSI)₂ in AN/PC", "aqueous": "aqueous", "other": "other", "APC_PhMgCl_AlCl3": "APC", "Mg(TFSI)2_glyme": "Mg(TFSI)₂/glyme",
       "Mg(TFSI)2_MgCl2_glyme": "Mg(TFSI)₂–MgCl₂/glyme", "MACC_MgCl2_AlCl3": "MACC", "Mg_borate_B(hfip)4": "Mg[B(hfip)₄]₂", "not stated": "not stated"}
c.barh([ELN.get(e, e) for e in el.index], el.values, color="#e3a04f"); c.set_xlabel("Rate records"); lab(c, "c")
dax = fig.add_subplot(gs[1, 0]); cv = pd.Series(S4["coverage_papers_pct"]).drop(["anneal_T_C"]).sort_values()
NM = {"d_interlayer_nm": "interlayer spacing d", "water_n_per_V": "water content", "guest_x_per_V": "guest content", "ssa_m2g": "BET surface area", "v4_fraction": "V⁴⁺ fraction",
      "loading_mgcm2": "mass loading", "active_wt_pct": "active fraction", "V_low": "cut-offs vs Mg/Mg²⁺", "V_high": "_", "contains_Cl": "chloride status", "electrolyte_class": "electrolyte"}
cv = cv.drop("V_high"); dax.barh([NM[k] for k in cv.index], cv.values, color=["#de2d26" if v < 60 else "#9ecae1" for v in cv.values])
dax.axvline(60, ls=":", c="k", lw=.8); dax.set_xlabel("Studies reporting the item in text/tables (%)"); dax.set_xlim(0, 100); lab(dax, "d")
e = fig.add_subplot(gs[1, 1:]); 
kind = np.where(r.is_aqueous == 1, "aqueous", np.where(r.contains_Cl == 1, "non-aqueous, Cl⁻", "non-aqueous, Cl⁻-free"))
for k, col in [("non-aqueous, Cl⁻-free", "#3182bd"), ("non-aqueous, Cl⁻", "#31a354"), ("aqueous", "#e6550d")]:
    m = kind == k; e.scatter(r.current_mAg[m], r.capacity_mAhg[m], s=9, alpha=.6, c=col, label=f"{k} (n={m.sum()})")
e.set_xscale("log"); e.set_yscale("log"); e.set_xlabel("Current density (mA g⁻¹)"); e.set_ylabel("Discharge capacity (mAh g⁻¹)"); e.legend(frameon=False, fontsize=7.5); lab(e, "e")
fig.tight_layout(); fig.savefig(F / "Fig2_landscape.png", dpi=DPI); plt.close(fig)

# ---------- Fig 3 heterogeneity + learning curve
C = pd.read_csv(OUT / "B1_cv_comparison_all.csv"); icc = json.load(open(OUT / "B1_icc_all.json"))
L = pd.DataFrame(json.load(open(CA / "B5_learning.json")))
fig, ax = plt.subplots(2, 2, figsize=(10, 7.2)); ax = ax.ravel()
m = C[~C.model.str.startswith("RF:")]; x = np.arange(len(m))
ax[0].bar(x - .2, m.random_R2, .4, yerr=m.random_sd, label="random 5-fold", color="#9ecae1", capsize=2)
ax[0].bar(x + .2, m.group_R2, .4, yerr=m.group_sd, label="study-grouped 5-fold", color="#de2d26", capsize=2)
pid = C[C.model.str.contains("paper-ID")].random_R2.iloc[0]; ax[0].axhline(pid, ls="--", c="k", lw=1, label="study ID + current only (random CV)"); ax[0].axhline(0, c="gray", lw=.8)
ax[0].set_xticks(x); ax[0].set_xticklabels(m.model, rotation=30); ax[0].set_ylabel("R² (log₁₀ capacity)"); ax[0].legend(frameon=False, fontsize=7, loc="lower left"); lab(ax[0], "a")
# legend shows the reference numbers of the main text (Batteries version)
REFNUM = {"R038": 33, "R052": 9, "R070": 10, "R085": 31, "R091": 30, "R092": 11, "R111": 32}
v = r[(r.is_control == "Y") & (r.host_family == "V2O5_ortho")]
for k, d in sorted(v.groupby("ref_id"), key=lambda t: REFNUM.get(t[0], 999)):
    d = d.groupby("current_mAg").capacity_mAhg.mean(); ax[1].plot(d.index, d.values, "o-", ms=4, label=f"ref. [{REFNUM[k]}]" if k in REFNUM else k)
ax[1].set_xscale("log"); ax[1].set_xlabel("Current density (mA g⁻¹)"); ax[1].set_ylabel("Reported capacity (mAh g⁻¹)"); ax[1].set_title("Pristine orthorhombic V₂O₅ controls"); ax[1].legend(frameon=False, fontsize=7, ncol=2); lab(ax[1], "b")
ks = ["null", "test+host"]; vp = [icc[k]["var_paper"] for k in ks]; ve = [icc[k]["var_resid"] for k in ks]
nm = ["current only", "+ electrolyte\n+ host family"]
ax[2].bar(nm, vp, color="#de2d26", label="between-study"); ax[2].bar(nm, ve, bottom=vp, color="#bdbdbd", label="within-study")
for i, k in enumerate(ks): ax[2].text(i, vp[i] / 2, f"ICC = {icc[k]['ICC']:.2f}", ha="center", color="w")
ax[2].set_ylabel("Residual variance of log₁₀ capacity"); ax[2].legend(frameon=False, fontsize=7); lab(ax[2], "c")
lg = L.groupby("n_train_papers")[["grouped_R2", "random_R2"]].agg(["mean", "std"])
ax[3].errorbar(lg.index, lg[("random_R2", "mean")], lg[("random_R2", "std")], fmt="o-", c="#6baed6", capsize=3, label="random split within training studies")
ax[3].errorbar(lg.index, lg[("grouped_R2", "mean")], lg[("grouped_R2", "std")], fmt="s-", c="#de2d26", capsize=3, label="14 unseen studies")
ax[3].axhline(0, c="gray", lw=.8); ax[3].set_xlabel("Number of training studies"); ax[3].set_ylabel("R² (log₁₀ capacity)"); ax[3].legend(frameon=False, fontsize=7); lab(ax[3], "d")
fig.tight_layout(); fig.savefig(F / "Fig3_heterogeneity.png", dpi=DPI); plt.close(fig)

# ---------- Fig 4 SHAP window stability
W = json.load(open(CA / "B5_windows.json"))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].plot(W["full"]["x"], W["full"]["s"], "k", lw=2); ax[0].axvspan(*W["full"]["win"], color="g", alpha=.12); ax[0].axhline(0, c="gray", lw=.8)
ax[0].set_xlabel(r"interlayer spacing $d$ (nm)"); ax[0].set_ylabel("LOWESS of SHAP value"); ax[0].set_title(f"all data: SHAP > 0 for {W['full']['win'][0]:.2f}–{W['full']['win'][1]:.2f} nm"); lab(ax[0], "a")
for s, col, a_ in [("record", "#6baed6", 1), ("paper", "#de2d26", 2)]:
    for w in W[s]:
        if w["x"]: ax[a_].plot(w["x"], w["s"], c=col, alpha=.35, lw=.8)
    ax[a_].axhline(0, c="gray", lw=.8); ax[a_].set_xlabel(r"interlayer spacing $d$ (nm)"); ax[a_].set_ylabel("LOWESS of SHAP value")
    ws = np.array([w["win"] for w in W[s] if w["win"]])
    ax[a_].set_title(("record" if s == "record" else "study") + f" bootstrap (n=30): upper edge {np.percentile(ws[:,1],5):.2f}–{np.percentile(ws[:,1],95):.2f} nm"); lab(ax[a_], "bc"[a_ - 1])
ax[2].sharey(ax[1])
fig.tight_layout(); fig.savefig(F / "Fig4_shap_window_stability.png", dpi=DPI); plt.close(fig)

# ---------- Fig 5 electrolyte swaps vs modification gains
E = pd.read_csv(OUT / "B4_electrolyte_swaps.csv"); P = pd.read_csv(OUT / "B2_pairs.csv")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
kinds = ["water (wet/aqueous vs dry)", "chloride (Cl vs Cl-free)", "solvent/salt"]
for i, k in enumerate(kinds):
    d = E[E.kind == k]; jit = np.random.default_rng(i).uniform(-.18, .18, len(d))
    ax[0].scatter(np.exp(d.lnR), i + jit, s=18, alpha=.7)
ax[0].set_yticks(range(3)); ax[0].set_yticklabels([f"{k}\n({(E.kind==k).sum()} pairs, {E[E.kind==k].ref_id.nunique()} stud{'y' if E[E.kind==k].ref_id.nunique() == 1 else 'ies'})" for k in kinds])
ax[0].set_xscale("log"); ax[0].axvline(1, ls=":", c="k"); ax[0].set_xlabel("Capacity ratio, same material & current"); ax[0].set_title("Changing only the electrolyte"); lab(ax[0], "a")
data = [np.exp(np.abs(E.lnR)), np.exp(np.abs(P.lnRR))]
bp = ax[1].boxplot(data, tick_labels=["electrolyte swap\n(same material)", "material modification\n(same electrolyte)"], widths=.5, showfliers=False)
for i, d in enumerate(data): ax[1].scatter(np.full(len(d), i + 1) + np.random.default_rng(9).uniform(-.12, .12, len(d)), d, s=8, alpha=.5)
ax[1].set_yscale("log"); ax[1].set_ylabel("Fold change in capacity (|ratio|)")
ax[1].set_title(f"median fold change: {np.median(data[0]):.2f} vs {np.median(data[1]):.2f}"); lab(ax[1], "b")
fig.tight_layout(); fig.savefig(F / "Fig5_electrolyte_swaps.png", dpi=DPI); plt.close(fig)

# ---------- Fig 6 forest (reuse)


# ---------- Fig 7 gain drivers + bias
P["ln_ctrl"] = np.log(P.capacity_mAhg_c); cs = S2["meta_regression"]["control_strength"]; md = S2["meta_regression"]["delta_d+control"]
fig, ax = plt.subplots(2, 2, figsize=(10, 7.2)); ax = ax.ravel()
ax[0].hist(P.lnRR, bins=22, color="#9ecae1", edgecolor="w"); ax[0].axvline(0, c="k", ls=":")
ax[0].set_xlabel("ln capacity ratio (modified / control)"); ax[0].set_ylabel("Pairs"); ax[0].set_title(f"{(P.lnRR>0).mean()*100:.0f}% of pairs and 31/32 studies report a gain"); lab(ax[0], "a")
pp = P.groupby("ref_id")[["ln_ctrl", "lnRR"]].mean()
ax[1].scatter(np.exp(P.ln_ctrl), np.exp(P.lnRR), s=10, c="#9ecae1", label="pair"); ax[1].scatter(np.exp(pp.ln_ctrl), np.exp(pp.lnRR), s=25, c="#08519c", label="study mean")
xs = np.linspace(P.ln_ctrl.min(), P.ln_ctrl.max(), 20); b0 = np.mean(P.lnRR - cs["ln_ctrl"]["coef"] * P.ln_ctrl); ax[1].plot(np.exp(xs), np.exp(b0 + cs["ln_ctrl"]["coef"] * xs), "r-")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].axhline(1, c="k", ls=":"); ax[1].set_xlabel("Control capacity (mAh g⁻¹)"); ax[1].set_ylabel("Capacity ratio")
ax[1].set_title(f"study-level ρ = {cs['paper_level_spearman'][0]:.2f} (p = {cs['paper_level_spearman'][1]*1e5:.0f} × 10$^{{−5}}$)"); ax[1].legend(frameon=False, fontsize=7); lab(ax[1], "b")
Q = P.dropna(subset=["d_d"]); sc = ax[2].scatter(Q.d_d, Q.lnRR, c=Q.ln_ctrl, cmap="viridis", s=22)
q = Q[Q.ref_id == "R023"]; ax[2].scatter(q.d_d, q.lnRR, s=80, facecolors="none", edgecolors="r"); ax[2].annotate("ref. [34]", (q.d_d.iloc[0], q.lnRR.iloc[0]), xytext=(10, 0), textcoords="offset points", color="r", fontsize=7)
xs = np.linspace(Q.d_d.min(), Q.d_d.max(), 20); b0 = np.mean(Q.lnRR - md["d_d"]["coef"] * Q.d_d); ax[2].plot(xs, b0 + md["d_d"]["coef"] * xs, "r-")
plt.colorbar(sc, ax=ax[2], label=r"ln $C_\mathrm{ctrl}$"); ax[2].set_xlabel(r"$\Delta d$ (nm), modified − control"); ax[2].set_ylabel("ln capacity ratio")
ax[2].set_title(f"{md['d_d']['coef']:.2f} per nm (p = {md['d_d']['p']:.3f}); without ref. [34]: p = {md['LOPO_max_p']:.2f}"); lab(ax[2], "c")
pm = pd.read_csv(OUT / "B4_paper_capacity_by_year.csv"); g2 = P.groupby("ref_id").agg(year=("year", "first"), lnRR=("lnRR", "mean"))
ax[3].scatter(pm.year, pm.cap, s=16, c="#636363", label="median capacity at 50–200 mA g⁻¹ (per study)")
ax3b = ax[3].twinx(); ax3b.scatter(g2.year + .15, np.exp(g2.lnRR), s=16, c="#de2d26", marker="^", label="reported gain (per study)"); ax3b.set_ylabel("Capacity ratio", color="#de2d26")
ax[3].set_xlabel("Publication year"); ax[3].set_ylabel("Capacity (mAh g⁻¹)"); tr = S4["trend"]
ax[3].set_title(f"no trend: capacity ρ = {tr['cap_50_200_vs_year_paper'][0]:.2f}, gain ρ = {tr['gain_vs_year_paper'][0]:.2f}")
h1, l1 = ax[3].get_legend_handles_labels(); h2, l2 = ax3b.get_legend_handles_labels(); ax[3].set_ylim(0, 1.32 * pm.cap.max()); ax3b.set_ylim(0, 1.32 * np.exp(g2.lnRR).max())
ax[3].legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, loc="upper left"); lab(ax[3], "d")
fig.tight_layout(); fig.savefig(F / "Fig7_gain_drivers.png", dpi=DPI); plt.close(fig)

# ---------- Fig 8 rate exponent
B = pd.read_csv(OUT / "B3_rate_exponents.csv"); ic = S4["icc_normalised"]
fig, ax = plt.subplots(2, 2, figsize=(10, 7.2)); ax = ax.ravel()
for k, d in r[r.series.isin(B.series)].groupby("series"):
    d = d.groupby("current_mAg").capacity_mAhg.mean(); ax[0].plot(d.index / d.index.min(), d.values / d.values[0], c="gray", alpha=.35, lw=.8)
xx = np.logspace(0, 3, 20); ax[0].plot(xx, xx ** S3["b_median"], "r-", lw=2, label=f"median $b$ = {S3['b_median']:.2f}")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel(r"$I$ / $I_\mathrm{min}$"); ax[0].set_ylabel(r"$C$ / $C(I_\mathrm{min})$"); ax[0].legend(frameon=False); lab(ax[0], "a")
ax[1].hist(B.b, bins=18, color="#9ecae1", edgecolor="w"); ax[1].axvline(S3["b_median"], c="r"); ax[1].set_xlabel(r"rate exponent $b$"); ax[1].set_ylabel("Rate series")
ax[1].set_title(f"IQR {S3['b_IQR'][0]:.2f} to {S3['b_IQR'][1]:.2f}; median fit R² = {S3['fit_R2_median']:.2f}"); lab(ax[1], "b")
s = B.dropna(subset=["d_interlayer_nm"]); a_ = S3["associations"]["d_interlayer_nm"]
ax[2].scatter(s.d_interlayer_nm, s.b, s=20, c="#08519c"); ax[2].set_xlabel(r"interlayer spacing $d$ (nm)"); ax[2].set_ylabel(r"rate exponent $b$")
ax[2].set_title(f"ρ = {a_['spearman']:.2f} ($p$ = {a_['p']:.2f}); RF grouped-CV R² = {S3['RF_groupCV_R2'][0]:.2f}"); lab(ax[2], "c")
lbl = ["raw records\n(current in model)", "records normalised\nto 100 mA g⁻¹ (b = −0.32)", "C(100) from each\nseries' own fit"]
vals = [0.67, ic["records_universal_b"]["ICC"], ic["series_own_fit"]["ICC"]]
ax[3].bar(lbl, vals, color=["#de2d26", "#fb6a4a", "#fcae91"]); [ax[3].text(i, v + .02, f"{v:.2f}", ha="center") for i, v in enumerate(vals)]
ax[3].set_ylim(0, 1); ax[3].set_ylabel("ICC (between-study share)"); ax[3].set_title("current normalisation does not remove the study offset"); lab(ax[3], "d")
fig.tight_layout(); fig.savefig(F / "Fig8_rate_exponent.png", dpi=DPI); plt.close(fig)

# ---------- SI figures
Cn = pd.read_csv(OUT / "B1_cv_comparison_nonaqueous.csv"); m = Cn[~Cn.model.str.startswith("RF:")]; x = np.arange(len(m))
fig, ax = plt.subplots(figsize=(5.5, 3.4)); ax.bar(x - .2, m.random_R2, .4, yerr=m.random_sd, color="#9ecae1", capsize=2, label="random")
ax.bar(x + .2, m.group_R2, .4, yerr=m.group_sd, color="#de2d26", capsize=2, label="study-grouped"); ax.axhline(0, c="gray", lw=.8)
ax.set_xticks(x); ax.set_xticklabels(m.model, rotation=30); ax.set_ylabel("R²"); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(F / "FigS1_cv_nonaqueous.png", dpi=DPI); plt.close(fig)
LO = pd.read_csv(OUT / "B2_delta_d_leave_one_paper_out.csv").sort_values("coef")
fig, ax = plt.subplots(figsize=(5.5, 3.4)); MSREF = {"R036": 5, "R021": 6, "R024": 7, "R011": 8, "R052": 9, "R070": 10, "R092": 11, "R091": 30, "R085": 31, "R111": 32, "R038": 33, "R023": 34}
ax.bar([f"{x} [{MSREF[x]}]" if x in MSREF else x for x in LO.dropped], LO.coef, color=["#de2d26" if p > .05 else "#4a78b5" for p in LO.p])
ax.axhline(md["d_d"]["coef"], c="k", ls="--", lw=1); ax.set_ylabel("Δd coefficient (ln ratio per nm)"); ax.set_xlabel("study left out"); ax.tick_params(axis="x", rotation=60)
fig.tight_layout(); fig.savefig(F / "FigS2_lopo_delta_d.png", dpi=DPI); plt.close(fig)
SE = pd.read_csv(OUT / "B4_sensitivity_paired.csv")[::-1]
SE["scenario"] = SE.scenario.replace({"main": "main analysis", "one pair per paper (lowest current)": "one pair per study (lowest current)", "excl. low-confidence papers": "excl. low-confidence studies", "excl. R023": "excl. ref. [34]"})
fig, ax = plt.subplots(figsize=(6, 3.4)); y = np.arange(len(SE))
ax.errorbar(SE.ratio, y, xerr=[SE.ratio - SE.lo, SE.hi - SE.ratio], fmt="o", c="k", capsize=3); ax.set_yticks(y); ax.set_yticklabels(SE.scenario)
ax.axvline(1, ls=":", c="k"); ax.set_xlabel("Overall capacity ratio (95% CI)"); fig.tight_layout(); fig.savefig(F / "FigS3_sensitivity.png", dpi=DPI); plt.close(fig)
RP = pd.read_csv(OUT / "B4_retention_pairs_strategy.csv"); RP["strategy"] = RP.strategy.replace({"unmatched": "not assigned"})
fig, ax = plt.subplots(figsize=(6, 3.4)); st = RP.groupby("strategy").d_ret.median().sort_values().index
for i, s_ in enumerate(st): d = RP[RP.strategy == s_]; ax.scatter(d.d_ret, np.full(len(d), i) + np.random.default_rng(i).uniform(-.12, .12, len(d)), s=20)
ax.set_yticks(range(len(st))); ax.set_yticklabels(st); ax.axvline(0, ls=":", c="k"); ax.set_xlabel("Δ retention (percentage points), modified − control")
fig.tight_layout(); fig.savefig(F / "FigS4_retention_pairs.png", dpi=DPI); plt.close(fig)
print("ok", sorted(p.name for p in F.glob("*.png")))
