"""Figures for plan B (results/figures or $FIGOUT). Only Fig6_forest_strategies.png is used in the paper; the other figures are earlier drafts. Run after scripts 11–13."""
import sys, json, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import figfix  # noqa
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src.planB_common import rate_rows, OUT
import os
FIG = pathlib.Path(os.environ.get("FIGOUT", OUT.parent / "figures")); FIG.mkdir(exist_ok=True, parents=True); DPI = int(os.environ.get("FIGDPI", 300))
plt.rcParams.update({"font.family": [os.environ.get("FIGFONT", "DejaVu Sans"), "DejaVu Sans"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
lab = lambda ax, s: ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=12, fontweight="bold")

# ---------- Fig 2: heterogeneity
C = pd.read_csv(OUT / "B1_cv_comparison_all.csv"); icc = json.load(open(OUT / "B1_icc_all.json"))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
m = C[~C.model.str.startswith("RF:")]; x = np.arange(len(m))
ax[0].bar(x - .2, m.random_R2, .4, yerr=m.random_sd, label="random 5-fold", color="#9ecae1", capsize=2)
ax[0].bar(x + .2, m.group_R2, .4, yerr=m.group_sd, label="study-grouped 5-fold", color="#de2d26", capsize=2)
pid = C[C.model.str.contains("paper-ID")].random_R2.iloc[0]
ax[0].axhline(pid, ls="--", c="k", lw=1); ax[0].text(len(m) - .5, pid + .03, "study ID + current only\n(random CV)", ha="right", fontsize=7)
ax[0].axhline(0, c="gray", lw=.8); ax[0].set_xticks(x); ax[0].set_xticklabels(m.model, rotation=30); ax[0].set_ylabel("R² (log10 capacity)"); ax[0].legend(frameon=False, fontsize=7, loc="lower left"); lab(ax[0], "a")
r, _ = rate_rows(); v = r[(r.is_control == "Y") & (r.host_family == "V2O5_ortho")]
for k, d in v.groupby("ref_id"):
    d = d.groupby("current_mAg").capacity_mAhg.mean(); ax[1].plot(d.index, d.values, "o-", ms=4, label=k)
ax[1].set_xscale("log"); ax[1].set_xlabel("Current density (mA g⁻¹)"); ax[1].set_ylabel("Reported capacity (mAh g⁻¹)")
ax[1].set_title("Pristine orthorhombic V₂O₅ controls", fontsize=9); ax[1].legend(frameon=False, fontsize=7, ncol=2); lab(ax[1], "b")
ks = ["null", "test+host"]; vp = [icc[k]["var_paper"] for k in ks]; ve = [icc[k]["var_resid"] for k in ks]
ax[2].bar(["current only", "+ electrolyte\n+ host family"], vp, color="#de2d26", label="between-study")
ax[2].bar(["current only", "+ electrolyte\n+ host family"], ve, bottom=vp, color="#bdbdbd", label="within-study")
for i, k in enumerate(ks): ax[2].text(i, vp[i] / 2, f"ICC = {icc[k]['ICC']:.2f}", ha="center", color="w", fontsize=8)
ax[2].set_ylabel("Residual variance of log10 capacity"); ax[2].legend(frameon=False, fontsize=7); lab(ax[2], "c")
fig.tight_layout(); fig.savefig(FIG / "Fig2_heterogeneity.png", dpi=DPI); plt.close(fig)

# ---------- Fig 3: forest plot
F = pd.read_csv(OUT / "B2_forest_by_strategy.csv"); A = pd.read_csv(OUT / "B2_forest_adjusted_for_control.csv"); S = json.load(open(OUT / "B2_summary.json"))
F = F[F.papers >= 3].sort_values("ratio"); y = np.arange(len(F))
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.errorbar(F.ratio, y + .12, xerr=[F.ratio - F.ratio_lo, F.ratio_hi - F.ratio], fmt="o", c="k", capsize=3, label="raw (study bootstrap 95% CI)")
Aa = A.set_index("strategy").loc[F.strategy]
ax.errorbar(Aa.ratio_adj, y - .12, xerr=[Aa.ratio_adj - Aa.ratio_lo, Aa.ratio_hi - Aa.ratio_adj], fmt="s", c="#de2d26", capsize=3, label="adjusted for control capacity (mixed model)")
o = S["overall_ratio"]; ax.axvspan(o[1], o[2], color="gray", alpha=.15); ax.axvline(o[0], c="gray", lw=1)
ax.axvline(1, c="k", ls=":", lw=1); ax.set_xscale("log")
from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
ax.xaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 4, 5])); ax.xaxis.set_major_formatter(FormatStrFormatter("%g")); ax.xaxis.set_minor_locator(NullLocator())
ax.set_yticks(y); ax.set_yticklabels([f"{s}\n({p} studies, {n} pairs)" for s, p, n in zip(F.strategy, F.papers, F.pairs)], fontsize=8)
ax.set_xlabel("Capacity ratio, modified / own control (same current & electrolyte)"); ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "Fig6_forest_strategies.png", dpi=DPI); plt.close(fig)

# ---------- Fig 4: what drives the reported gain
P = pd.read_csv(OUT / "B2_pairs.csv"); P["ln_ctrl"] = np.log(P.capacity_mAhg_c)
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.4))
pp = P.groupby("ref_id")[["ln_ctrl", "lnRR"]].mean(); cs = S["meta_regression"]["control_strength"]
ax[0].scatter(np.exp(P.ln_ctrl), np.exp(P.lnRR), s=10, c="#9ecae1", label="pair"); ax[0].scatter(np.exp(pp.ln_ctrl), np.exp(pp.lnRR), s=25, c="#08519c", label="study mean")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].axhline(1, c="k", ls=":", lw=1)
ax[0].set_xlabel("Control capacity (mAh g⁻¹)"); ax[0].set_ylabel("Capacity ratio (modified / control)")
ax[0].set_title(f"study-level ρ = {cs['paper_level_spearman'][0]:.2f}, p = {cs['paper_level_spearman'][1]*1e5:.0f} × 10$^{{−5}}$", fontsize=8); ax[0].legend(frameon=False, fontsize=7); lab(ax[0], "a")
Q = P.dropna(subset=["d_d"]); md = S["meta_regression"]["delta_d+control"]
ax[1].scatter(Q.d_d, Q.lnRR, c=Q.ln_ctrl, cmap="viridis", s=22)
xs = np.linspace(Q.d_d.min(), Q.d_d.max(), 20); b0 = np.mean(Q.lnRR - md["d_d"]["coef"] * Q.d_d)
ax[1].plot(xs, b0 + md["d_d"]["coef"] * xs, "r-", lw=1.5)
ax[1].set_xlabel("Δd interlayer (nm), modified − control"); ax[1].set_ylabel("ln capacity ratio")
ax[1].set_title(f"mixed model: {md['d_d']['coef']:.2f} per nm (p = {md['d_d']['p']:.3f}; {md['papers']} studies)\nleave-one-study-out max p = {md['LOPO_max_p']:.2f}", fontsize=8); lab(ax[1], "b")
fig.tight_layout(); fig.savefig(FIG / "Fig4_gain_drivers.png", dpi=DPI); plt.close(fig)

# ---------- Fig 5: rate exponent
B = pd.read_csv(OUT / "B3_rate_exponents.csv"); BS = json.load(open(OUT / "B3_summary.json"))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
for k, d in r[r.series.isin(B.series)].groupby("series"):
    d = d.groupby("current_mAg").capacity_mAhg.mean(); ax[0].plot(d.index / d.index.min(), d.values / d.values[0], c="gray", alpha=.35, lw=.8)
xx = np.logspace(0, 3, 20); ax[0].plot(xx, xx ** BS["b_median"], "r-", lw=2, label=f"median $b$ = {BS['b_median']:.2f}")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel(r"$I$ / $I_\mathrm{min}$"); ax[0].set_ylabel(r"$C$ / $C(I_\mathrm{min})$"); ax[0].legend(frameon=False); lab(ax[0], "a")
hosts = B.groupby("host_family").b.count(); hosts = hosts[hosts >= 3].index
ax[1].boxplot([B[B.host_family == h].b for h in hosts], tick_labels=hosts, vert=True); ax[1].tick_params(axis="x", rotation=35, labelsize=7)
ax[1].set_ylabel(r"rate exponent $b$"); lab(ax[1], "b")
s = B.dropna(subset=["d_interlayer_nm"]); a_ = BS["associations"]["d_interlayer_nm"]
ax[2].scatter(s.d_interlayer_nm, s.b, s=20, c="#08519c"); ax[2].set_xlabel(r"interlayer spacing $d$ (nm)"); ax[2].set_ylabel(r"rate exponent $b$")
ax[2].set_title(f"ρ = {a_['spearman']:.2f} ($p$ = {a_['p']:.2f}); RF grouped-CV R² = {BS['RF_groupCV_R2'][0]:.2f}", fontsize=8); lab(ax[2], "c")
fig.tight_layout(); fig.savefig(FIG / "Fig5_rate_exponent.png", dpi=DPI); plt.close(fig)
print("figures ->", FIG)
