#!/usr/bin/env bash
# Reproduce all analyses and figures of the paper from data/MgV_database.xlsx.
# Usage: bash run_all.sh            (about 1-2 h on a laptop; see README)
set -e
cd "$(dirname "$0")"
export FIGOUT="${FIGOUT:-results/figures}" FIGDPI="${FIGDPI:-600}" FIGFONT="${FIGFONT:-Liberation Sans}"
rm -rf results/B/cache            # cross-validation results are cached per model; start clean
mkdir -p results/B/cache "$FIGOUT"
python scripts/11_heterogeneity.py --subset all          # Fig. 3a-c, Section 3.2-3.3
python scripts/11_heterogeneity.py --subset nonaqueous   # Fig. S1
python scripts/12_paired_effects.py                      # Table 2, Fig. 6-7, Table S5
python scripts/13_rate_exponent.py                       # Fig. 8, Section 3.8
python scripts/15_extra_analyses.py                      # Table 1, Table 3, Fig. 2, 5, Table S6, Fig. S3-S4
python scripts/16_learning_curve_shap_stability.py       # Fig. 3d, Fig. 4
python scripts/14_figures_B.py                           # Fig. 6
python scripts/17_figures_expanded.py                    # Fig. 2-5, 7, 8, S1-S4
python scripts/18_fig1_workflow.py                       # Fig. 1
python scripts/19_revision_analyses.py                   # Tables S9-S15
echo "Done. Tables in results/B, figures in $FIGOUT"
