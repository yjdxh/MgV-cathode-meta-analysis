# Between-study variance in vanadium-based Mg-battery cathodes: data and code

Database and analysis code for the article

> Y. An, J. Yang, J. Ye, J. Wen, J. Wang, W. Zeng, G. Huang, J. Wang. *Most of the variance in reported capacities of vanadium-based magnesium battery cathodes lies between studies: a data-driven meta-analysis of interlayer engineering.* Submitted to *Batteries* (MDPI), 2026.

The repository contains a provenance-tracked database of 679 electrochemical records from 86 studies of vanadium-based positive electrodes for rechargeable magnesium batteries, and the Python scripts that produce every number, table and figure of the article: cross-study prediction (random vs study-grouped cross-validation), variance decomposition with mixed models, within-study paired effects (log response ratios), electrolyte comparisons, rate exponents and the stability of SHAP-derived design windows.

## Repository structure

```
data/MgV_database.xlsx      the database (identical to Dataset S1 of the article)
config/model_config.json    descriptor lists and shared settings
src/                        loading, cleaning and feature construction (preprocess.py, schema.py, planB_common.py)
scripts/                    numbered analysis and figure scripts (see table below)
literature/                 OpenAlex search results (candidates.csv) and title screening (screened.csv)
results/B/                  outputs as reported in the article (tables, JSON summaries, cache)
results/B/revision/         additional analyses added during peer review (Tables S8-S15)
run_all.sh                  runs the complete analysis
```

### The database

`data/MgV_database.xlsx` has five sheets:

| Sheet | Content |
|---|---|
| `samples` | one row per sample tested under one condition (679 rows); row 2 gives units. Every capacity and retention value has its source location (page, table or figure caption) in `source_loc` |
| `field_dictionary` | definition, unit and allowed values of every column |
| `paper_status` | all 113 full texts screened: included or excluded (with reason), confidence rating, and the values that were shown only in figures and therefore not extracted |
| `references` | reference ID (R001...), DOI, year and title of each study |
| `verify_priority` | the 214 records that were checked manually against the source article, with the reason |

Values were taken only from the text and tables of each article; figures were not digitised. The extraction protocol is given in Note S1 of the Supplementary Materials. Hybrid Mg/Li and Mg/Na cells are kept in the database (`system` column) but excluded from all analyses.

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/<user>/MgV-cathode-meta-analysis.git
cd MgV-cathode-meta-analysis
pip install -r requirements.txt
```

## Running the analysis

Everything at once (about 1-2 h on a laptop, most of it in the hyperparameter and missing-data analyses of script 19):

```bash
bash run_all.sh
```

Tables and summaries are written to `results/B/`, figures to `results/figures/` (change with the environment variables `FIGOUT`, `FIGDPI`, `FIGFONT`).

Or step by step, in this order:

```bash
python scripts/11_heterogeneity.py --subset all
python scripts/11_heterogeneity.py --subset nonaqueous
python scripts/12_paired_effects.py
python scripts/13_rate_exponent.py
python scripts/15_extra_analyses.py
python scripts/16_learning_curve_shap_stability.py
python scripts/14_figures_B.py
python scripts/17_figures_expanded.py
python scripts/18_fig1_workflow.py
python scripts/19_revision_analyses.py
```

Scripts 01 and 02 reproduce the literature search and title screening. They need internet access, and because OpenAlex is updated continuously, a new search will not return exactly the 160 records of `literature/candidates.csv` (search of 31 October 2026).

```bash
python scripts/01_search_openalex.py     # -> literature/candidates.csv
python scripts/02_screen_candidates.py   # -> literature/screened.csv
```

## Scripts, outputs and their place in the article

| Script | Main outputs (`results/B/`) | Article |
|---|---|---|
| `01_search_openalex.py` | `literature/candidates.csv` | Section 2.1, Table S1 |
| `02_screen_candidates.py` | `literature/screened.csv` | Section 2.1 |
| `11_heterogeneity.py` | `B1_cv_comparison_*.csv`, `B1_icc_*.json`, `B1_pristine_V2O5_controls.csv` | Sections 3.2-3.3, Figure 3a-c, Figure S1 |
| `12_paired_effects.py` | `B2_pairs.csv`, `B2_forest_*.csv`, `B2_summary.json`, `B2_delta_d_leave_one_paper_out.csv`, `B2_retention_pairs.csv` | Sections 3.6-3.7, Table 2, Figures 6-7, Table S5, Figure S2 |
| `13_rate_exponent.py` | `B3_rate_exponents.csv`, `B3_summary.json`, `B3_shap_*.csv` | Section 3.8, Figure 8a-c |
| `15_extra_analyses.py` | `B4_summary.json`, `B4_electrolyte_swaps.csv`, `B4_sensitivity_paired.csv`, `B4_*.csv` | Section 3.1, Table 1, Table 3, Section 3.5, Figure 5, Figure 8d, Table S6, Figures S3-S4 |
| `16_learning_curve_shap_stability.py` | `cache/B5_learning.json`, `cache/B5_windows.json` | Section 3.4, Figure 3d, Figure 4 |
| `14_figures_B.py` | `Fig6_forest_strategies.png` (other figures it draws are earlier drafts) | Figure 6 |
| `17_figures_expanded.py` | `Fig2`-`Fig5`, `Fig7`, `Fig8`, `FigS1`-`FigS4` | Figures 2-5, 7, 8, S1-S4 |
| `18_fig1_workflow.py` | `Fig1_workflow.png` | Figure 1 |
| `19_revision_analyses.py` | `revision/R1`-`R10` | Tables S9-S15; MAE/RMSE, hyperparameter sensitivity, missing data, test conditions within pairs, ranking uncertainty, confidence intervals of the ICC and of the electrolyte comparison, power of the rate-exponent correlations |
| `figfix.py` | (helper) | typographic fixes for all figures |

Table S8 (search recall check) records a manual OpenAlex title-and-abstract query and is stored in `results/B/revision/R11_*`. Tables S2, S3, S7 and S12 are documented in the database sheets and in the code (`strategy()` in `12_paired_effects.py` implements the rules of Table S12). The model settings of Table S4 are those written in scripts 11, 13 and 16.

## Reproducibility notes

- Main validation: five-fold cross-validation repeated three times, with random folds (`KFold`, seeds 0-2) and with study-grouped folds (`GroupKFold` after a random permutation of study labels, seeds 0-2). Model seed `random_state = 42`. Imputation, missingness indicators and scaling are fitted inside each training fold.
- Bootstrap intervals resample studies (4000 resamples unless stated otherwise).
- Script 11 caches each model's cross-validation result in `results/B/cache/`; `run_all.sh` clears the cache first. Set `TIME_BUDGET` (seconds) to stop early and resume later.
- Small numerical differences can occur with other library versions; the versions used are listed in `requirements.txt`.

## Licence

The code and the database are released under the MIT Licence (see `LICENSE`). The database contains numerical values and bibliographic metadata extracted from the cited articles; please cite those articles and this work when you use it.

## Citation

If you use the data or code, please cite the article above (the full reference will be added on publication).

## Contact

Jingdong Yang (yangjd@cqipc.edu.cn) and Jinxing Wang (wjx@cqu.edu.cn)
