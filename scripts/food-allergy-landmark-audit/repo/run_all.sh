#!/usr/bin/env bash
# Reproduces every table and figure in the manuscript. Run from the repository root.
# Needs data/food-allergy-analysis-Zenodo.csv (see data/README.md). About 15 minutes on one CPU core.
set -euo pipefail
mkdir -p results/figs
python scripts/exp1_grid.py 3 1,2,3,5 LR,HGB,ET        # main landmark grid, 3-year horizon (saves out-of-fold predictions)
python scripts/exp1_grid.py 1 1,2,3,5 LR,HGB           # horizon sensitivity
python scripts/exp1_grid.py 5 1,2,3,5 LR,HGB
python scripts/exp2b_ablate.py                         # paper-style (retrospective) model, inputs removed stepwise
python scripts/exp2_ladder.py 2,3 paper followup       # leakage ladder; 'followup' adds the registry-exit-age diagnostic
python scripts/exp2_ladder.py 1,5
python scripts/exp3_validation.py                      # transport stress tests
python scripts/exp4_5.py                               # DeLong, calibration, decision curves, subgroups, imbalance ablation
python scripts/exp6_fig.py                             # SHAP and Figures 1-5
