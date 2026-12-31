# Leakage-aware landmark prediction of incident food allergy from EHR data

Code, results and figures for the manuscript *Leakage-Aware Landmark Prediction of Incident Food Allergy from
Electronic Health Records: Discrimination Transports, Calibration Does Not*.

The analysis uses the public pediatric cohort of Hill et al. (n = 333,200; Zenodo record 44529).
It (1) audits how much of a conventional "ever diagnosed" food allergy model comes from information recorded after
onset, (2) builds a landmark framework that predicts food allergy at ages 1, 2, 3 and 5 years from earlier data only,
(3) tests how discrimination and calibration transport across shifts, and (4) tests imbalance corrections.

## Main results

| Setting | AUC (HGB) |
|---|---|
| Conventional model, all 15 inputs (retrospective) | 0.720 |
| Landmark, age 1 y, 3-y horizon | 0.630 |
| Landmark, age 2 y | 0.610 |
| Landmark, age 3 y | 0.611 |
| Landmark, age 5 y | 0.622 |
| Age 2 y, post-landmark information added | 0.680 |

Discrimination in unseen groups (birth period, closed birth cohort, payer, race) stayed at 0.57 to 0.64, but
observed-to-expected event ratios ranged from 0.37 to 1.32. SMOTE and class weights gave no ranking gain and
destroyed calibration. Full tables are in `results/` and `docs/results_summary.md`.

## Repository layout

```
fa_lib.py            cohort construction, features, models, DeLong, calibration, decision curves
scripts/             one script per analysis (see run_all.sh)
results/             result tables (CSV) and figures (results/figs)
notebooks/           Colab-ready notebook running the same analysis
docs/                short results summary and caveats
data/                put the Zenodo CSV here (not committed)
run_all.sh           reproduces everything
```

## Setup and reproduction

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download the CSV, see data/README.md
bash run_all.sh
```

Tested with Python 3.12, scikit-learn 1.9, pandas 2.3, shap 0.54, imbalanced-learn 0.14. Runtime is about 15 minutes
on one CPU core. All random seeds are fixed. To run in Colab, open `notebooks/FoodAllergy_Landmark_Leakage_Audit.ipynb`
and upload the CSV when prompted.

## Design in brief

- **Landmark cohort:** children observed at age L with no food allergy yet. **Outcome:** first onset in (L, L + H].
  Children censored before L + H without an event are excluded.
- **Predictors:** demographics and comorbidity information recorded before L only. Birth year and age at registry
  exit are excluded because selection on follow-up completeness makes them leak by construction.
  `python scripts/exp2_ladder.py 2,3 paper followup` reproduces that diagnostic.
- **Evaluation:** repeated stratified 5-fold CV, DeLong CIs and paired tests, calibration, decision curves,
  subgroup performance, SHAP.

## Limitations

All analyses come from one registry, so the transport tests are internal stress tests and not external validation.
Diagnosis dates are administrative. Absolute accuracy is modest (AUC about 0.61 to 0.63). Do not use these models
clinically. The notebook reproduces the main analyses; the exit-age diagnostic is available through the scripts only.

## Citation and licence

See `CITATION.cff`. Code is released under the MIT licence. The dataset has its own terms on Zenodo.
