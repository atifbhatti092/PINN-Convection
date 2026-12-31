# Food allergy prediction: reanalysis results (Hill et al. CHOP cohort, n = 333,200)

## 1. What the original paper actually measured
Paper-style model (15 features, "ever food allergy" label): AUC 0.72 (HGB) / 0.71 (LR), reproduced.
Among children who had a comorbidity AND food allergy, the comorbidity was recorded **after** food-allergy onset in 61% (rhinitis), 55% (asthma dx), 63% (asthma Rx). So most of that AUC is not prospective prediction.

| Paper-style variant (HGB, 5-fold x2 CV) | AUC [95% CI] |
|---|---|
| A. all 15 features | 0.720 [0.716, 0.723] |
| B. minus follow-up window | 0.718 |
| C. minus NUM_ASTHMARX | 0.711 |
| D. minus birth year | 0.687 |
| E. demographics only | 0.558 |

The ever-comorbidity flags carry almost all the signal (0.558 -> 0.687).

## 2. Time-aware landmark framework (pre-landmark data only, birth year excluded)
HGB, out-of-fold AUC [95% CI], 3-year horizon:

| Landmark | n | Event rate | AUC | PR-AUC |
|---|---|---|---|---|
| 1 y | 96,842 | 7.1% | 0.630 [0.622, 0.637] | 0.133 |
| 2 y | 94,231 | 4.1% | 0.610 [0.601, 0.620] | 0.070 |
| 3 y | 90,884 | 3.3% | 0.611 [0.601, 0.622] | 0.056 |
| 5 y | 87,219 | 2.5% | 0.622 [0.610, 0.634] | 0.047 |

Horizon sensitivity (1 y and 5 y horizons): AUC 0.61-0.65, same picture.
At age 2, adding post-landmark information raises AUC 0.610 -> 0.677 (ever flags) -> 0.680 (asthma Rx total).
HGB vs LR vs ET: differences <= 0.008 AUC and mostly non-significant at age 2 (paired DeLong p = 0.11 and 0.73), so a logistic regression is enough.

## 3. Calibration, clinical utility, subgroups
- Internal calibration is good (slope 0.98-1.04, O/E 1.00 at ages 1-3).
- Decision curve (age 2): net benefit above treat-all and treat-none for thresholds 2%-15%.
- Subgroup AUC (age 2): 0.59-0.63 across sex, race, payer; O/E 0.97-1.11 (Hispanic n small, CI wide).

## 4. Transport validation (age 2, HGB; train on one part, test on an unseen part)
| Scheme | AUC [95% CI] | Observed/expected |
|---|---|---|
| Temporal (born <=2004 -> >=2005) | 0.595 [0.582, 0.608] | 1.32 |
| Closed birth cohort (train on rest) | 0.638 [0.617, 0.658] | 0.37 |
| Non-Medicaid -> Medicaid | 0.613 [0.594, 0.632] | 0.81 |
| Medicaid -> non-Medicaid | 0.570 [0.559, 0.582] | 1.23 |
| White -> Black | 0.610 [0.592, 0.627] | 1.02 |

Discrimination transports; calibration does not (O/E 0.37-1.32), so recalibration is required before any use in a new setting.

## 5. Imbalance handling (age 2)
| Strategy | HGB AUC | Brier | O/E |
|---|---|---|---|
| none | 0.610 | 0.039 | 1.00 |
| class_weight balanced | 0.608 | 0.232 | 0.09 |
| SMOTE (in fold) | 0.559 | 0.196 | 0.10 |

Resampling gives no ranking gain and destroys calibration; with HGB, SMOTE also lowers AUC.

## 6. SHAP
Top drivers at every landmark: number of prior comorbidities, sex, Medicaid, age at registry entry, atopic dermatitis history. Age at registry entry is a registry-process variable, not biology; say so in the paper.

## Caveats you must state
1. Single registry. The temporal / birth-cohort / payer / race analyses are **transport stress tests inside one source**, not true external validation. Do not call them "external validation".
2. Landmark cohorts exclude children censored before landmark + horizon without an event. That selection makes `birth_year` and `AGE_END` leak by construction (AUC up to 0.79 when AGE_END was added in a test run), so both are excluded from clean models. The temporal split at age 5 has an inflated test event rate (7.2% vs 2.1% train) for the same reason.
3. Cross-sectional cohort with left truncation; diagnosis dates are administrative, not clinical onset.
4. Absolute accuracy is modest (AUC about 0.61-0.63). Frame the paper as an audit + methodology + transportability study, not as a clinically ready predictor.
5. Dataset must be cited (Hill et al. 2016, BMC Pediatrics; Zenodo 44529) and the original paper's "paediatric and adult" wording corrected (cohort is children).
