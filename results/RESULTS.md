# Experiment Results — Scania Component X

Final results of the modelling experiments for the IDA 2024 Industrial Challenge.
Sources: [`notebooks/03_train_lightgbm.ipynb`](../notebooks/03_train_lightgbm.ipynb),
[`scripts/improve_models.py`](../scripts/improve_models.py),
[`notebooks/04_train_mlp.ipynb`](../notebooks/04_train_mlp.ipynb). Raw tables are in `data/processed/` (git-ignored):
`improvement_results.csv`, `improvement_final_vs_current.csv`, `mlp_results.csv`,
`mlp_final_comparison.csv`, `tuning_results.csv`.

## Summary

- **Final model:** LightGBM, 5-class, 625 features (`multi + recent shares`), cost-minimising decision rule.
- **Test cost: 29,671**, which is 47% below "always predict 0" (56,100) and 40% below "always predict 4" (49,671).
- It catches **100 of 142** failing trucks in test, at the price of **1,364 false alarms** among 4,903 healthy trucks.
  Missed failures and false alarms each make up about half of the cost.
- Every later improvement (honest early stopping, calibration, blending, trend features, an MLP) moved
  test cost by less than the noise: the 95% bootstrap interval on test cost is about ±4,500.
- The MLP is clearly worse than LightGBM (test 32,745 vs 27,153 on the same setup).

![Cost breakdown](figures/1_cost_breakdown.png)

Figures are made by [`make_figures.py`](make_figures.py) (`python3 results/make_figures.py`).

## How models are scored

- **Metric:** the challenge's total misclassification cost. A missed failure costs 200–500 and a
  false alarm costs 7–10 (cost matrix in [`src/cost.py`](../src/cost.py)).
- **Decision:** predict the class with the lowest *expected* cost, not the most likely class,
  after shifting probabilities from the training class mix to the validation class mix.
  Because predicting 4 for any failure is cheap (0–9), the models only ever predict 0 or 4.
- **Selection:** by 5-fold out-of-fold (OOF) cost on train, reported per 1,000 trucks. Validation
  is a second check, and **test was scored only once at the end.**

## 1. Feature and model experiments ([`03_train_lightgbm.ipynb`](../notebooks/03_train_lightgbm.ipynb))

Each step was kept only if OOF cost improved.

| Experiment | OOF cost / 1k | Val cost | Kept? |
|---|---:|---:|---|
| Always predict 0 | 23,062 | 57,400 | baseline |
| Always predict 4 | 9,771 | 49,566 | baseline |
| Multiclass (528 features) | 7,718 | 31,145 | yes |
| Binary "fails within 48" | 7,814 | 30,760 | no |
| **+ recent histogram shares (625 features)** | **7,496** | **29,559** | **yes: final** |
| + trend features (786) | 7,703 | 28,817 | no |
| Censored rows weighted ×0.5 | 7,700 | 29,076 | no |
| Censored rows weighted ×0.25 | 7,820 | 31,889 | no |
| Censored rows dropped | 8,169 | 33,021 | no |
| Survival model (4 horizons) | 8,074 | 31,516 | no |
| Blend: multi + survival | 7,806 | 31,186 | no |
| Top 100 / 200 / 300 features | 7,659 / 7,599 / 7,533 | 29,315 / 29,943 / 28,800 | no |
| Tuned LightGBM (7 random trials) | 7,604 best | — | no: defaults won |

![Experiment log](figures/3_experiment_log.png)

**Scale fix:** before validation and test sensors were rescaled to match train, the same model
cost 39,365 on validation and 31,506 on test, and it raised alarms on 76% of healthy trucks.
This was the largest single gain of the project, and OOF cost cannot see it, because OOF uses
train data only.

### Final model on validation and test

| | Validation | Test |
|---|---:|---:|
| Total cost | 29,559 | 29,671 |
| Failures caught (predicted 4) | 98 / 136 | 100 / 142 |
| Failures missed | 38 | 42 |
| False alarms | 1,395 / 4,910 | 1,364 / 4,903 |
| Cost of missed failures | 15,300 | 15,600 |
| Cost of false alarms | 13,950 | 13,640 |

Test confusion matrix (rows are actual classes, columns are predictions):

| actual | pred 0 | pred 4 |
|---|---:|---:|
| 0 | 3,539 | 1,364 |
| 1 | 11 | 15 |
| 2 | 6 | 9 |
| 3 | 9 | 32 |
| 4 | 16 | 44 |

Submission file: `data/processed/IDA_Industrial_challenge_2024_predictions.csv` (5,045 rows).

![Failures caught by class](figures/2_failures_caught_by_class.png)

![Feature importance](figures/5_feature_importance.png)

*The two strongest features are truck age (`cutoff_time`) and the number of readouts. Next come
recent usage rates of sensor groups 158, 459 and 397. Section 2 shows that the model keeps most
of its accuracy without the two age features.*

![Cost trade-off](figures/cost_tradeoff.png)

*Validation cost if the rule is made more or less cautious than the expected-cost decision
(caution factor k, where k = 1 is the rule as is). Cost is lowest at k ≈ 1–1.25, so the
expected-cost rule needs no hand-tuning.*

## 2. Improvements ([`scripts/improve_models.py`](../scripts/improve_models.py))

Each change was kept only if it beat the previous best by more than half a fold standard deviation.

| Model | OOF cost / 1k (± fold std) | Val cost |
|---|---:|---:|
| Final model, re-run | 7,721 ± 186 | 29,311 |
| Honest early stopping (on training vehicles) | 7,704 ± 218 | 29,530 |
| + calibration | 7,827 ± 122 | 29,638 |
| Multi + trends + calibrated | 7,708 ± 202 | 28,732 |
| Binary + calibrated | 7,608 ± 320 | 28,156 |
| Survival + calibrated | 9,095 ± 285 | 35,804 |
| Blend of all four + calibrated | 7,738 ± 200 | 27,358 |
| **Blend: binary + multi + calibrated (lowest OOF)** | **7,547 ± 337** | **28,682** |
| *Robustness: without `cutoff_time` / `n_readouts`* | *7,812 ± 323* | *30,841* |

Lowest-OOF model vs the final model, with paired 95% bootstrap intervals:

| Split | Final model | Blend | Difference (95% CI) | P(blend cheaper) |
|---|---:|---:|---:|---:|
| Validation | 29,311 | 28,682 | −629 (−3,366 to +1,772) | 0.68 |
| Test | 29,078 | 29,294 | +216 (−2,344 to +2,498) | 0.42 |

**Takeaways**

- **Run-to-run noise is about 200 per 1,000 trucks.** Re-running the final model with the same
  settings gave OOF 7,721 instead of 7,496. Most of the differences in section 1 are within this noise.
- **The blend does not reliably beat the final model.** It is slightly cheaper on validation and
  slightly dearer on test, and both intervals include zero. The final model is kept because it is simpler.
- **The model does not rely only on truck age.** Without the top-2 features (`cutoff_time`,
  `n_readouts`), validation cost rises by about 5%, which is modest.

## 3. Neural network ([`04_train_mlp.ipynb`](../notebooks/04_train_mlp.ipynb))

The MLP is trained on the same table, folds, weights and decision rule as LightGBM. Its
preprocessing is a signed log, then standardisation, median imputation with missing-value
indicators, clipping, and one-hot encoding of the truck specifications (1,204 inputs).

| Model | OOF cost / 1k | Test cost (95% CI) | Failures caught | False alarms | P(cheaper than LightGBM) |
|---|---:|---:|---:|---:|---:|
| LightGBM (calibrated) | 7,827 ± 122 | 27,153 (23,114–31,443) | 112 / 142 | 1,588 | — |
| MLP 128, α = 0.001 (calibrated) | 7,949 ± 178 | 32,745 (28,358–37,406) | 110 / 142 | 1,995 | 0.00 |
| Blend: LightGBM + MLP (calibrated) | 7,687 ± 191 | 29,951 (25,437–34,423) | 108 / 142 | 1,688 | 0.00 |

![MLP learning curve](figures/mlp_learning_curve.png)

*The MLP overfits within 1–2 epochs in every fold: hold-out loss is lowest at epoch 1–2 and
then rises. It catches about as many failures as LightGBM but raises about 400 more false
alarms, so it costs more. Blending it in does not help.*

![Test cost with intervals](figures/4_test_cost_intervals.png)

*The LightGBM rows come from two separate runs (the improvement script and the MLP notebook).
Their spread, 27,153 to 29,294, gives a sense of how much test cost varies between runs.*

## Caveats

- **The improvement runs and the MLP runs are quick passes,** with 1 seed per fold and 1 MLP size.
  The full runs (5-seed bagging, larger MLPs) have not been done yet.
- **Test confidence intervals are wide (about ±4,500)** because there are only 142 failing trucks,
  so test differences under about 2,500 should not be read as real.
- **Labels for censored trucks are uncertain.** Unrepaired trucks whose study ends soon after
  the cut-off are labelled 0. Down-weighting them made results worse, so they were kept at full weight.
