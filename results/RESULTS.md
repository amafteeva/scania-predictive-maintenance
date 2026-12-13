# Experiment Results — Scania Component X

Final results of the modelling experiments for the IDA 2024 Industrial Challenge.
Sources: [`notebooks/03_train_lightgbm.ipynb`](../notebooks/03_train_lightgbm.ipynb),
[`scripts/improve_models.py`](../scripts/improve_models.py),
[`notebooks/04_train_mlp.ipynb`](../notebooks/04_train_mlp.ipynb),
[`scripts/inference.py`](../scripts/inference.py). Raw tables are in `data/processed/` (git-ignored):
`improvement_results.csv`, `improvement_final_vs_current.csv`, `mlp_results.csv`,
`mlp_final_comparison.csv`, `tuning_results.csv`.

## Summary

- **Final model:** LightGBM, 5-class, 625 features (`multi + recent shares`), early stopping on
  held-out training trucks, isotonic calibration of P(failure), cost-minimising decision rule.
  [`scripts/inference.py`](../scripts/inference.py) trains it and predicts for new trucks (section 4).
- **Test cost: 27,153** (95% interval 23,114–31,443), which is 52% below "always predict 0" (56,100)
  and 45% below "always predict 4" (49,671).
- It catches **112 of 142** failing trucks in test, at the price of **1,588 false alarms** among
  4,903 healthy trucks. False alarms make up about 60% of the cost, missed failures 40%.
- The notebook 03 model it replaced cost 29,671 on test. The two differ in early stopping and
  calibration, but the gap is within the noise: test cost moves by about 2,000 between comparable
  runs, and its 95% bootstrap interval is about ±4,000.
- The MLP, even trained directly on the cost function, is more expensive than LightGBM (test 29,735
  vs 27,153), and blending it in does not help (27,530).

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
| **+ recent histogram shares (625 features)** | **7,496** | **29,559** | **yes: final feature set** |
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

### Notebook 03 model on validation and test

This was the final model until section 2 changed its early stopping and added calibration.
The current final model's numbers are in section 4.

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
| **+ calibration (final model, section 4)** | **7,827 ± 122** | **29,638** |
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

- **Run-to-run noise is about 200 per 1,000 trucks.** Re-running the notebook 03 model with the same
  settings gave OOF 7,721 instead of 7,496. Most of the differences in section 1 are within this noise.
- **The blend does not reliably beat the notebook 03 model.** It is slightly cheaper on validation and
  slightly dearer on test, and both intervals include zero.
- **The final model is the calibrated single LightGBM.** Its out-of-fold cost is honest (early
  stopping never sees the scored fold, unlike the re-run's 7,721), its probabilities are calibrated,
  and it is simpler than a blend, which was not reliably better.
- **The model does not rely only on truck age.** Without the top-2 features (`cutoff_time`,
  `n_readouts`), validation cost rises by about 5%, which is modest.

## 3. Neural network ([`04_train_mlp.ipynb`](../notebooks/04_train_mlp.ipynb))

The MLP is trained on the same table, folds, weights and decision rule as LightGBM. Its
preprocessing is a signed log, then standardisation, median imputation with missing-value
indicators, clipping, and one-hot encoding of the truck specifications (1,204 inputs).

Two losses were tried:

- **Cross-entropy**, then the expected-cost decision rule, as for LightGBM.
- **The challenge cost itself** ([`src/mlp.py`](../src/mlp.py), `loss="cost"`): the loss is the
  expected cost under the network's softmax outputs, Σₖ pₖ · COST[actual, k], plus a small
  cross-entropy term (`ce_mix`) for stable training.

All MLPs average 3 seeds per fold.

| MLP | OOF cost / 1k (± fold std) | Val cost |
|---|---:|---:|
| 128, α = 0.001, cross-entropy | 7,725 ± 241 | 31,278 |
| 256-128, α = 0.001, cross-entropy | 7,716 ± 277 | 30,643 |
| 256-128-64, α = 0.01, cross-entropy | 7,759 ± 117 | 30,330 |
| **128, α = 0.001, cost loss (ce_mix 0.1)** | **7,632 ± 361** | 31,378 |
| 128, α = 0.001, pure cost loss (ce_mix 0) | 8,262 ± 192 | 41,496 |
| 256-128, α = 0.001, cost loss (ce_mix 0.1) | 7,731 ± 365 | 32,001 |

The cost-loss MLP has the lowest OOF cost, but by less than its fold spread. Pure cost loss fails
on validation: the outputs become decision scores rather than probabilities, so the shift to the
validation class mix no longer works.

| Model | OOF cost / 1k | Test cost (95% CI) | Failures caught | False alarms | P(cheaper than LightGBM) |
|---|---:|---:|---:|---:|---:|
| LightGBM (calibrated), final model | 7,827 ± 122 | 27,153 (23,114–31,443) | 112 / 142 | 1,588 | — |
| MLP, cost loss (calibrated) | 7,619 ± 328 | 29,735 (26,111–33,802) | 117 / 142 | 2,013 | 0.06 |
| Blend: LightGBM + MLP (calibrated) | 7,548 ± 284 | 27,530 (23,876–31,483) | 117 / 142 | 1,802 | 0.38 |

![MLP learning curve](figures/mlp_learning_curve.png)

*The MLP overfits within a few epochs in every fold (1–2 with cross-entropy, 1–4 with the cost
loss): hold-out loss is lowest early and then rises. Trained on cost it catches 5 more failures
than LightGBM but raises about 400 more false alarms, so it costs more. Blending it in does not
beat LightGBM alone.*

![Test cost with intervals](figures/4_test_cost_intervals.png)

*The LightGBM rows come from two separate runs (the improvement script and the MLP notebook).
Their spread, 27,153 to 29,294, gives a sense of how much test cost varies between runs.*

## 4. Final model ([`scripts/inference.py`](../scripts/inference.py))

`python3 scripts/inference.py fit` trains the final model and saves it to `models/`;
`python3 scripts/inference.py predict --readouts … --specs …` predicts for new trucks from raw
files in the challenge format. Predicting from the raw test files reproduces the numbers below
exactly.

| | Validation | Test |
|---|---:|---:|
| Total cost | 29,638 | 27,153 |
| Failures caught (predicted 4) | 104 / 136 | 112 / 142 |
| Failures missed | 32 | 30 |
| False alarms | 1,631 / 4,910 | 1,588 / 4,903 |
| Cost of missed failures | 13,000 | 10,800 |
| Cost of false alarms | 16,310 | 15,880 |

Test confusion matrix (rows are actual classes, columns are predictions):

| actual | pred 0 | pred 4 |
|---|---:|---:|
| 0 | 3,315 | 1,588 |
| 1 | 9 | 17 |
| 2 | 3 | 12 |
| 3 | 9 | 32 |
| 4 | 9 | 51 |

![Failures caught by class](figures/2_failures_caught_by_class.png)

Compared with the notebook 03 model, it catches 12 more failures (7 more of class 4) for 224 more
false alarms.

## Caveats

- **The improvement runs are a quick pass** with 1 seed per fold, and the final model also uses 1 seed
  (`inference.py fit --seeds` can average more). The MLP comparison is the full run: 3 seeds per
  fold, 6 configurations.
- **Test confidence intervals are wide (about ±4,500)** because there are only 142 failing trucks,
  so test differences under about 2,500 should not be read as real.
- **Labels for censored trucks are uncertain.** Unrepaired trucks whose study ends soon after
  the cut-off are labelled 0. Down-weighting them made results worse, so they were kept at full weight.
