# Technical Report: Cost-Sensitive Failure Prediction for Scania Component X

**Author:** Alina Mafteeva
**Dataset:** SCANIA Component X (IDA 2024 Industrial Challenge), [doi:10.5878/jvb5-d390](https://doi.org/10.5878/jvb5-d390)
**Code:** [`src/`](../src/), experiments in [`notebooks/`](../notebooks/), detailed result tables in [`RESULTS.md`](../results/RESULTS.md)

---

## Abstract

We predict how close an anonymised engine component (Component X) is to failure for 5,045
Scania test trucks, using each truck's multivariate history of cumulative sensor counters and
its specification. The task is 5-class classification scored by an asymmetric
misclassification cost: a missed failure costs 200–500, while a false alarm costs 7–10.

The final model is a 5-class LightGBM on 625 engineered features. It uses vehicle-grouped
cross-validation, early stopping on held-out training trucks, isotonic calibration of
P(failure), and a decision rule that picks the class with the lowest expected cost.

On the held-out test set it reaches a **total cost of 27,153** (95% bootstrap interval
23,114–31,443). That is **52% below** always predicting "healthy" (56,100) and **45% below**
always predicting "imminent failure" (49,671). It catches **112 of 142** failing trucks and
raises 1,588 false alarms among 4,903 healthy trucks.

The single largest improvement did not come from modelling. It came from finding and removing
a per-sensor-group **scale shift** between the train and evaluation splits. An MLP, including
one trained directly on the cost function, did not beat LightGBM.

---

## 1. Problem definition

### 1.1 Data

| | Train | Validation | Test |
|---|---:|---:|---:|
| Trucks | 23,550 | 5,046 | 5,045 |
| Operational readouts | 1,122,452 | 196,227 | 198,140 |
| Readouts per truck (median) | 43 | 34 | 34 |
| Labels | time-to-event (`in_study_repair`, `length_of_study_time_step`) | class 0–4 at last readout | class 0–4 at last readout |

- **Readouts:** 105 anonymised features in 14 sensor groups. 8 groups are single counters.
  6 are histograms with 10–36 bins (`397`, `459`, `291`, `167`, `272`, `158`).
- **Monotone counters:** every feature is cumulative and never decreases over time.
- **Skew:** values reach about 1e9.
- **Missing data:** missingness is low (0.3%) and mostly the whole `291` group at once.
- **Specifications:** 8 categorical specification columns (`Spec_0`–`Spec_7`, 2–29 levels).

### 1.2 Target

Each validation and test truck is labelled by the time left before failure at its last readout:

| Class | Time steps before failure | Validation | Test |
|---|---|---:|---:|
| 0 | > 48 (or no failure) | 4,910 (97.3%) | 4,903 (97.2%) |
| 1 | 24–48 | 16 | 26 |
| 2 | 12–24 | 14 | 15 |
| 3 | 6–12 | 30 | 41 |
| 4 | 0–6 | 76 | 60 |

Train labels are not given in this form. They have to be derived from the time-to-event table
(9.65% of train trucks were repaired during the study; see section 3.1).

### 1.3 Evaluation metric

The score is the total cost under the challenge cost matrix `COST[actual, predicted]`
([`src/cost.py`](../src/cost.py)):

| actual \ predicted | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| **0** | 0 | 7 | 8 | 9 | 10 |
| **1** | 200 | 0 | 7 | 8 | 9 |
| **2** | 300 | 200 | 0 | 7 | 8 |
| **3** | 400 | 300 | 200 | 0 | 7 |
| **4** | 500 | 400 | 300 | 200 | 0 |

The matrix is highly asymmetric. Under-predicting a failure is 20–70× more expensive than a
false alarm, and predicting class 4 for *any* failing truck costs at most 9. In practice the
problem therefore reduces to deciding, for each truck, between class 0 ("fine") and class 4
("send to workshop").

---

## 2. Exploratory findings that shaped the design

Full EDA: [`eda/EDA_results.md`](../eda/EDA_results.md).

1. **Extreme class imbalance.** Only about 2.7% of evaluation trucks are in classes 1–4.
2. **No single strong signal.** The best single feature has |r| = 0.07 with repair, so the
   signal has to come from engineered features and their interactions.
3. **Cumulative counters.** Raw values mostly encode truck age and usage volume. Rates,
   recent changes and histogram *shapes* carry the information about how the truck is used now.
4. **Non-random cut-off in validation and test.** The "last readout" of a validation or test truck
   is not uniformly random over its history. Dropping each train truck's final 0–12 readouts
   reproduces the validation cut-off time and readout-count distributions (KS ≈ 0.06), whereas a
   uniform pick does not (KS ≈ 0.31). Training samples were drawn the same way.
5. **Per-group scale shift between splits.** In validation and test, nearly every sensor group equals
   the train value times a constant (for example group `272`: ×0.15 in validation, ×0.85 in test).
   The ratio is the same across quantiles, so it is a rescaling, not a population shift
   (section 3.3).

---

## 3. Method

### 3.1 Building the training table ([`src/build_training_table.py`](../src/build_training_table.py))

**Cut-off sampling.** For every train truck, `N_CUTOFFS = 3` cut-off readouts are drawn without
replacement from its last `MAX_DROPPED + 1 = 13` readouts, matching how the evaluation splits
were cut. Features use only readouts at or before the cut-off, so no information leaks from the future.

**Labelling.** A cut-off at time *t* on a truck repaired at time *T* gets the class of the window
containing *T − t*: (0,6] → 4, (6,12] → 3, (12,24] → 2, (24,48] → 1. Otherwise it gets class 0.

Unrepaired trucks whose study ends less than 48 units after the cut-off are *censored*: their
true class is unknown. Following the organisers' labelling (validation is 97% class 0), they
are labelled 0 and flagged in a `censored` column.

**Features (625 in the final set).** Sensor counters are forward-filled within each truck.

| Family | Definition |
|---|---|
| `cutoff_time`, `n_readouts`, `recent_dt` | truck age, history length, look-back span |
| `last__*` | counter value at the cut-off |
| `rate__*` | lifetime rate = value / age |
| `change__*`, `recent_rate__*` | increase over the last 24 time units, and that increase per unit |
| `share__*` | each histogram bin's share of its histogram over the lifetime |
| `recent_share__*` | the same shares computed on the last-24-unit increase |
| `Spec_0`–`Spec_7` | specification categoricals (levels unseen in train → NaN) |

Trend features (recent rate / lifetime rate per sensor and per group, over 12/24/48-unit
windows) were also built. They are scale-free, but they did not improve OOF cost, so they are
excluded from the final set.

**Folds.** `StratifiedGroupKFold` with 5 folds, grouped by `vehicle_id`, so the three cut-offs
of a truck never fall in different folds.

### 3.2 Decision rule ([`src/cost.py`](../src/cost.py))

The model outputs class probabilities **p**. The decision rule turns them into a prediction in two steps:

1. **Prior shift** (Saerens et al., 2002). The probabilities are re-weighted from the training
   class mix to the deployment (validation) class mix:
   pₖ′ ∝ pₖ · π_deploy,k / π_train,k.
2. **Bayes decision.** The prediction is argminⱼ Σₖ pₖ′ · COST[k, j], the class with the lowest
   expected cost, *not* argmax pₖ.

A sensitivity sweep over a "caution factor" *k*, which scales the failure probabilities before
deciding, showed that cost is lowest at k ≈ 1–1.25. The expected-cost rule therefore needs no
manual threshold tuning ([`figures/cost_tradeoff.png`](../results/figures/cost_tradeoff.png)).

### 3.3 Sensor scale harmonisation

For every sensor group and evaluation split, we compute a scale factor: the median, over the
0.25/0.5/0.75/0.9 quantiles, of the ratio between that split's group-rate-total quantile and
train's. The raw readouts are divided by this factor before features are built. The factors are
stored in `scale_factors.json` and inside the saved model bundle.

At inference time, the factor can be re-estimated from the incoming batch, which is reliable
from about 300 trucks upward. Alternatively, the stored validation or test factors can be reused.

### 3.4 Model ([`src/modeling.py`](../src/modeling.py))

- **Learner:** LightGBM multiclass (5 classes). Learning rate 0.05, up to 2,000 trees,
  31 leaves, `min_child_samples` 50, column subsampling 0.5, row subsampling 0.8, L2 = 1.0.
  Specification columns are native categoricals.
- **Sample weights:** each truck's cut-offs are weighted so that every truck counts equally.
- **Early stopping ("inner"):** inside each fold, 15% of the *training* trucks are held out to
  pick the number of trees (patience 100). The model is then refit on all training trucks of the
  fold. The scored fold is never used for model selection, so out-of-fold (OOF) cost is an
  unbiased selection metric.
- **Ensembling:** validation and test probabilities are the average of the 5 fold models.
  There is no full-data refit.
- **Calibration:** P(failure) = 1 − p₀ is recalibrated with isotonic regression. The mapping is
  cross-fitted on OOF predictions. The calibrated failure mass is redistributed over classes 1–4
  in proportion to the model's own failure mix.

### 3.5 Model selection protocol

- **Primary metric:** OOF cost on train, per 1,000 trucks, with its standard deviation across folds.
- **Secondary check:** validation cost.
- **Test** was scored only at the end, for the final comparison, with paired bootstrap 95%
  intervals (2,000 resamples).
- A change was kept only if it improved OOF cost by more than half a fold standard deviation.

---

## 4. Experiments

### 4.1 Features and model variants ([`notebooks/03_train_lightgbm.ipynb`](../notebooks/03_train_lightgbm.ipynb))

| Experiment | OOF cost / 1k | Val cost | Kept |
|---|---:|---:|---|
| Always predict 0 | 23,062 | 57,400 | baseline |
| Always predict 4 | 9,771 | 49,566 | baseline |
| Multiclass, 528 features | 7,718 | 31,145 | yes |
| Binary "fails within 48" | 7,814 | 30,760 | no |
| **+ recent histogram shares (625 features)** | **7,496** | **29,559** | **yes** |
| + trend features (786) | 7,703 | 28,817 | no |
| Censored rows weighted ×0.5 / ×0.25 / dropped | 7,700 / 7,820 / 8,169 | 29,076 / 31,889 / 33,021 | no |
| Survival model (4 horizons) | 8,074 | 31,516 | no |
| Top 100 / 200 / 300 features | 7,659 / 7,599 / 7,533 | 29,315 / 29,943 / 28,800 | no |
| Random hyperparameter search (7 trials) | 7,604 best | — | no; defaults won |

**Scale harmonisation.** Without it, the same model cost 39,365 on validation and 31,506 on
test, and it flagged 76% of healthy trucks. OOF cost cannot detect this problem because it uses
train data only, which shows that a validation check on a separately collected split is necessary.

### 4.2 Robustness and calibration ([`src/improve_models.py`](../src/improve_models.py))

| Model | OOF cost / 1k (± fold std) | Val cost |
|---|---:|---:|
| Notebook 03 model, re-run (fold early stopping) | 7,721 ± 186 | 29,311 |
| Inner early stopping | 7,704 ± 218 | 29,530 |
| **+ isotonic calibration (final)** | **7,827 ± 122** | **29,638** |
| Binary + calibrated | 7,608 ± 320 | 28,156 |
| Blend binary + multi, calibrated (lowest OOF) | 7,547 ± 337 | 28,682 |
| Without `cutoff_time` / `n_readouts` | 7,812 ± 323 | 30,841 |

- **Run-to-run noise** is about 200 per 1,000 trucks. Most differences in 4.1 lie within it.
- **The lowest-OOF blend was not reliably better** than the single model. The paired test
  difference was +216 (95% CI −2,344 to +2,498), and P(blend cheaper) = 0.42.
- **The final model is the calibrated single LightGBM.** It has an honest OOF estimate, the
  lowest fold variance, calibrated probabilities, and the simplest deployment.
- **The model does not just learn truck age.** Removing the two age features raises validation
  cost by only about 5%.

### 4.3 Neural network ([`notebooks/04_train_mlp.ipynb`](../notebooks/04_train_mlp.ipynb), [`src/mlp.py`](../src/mlp.py))

The MLP uses the same table, folds, weights and decision rule as LightGBM. Inputs (1,204) are
processed in this order:

1. signed log transform;
2. standardisation;
3. median imputation, with missing-value indicators;
4. clipping;
5. one-hot encoding of the specifications.

Two training objectives were compared:

- **Cross-entropy** (scikit-learn `MLPClassifier`).
- **Direct cost loss.** This is a custom NumPy MLP (ReLU, softmax, Adam). It minimises the
  expected misclassification cost under its softmax outputs, plus a small cross-entropy term
  for stability:

  L = Σᵢ wᵢ [ Σₖ pᵢₖ · COST[yᵢ, k] / 500 + λ · CE(yᵢ, pᵢ) ],  λ = `ce_mix`

  The analytic gradient was verified numerically (max relative error ≈ 1e-8).

| MLP (3 seeds per fold) | OOF cost / 1k | Val cost |
|---|---:|---:|
| 128, cross-entropy | 7,725 ± 241 | 31,278 |
| 256-128, cross-entropy | 7,716 ± 277 | 30,643 |
| 256-128-64, α = 0.01, cross-entropy | 7,759 ± 117 | 30,330 |
| **128, cost loss, λ = 0.1** | **7,632 ± 361** | 31,378 |
| 128, pure cost loss, λ = 0 | 8,262 ± 192 | 41,496 |
| 256-128, cost loss, λ = 0.1 | 7,731 ± 365 | 32,001 |

- The cost-trained MLP has the lowest OOF cost of any single model, but by less than its fold
  spread.
- **Pure cost loss fails on validation (41,496).** Without the cross-entropy term, the outputs
  become decision scores rather than probabilities, so the prior shift to the validation class
  mix breaks.
- Every MLP overfits within 1–4 epochs.

---

## 5. Final results

### 5.1 Test set comparison

| Model | Test cost (95% CI) | Failures caught | False alarms | P(cheaper than final) |
|---|---:|---:|---:|---:|
| Always predict 0 | 56,100 | 0 / 142 | 0 | — |
| Always predict 4 | 49,671 | 142 / 142 | 4,903 | — |
| **LightGBM, calibrated (final)** | **27,153 (23,114–31,443)** | **112 / 142** | **1,588** | — |
| Blend LightGBM + MLP | 27,530 (23,876–31,483) | 117 / 142 | 1,802 | 0.38 |
| MLP, cost loss, calibrated | 29,735 (26,111–33,802) | 117 / 142 | 2,013 | 0.06 |

![Test cost with 95% intervals](../results/figures/4_test_cost_intervals.png)

### 5.2 Final model in detail

| | Validation | Test |
|---|---:|---:|
| Total cost | 29,638 | 27,153 |
| Failures caught | 104 / 136 | 112 / 142 |
| Failures missed | 32 | 30 |
| False alarms | 1,631 / 4,910 | 1,588 / 4,903 |
| Cost of missed failures | 13,000 | 10,800 |
| Cost of false alarms | 16,310 | 15,880 |

Test confusion matrix (the model only ever predicts 0 or 4, as expected under this cost matrix):

| actual | pred 0 | pred 4 |
|---|---:|---:|
| 0 | 3,315 | 1,588 |
| 1 | 9 | 17 |
| 2 | 3 | 12 |
| 3 | 9 | 32 |
| 4 | 9 | 51 |

![Cost breakdown](../results/figures/1_cost_breakdown.png)
![Failures caught by class](../results/figures/2_failures_caught_by_class.png)

- **Cost split:** false alarms make up about 58% of test cost, missed failures about 42%.
- **Catch rate by class:** 85% of class 4 trucks (failure within 6 units) are caught, but only
  65% of class 1 trucks (24–48 units). Early warnings are hardest.

### 5.3 Most important features

![Feature importance](../results/figures/5_feature_importance.png)

- The strongest features are truck age (`cutoff_time`) and history length (`n_readouts`).
- Next come **recent usage rates** of sensor groups `158`, `459` and `397`.
- Of these, `158` and `459` also lead the univariate correlation ranking in the EDA.

---

## 6. Deployment ([`src/inference.py`](../src/inference.py))

```bash
python3 src/inference.py fit [--seeds N]                     # -> models/component_x_lightgbm.joblib (~3 MB)
python3 src/inference.py predict --readouts R.csv --specs S.csv \
        [--scale estimate|none|validation|test] [--labels L.csv] --out predictions.csv
```

The saved bundle contains:

- the fold models and the feature list;
- the specification categories;
- the isotonic calibrator;
- the training and deployment class priors;
- the training rate quantiles (used to re-estimate scale factors);
- the stored scale factors.

`predict` works on raw CSVs in the challenge format. It applies scale harmonisation, rebuilds
the features at each truck's last readout, and runs the same calibrate → prior-shift → expected-cost
pipeline as the experiments. Its output columns are:

- `predicted_class`;
- `p_failure`;
- per-class probabilities;
- the expected cost of the decision.

Running it on the raw test files reproduces the reported test cost exactly: 27,153, with a max
probability difference of 1e-16.

---

## 7. Limitations

- **Small number of positive cases.** Test has only 142 failing trucks, so 95% intervals are
  about ±4,000. Test differences below about 2,500 are not distinguishable from noise, and
  several "improvements" in section 4 fall in that range.
- **Censored labels.** Unrepaired trucks near the end of the study are labelled 0 but may fail
  soon after. Down-weighting or dropping them made results worse, so they were kept, but the
  label noise remains.
- **Scale shift is estimated, not known.** Harmonisation assumes the shift is a pure per-group
  rescaling. That fits the observed quantile ratios, but it is a data-driven assumption. With
  small batches (under about 300 trucks), the stored factors should be used instead of
  re-estimated ones.
- **Deployment prior.** The decision rule targets the validation class mix (about 2.7% failing).
  If the real fleet's failure rate differs, the prior should be updated, or the decisions will
  be miscalibrated in cost.
- **Single seed.** The final model uses 1 seed per fold. `fit --seeds` can average more seeds for
  steadier probabilities.

## 8. Conclusions

1. **Decision theory matters more than model choice here.** Turning calibrated probabilities into
   expected-cost decisions, with a prior shift, gives near-optimal thresholds without tuning.
2. **Understanding the data-collection process gave the biggest gains.** The scale shift and the
   non-uniform cut-off were both found by comparing the splits, and fixing the scale shift
   improved validation cost by about 25%.
3. **Gradient-boosted trees remain the best choice for this tabular task.** A carefully regularised
   MLP, even one optimised directly for the challenge cost, overfits quickly and raises more false
   alarms. Blending it with LightGBM gives no reliable benefit.
4. **The final model halves the cost of the trivial strategies.** It catches 79% of failing trucks
   while sending about one in three healthy trucks for a check. The remaining cost is dominated by
   false alarms, which points to the specificity of early-warning signals as the main direction for
   future work.

## References

- Kharazian, Z., Lindgren, T., Magnússon, S., Steinert, O., & Andersson Reyna, O. (2024).
  *SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive
  Maintenance.* Swedish National Data Service. https://doi.org/10.5878/jvb5-d390 ·
  arXiv:2401.15199
- Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to
  new a priori probabilities: a simple procedure. *Neural Computation*, 14(1), 21–41.
- Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
