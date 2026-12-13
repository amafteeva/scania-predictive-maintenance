# Predictive Maintenance for Scania Trucks: Component X

Final data science project. The goal is to predict how close a truck's anonymised engine part, **Component X**, is to failure, using the real-world **SCANIA Component X dataset** from the IDA 2024 Industrial Challenge.

The task is 5-class classification. Each truck's last readout is labelled by how far it is from a failure:

| Class | Time steps before failure |
|---|---|
| 0 | more than 48 (or no failure) |
| 1 | 24–48 |
| 2 | 12–24 |
| 3 | 6–12 |
| 4 | 0–6 |

Models are scored with the challenge's **misclassification cost**, not with accuracy. A missed failure costs 200–500 and a false alarm costs 7–10. See [`src/cost.py`](src/cost.py).

## Results

| | Test cost (95% interval) | Failures caught | False alarms |
|---|---:|---:|---:|
| Always predict 0 (baseline) | 56,100 | 0 / 142 | 0 |
| Always predict 4 (baseline) | 49,671 | 142 / 142 | 4,903 |
| **Final model: LightGBM, 625 features, calibrated, cost-minimising decisions** | **27,153** (23,114–31,443) | **112 / 142** | **1,588** |
| Blend: LightGBM + MLP | 27,530 (23,876–31,483) | 117 / 142 | 1,802 |
| MLP trained on the cost function (best MLP) | 29,735 (26,111–33,802) | 117 / 142 | 2,013 |

Test set: 5,045 trucks, 142 of them failing. The final model is the one
[`scripts/inference.py`](scripts/inference.py) trains and serves. An earlier version, which
early-stopped on the fold it was scored on, cost 29,671; test cost moves by about 2,000
between comparable runs, so compare models by their intervals, not single numbers.

- The final model costs **45% less** than the best trivial baseline (always predict 4) and catches **112 of 142** failing trucks in the test set.
- Predictions use the class with the **lowest expected cost**, not the most likely class.
- Rescaling the sensors in validation and test to match train gave the single biggest improvement.
- The MLP overfits after 1–2 epochs. Even when trained directly on the cost function, it raises about 400 more false alarms than LightGBM; blending the two does not beat LightGBM alone.

Full write-up and figures: [`results/RESULTS.md`](results/RESULTS.md). EDA: [`eda/EDA_results.md`](eda/EDA_results.md).

## Datasets

| Dataset | Link | Used here |
|---|---|---|
| **SCANIA Component X** (2024), main dataset | Swedish National Data Service (SND): https://snd.se/en/catalogue/dataset/2024-34 · DOI: https://doi.org/10.5878/jvb5-d390 | yes |
| Dataset paper: Kharazian et al., *SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance* | https://arxiv.org/abs/2401.15199 | reference |
| APS Failure at Scania Trucks (2016), an older related dataset | UCI ML Repository: https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks | no, kept in `data/aps/` for reference only |

The challenge description and dataset documentation are in [`documentation/`](documentation/).

### Getting the data

The Component X files are not committed to this repo. Download them from SND and put the CSVs in `data/`:

```
data/
├── train_operational_readouts.csv
├── train_specifications.csv
├── train_tte.csv
├── validation_operational_readouts.csv
├── validation_specifications.csv
├── validation_labels.csv
├── test_operational_readouts.csv
├── test_specifications.csv
└── test_labels.csv
```

## Repository structure

```
├── src/                             Reusable code, imported by the notebooks and scripts
│   ├── build_training_table.py      Feature tables: one row per truck at a cut-off readout
│   ├── cost.py                      Challenge cost matrix and expected-cost decisions
│   ├── modeling.py                  Cross-validation, LightGBM, calibration, bootstrap
│   └── mlp.py                       MLP preprocessing and training
├── notebooks/                       Experiments, numbered in the order they were done
│   ├── 01_eda.ipynb                 First look at the data
│   ├── 02_baseline_models.ipynb     First models on the raw readouts (LightGBM, CatBoost, XGBoost)
│   ├── 03_train_lightgbm.ipynb      Main modelling experiments (LightGBM, cost-based)
│   ├── 04_train_mlp.ipynb           Neural network vs LightGBM
│   ├── 05_missed_trucks.ipynb       Which failures are missed, and the miss/false-alarm trade-off
│   └── eda_Alina.ipynb              Early exploration: labels, merging readouts with specs and tte
├── scripts/
│   ├── improve_models.py            Improvement experiments (early stopping, bagging, blending)
│   ├── inference.py                 Train/save the final model and predict for new trucks
│   └── tune.py                      LightGBM hyperparameter search
├── eda/                             EDA script and write-up (eda.py, EDA_results.md)
├── results/                         RESULTS.md, figures and make_figures.py
└── documentation/                   Challenge and dataset PDFs
```

The notebooks find the project root themselves, so they run whether they are opened from
`notebooks/` or from the project root.

## How to run

Requirements: Python 3.10+ and the packages in [`requirements.txt`](requirements.txt)
(scikit-learn must be 1.7 or newer for the MLP). `xgboost` and `catboost` are optional, used
only by `notebooks/02_baseline_models.ipynb`.

```bash
pip install -r requirements.txt

# run from the project root
python3 eda/eda.py                                # EDA
python3 src/build_training_table.py               # builds data/processed/*.parquet
python3 scripts/tune.py                           # optional: hyperparameter search
jupyter notebook notebooks/03_train_lightgbm.ipynb  # LightGBM experiments
jupyter notebook notebooks/04_train_mlp.ipynb       # MLP experiments
python3 scripts/improve_models.py                 # improvement experiments
python3 results/make_figures.py                   # figures for the report

# inference: train and save the final model, then predict for new trucks from raw CSVs
python3 scripts/inference.py fit                  # -> models/component_x_lightgbm.joblib
python3 scripts/inference.py predict --readouts <readouts.csv> --specs <specifications.csv> --out predictions.csv
```

## Citation

If you use the dataset, cite it as:

> Kharazian, Z., Lindgren, T., Magnússon, S., Steinert, O., & Andersson Reyna, O. (2024). *SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance.* Swedish National Data Service. https://doi.org/10.5878/jvb5-d390

## Author

Alina Mafteeva
