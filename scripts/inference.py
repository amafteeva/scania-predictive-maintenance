"""Train, save and run the final Component X model on new trucks.

The final model is the calibrated LightGBM from the experiments ("LightGBM (calibrated)":
5-class, 625 features without the trend families, early stopping on held-out training
trucks, isotonic calibration of P(failure)). Its predictions here are identical to the
ones scored in notebooks/04_train_mlp.ipynb.

Two steps, run from the project root:

    # 1. Train on data/processed/train_table.parquet and save the model (a few minutes).
    #    Needs `python3 src/build_training_table.py` first.
    python3 scripts/inference.py fit [--seeds 3]

    # 2. Predict for new trucks from raw files in the challenge format.
    python3 scripts/inference.py predict \\
        --readouts data/test_operational_readouts.csv \\
        --specs data/test_specifications.csv \\
        --out predictions.csv

How a prediction is made, for each truck at its last readout:
    1. Features from all readouts up to the last one (src/build_training_table.py).
    2. Sensor scales matched to train (see --scale below).
    3. Average class probabilities of the fold models, then the saved calibration.
    4. Probabilities shifted from the training class mix to the deployment mix (the
       validation class mix by default: about 97% healthy trucks).
    5. The class with the lowest expected cost (cost.decide), not the most likely class.

--scale: sensor groups in validation/test are the train value times a constant, so the
features are only comparable after dividing that out.
    estimate    (default) estimate each group's factor from this batch, as
                build_training_table.harmonise_scales does. Needs a few hundred trucks;
                with fewer the estimate is noisy and a warning is printed.
    none        use the readouts as they are (data already on the training scale).
    validation, test
                reuse the factors estimated for that split when the tables were built.

Output CSV columns: vehicle_id, predicted_class (0-4), p_failure (P(class > 0) after the
shift), p_class_0 ... p_class_4 and expected_cost (of the chosen class).
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import numpy as np
import pandas as pd
import sklearn

import build_training_table as btt
import cost
import modeling as M

DEFAULT_MODEL = ROOT / "models" / "component_x_lightgbm.joblib"
EXCLUDED_FAMILIES = ("trend__", "group_trend", "group_accel__")   # as in the final model
SCALE_QUANTILES = (0.25, 0.5, 0.75, 0.9)                          # as in harmonise_scales
MIN_TRUCKS_FOR_SCALE = 300


# --------------------------------------------------------------------------- fit
def fit(seeds=1, path=DEFAULT_MODEL):
    """Train the final model on the training table and save everything inference needs.

    Args:
        seeds: Models per fold to average (the scored run used 1; more is steadier).
        path: Where to save the model bundle.

    Returns:
        The saved bundle (dict).
    """
    t0 = time.time()
    train, val, test = M.load_tables()
    features = M.feature_set(train, EXCLUDED_FAMILIES)
    print(f"training on {len(train):,} rows, {len(features)} features, {seeds} seed(s) per fold", flush=True)
    res = M.calibrate(M.run("LightGBM", train, val, test, features, "multi", n_seeds=seeds, keep_models=True),
                      train, "LightGBM (calibrated)")

    val_prior = cost.class_prior(val["class_label"])
    oof_mean, oof_std = M.fold_costs(res, train)
    costs = M.evaluate(res, train, val, val_prior, test=test)
    print(f"OOF cost per 1k {oof_mean:.0f} ± {oof_std:.0f}, validation cost {costs['val_cost']:.0f}, "
          f"test cost {costs['test_cost']:.0f}")

    train_specs = pd.read_csv(btt.DATA / "train_specifications.csv")
    spec_categories = {c: sorted(train_specs[c].dropna().unique()) for c in train_specs.columns if c != btt.ID_COL}
    sensors = [c[len("last__"):] for c in btt.feature_columns(train) if c.startswith("last__")]
    reference = btt.group_rate_totals(train, sensors)
    factors_file = btt.OUT / "scale_factors.json"

    bundle = {
        "models": res.models,                    # one list of classifiers per (fold, seed)
        "features": features,
        "spec_categories": spec_categories,
        "calibrator": res.calibrator,
        "train_prior": res.train_prior,
        "deploy_prior": val_prior,
        "train_rate_quantiles": {g: [float(reference[g].quantile(q)) for q in SCALE_QUANTILES]
                                 for g in reference.columns},
        "scale_factors": json.loads(factors_file.read_text()) if factors_file.exists() else {},
        "info": {"name": res.name, "seeds": seeds, "oof_cost_per_1k": oof_mean,
                 "val_cost": costs["val_cost"], "test_cost": costs["test_cost"],
                 "lightgbm": M.lgb.__version__, "sklearn": sklearn.__version__,
                 "trained": time.strftime("%Y-%m-%d %H:%M")},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    print(f"model -> {path} ({path.stat().st_size / 1e6:.1f} MB, {(time.time() - t0) / 60:.1f} min)")
    return bundle


# --------------------------------------------------------------------------- predict
def load_model(path=DEFAULT_MODEL):
    """Load a bundle saved by ``fit``."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found: run `python3 scripts/inference.py fit` first")
    return joblib.load(path)


def read_readouts(path):
    """Read operational readouts in the challenge format, sorted by truck and time."""
    columns = pd.read_csv(path, nrows=0).columns
    readouts = pd.read_csv(path, dtype={c: np.float32 for c in columns if c not in (btt.ID_COL, "time_step")})
    readouts = readouts.sort_values([btt.ID_COL, "time_step"], kind="stable").reset_index(drop=True)
    if readouts.duplicated([btt.ID_COL, "time_step"]).any():
        raise ValueError("a truck has two readouts at the same time_step")
    return readouts


def _estimate_scale(readouts, table, bundle):
    """Per sensor group, this batch's scale relative to train (``harmonise_scales`` logic,
    with train's quantiles taken from the bundle instead of the training table)."""
    sensors = btt.sensor_columns(readouts)
    ours = btt.group_rate_totals(table, sensors)
    factors = {}
    for group in btt.sensor_groups(sensors):
        ref = bundle["train_rate_quantiles"].get(group)
        if ref is None:
            factors[group] = 1.0
            continue
        ratios = [a / b for a, b in zip((ours[group].quantile(q) for q in SCALE_QUANTILES), ref)
                  if b > 0 and a > 0]
        factors[group] = float(np.median(ratios)) if ratios else 1.0
    return factors


def build_table(readouts, specs, bundle, scale="estimate"):
    """Feature table (one row per truck, at its last readout), on the training scale.

    Args:
        readouts: Raw readouts, sorted by truck and time (``read_readouts``).
        specs: Specifications table with ``vehicle_id``.
        bundle: Loaded model bundle.
        scale: ``"estimate"``, ``"none"``, ``"validation"`` or ``"test"`` (module docstring).

    Returns:
        A tuple ``(table, factors)``: the feature table and the scale factors divided out.
    """
    readouts = readouts.copy()
    last_rows = readouts.groupby(btt.ID_COL).tail(1).index.to_numpy()
    sensors = btt.sensor_columns(readouts)

    if scale == "none":
        factors = {}
    elif scale == "estimate":
        n_trucks = readouts[btt.ID_COL].nunique()
        if n_trucks < MIN_TRUCKS_FOR_SCALE:
            print(f"warning: estimating sensor scales from only {n_trucks} trucks is unreliable; "
                  "consider --scale none/validation/test", file=sys.stderr)
        unscaled = btt.build_features(readouts, last_rows, specs, bundle["spec_categories"])
        factors = _estimate_scale(readouts, unscaled, bundle)
    elif scale in bundle["scale_factors"]:
        factors = bundle["scale_factors"][scale]
    else:
        raise ValueError(f"unknown --scale {scale!r}; saved factors exist for {list(bundle['scale_factors'])}")

    for group, cols in btt.sensor_groups(sensors).items():
        if group in factors:
            readouts[cols] = readouts[cols] / np.float32(factors[group])
    table = btt.build_features(readouts, last_rows, specs, bundle["spec_categories"])

    missing = [c for c in bundle["features"] if c not in table.columns]
    if missing:
        raise ValueError(f"{len(missing)} model features could not be built, e.g. {missing[:5]}; "
                         "are the readout columns the same as in training?")
    return table, factors


def predict_proba(table, bundle):
    """Calibrated class probabilities at the deployment class mix, shape ``(n, 5)``."""
    X = table[bundle["features"]]
    raw = np.mean([m.predict_proba(X) for group in bundle["models"] for m in group], axis=0)
    calibrated = M.apply_calibration(raw, bundle["calibrator"])
    return cost.shift_prior(calibrated, bundle["train_prior"], bundle["deploy_prior"])


def predict(readouts, specs, bundle, scale="estimate"):
    """Predicted class and probabilities for each truck at its last readout.

    Args:
        readouts: Raw readouts (``read_readouts``).
        specs: Specifications table.
        bundle: Loaded model bundle (``load_model``).
        scale: Sensor-scale handling, see the module docstring.

    Returns:
        DataFrame with one row per truck (columns listed in the module docstring).
    """
    table, _ = build_table(readouts, specs, bundle, scale)
    proba = predict_proba(table, bundle)
    pred = cost.decide(proba)
    expected = proba @ cost.COST
    out = pd.DataFrame({btt.ID_COL: table[btt.ID_COL].to_numpy(), "predicted_class": pred,
                        "p_failure": 1 - proba[:, 0]})
    for k in range(proba.shape[1]):
        out[f"p_class_{k}"] = proba[:, k]
    out["expected_cost"] = expected[np.arange(len(pred)), pred]
    return out


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit", help="train the final model and save it")
    p_fit.add_argument("--seeds", type=int, default=1, help="models per fold to average (default 1)")
    p_fit.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"output path (default {DEFAULT_MODEL})")

    p_pred = sub.add_parser("predict", help="predict for trucks in raw challenge-format files")
    p_pred.add_argument("--readouts", type=Path, required=True, help="operational readouts CSV")
    p_pred.add_argument("--specs", type=Path, required=True, help="specifications CSV")
    p_pred.add_argument("--out", type=Path, default=Path("predictions.csv"), help="output CSV")
    p_pred.add_argument("--scale", default="estimate", help="estimate (default), none, validation or test")
    p_pred.add_argument("--labels", type=Path, help="optional labels CSV (vehicle_id, class_label): print the cost")
    p_pred.add_argument("--model", type=Path, default=DEFAULT_MODEL)

    args = parser.parse_args(argv)
    if args.command == "fit":
        fit(args.seeds, args.model)
        return

    bundle = load_model(args.model)
    out = predict(read_readouts(args.readouts), pd.read_csv(args.specs), bundle, args.scale)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{len(out):,} trucks -> {args.out}")
    print("predicted classes:", out["predicted_class"].value_counts().sort_index().to_dict())
    if args.labels:
        y = out[[btt.ID_COL]].merge(pd.read_csv(args.labels), on=btt.ID_COL, how="left")["class_label"]
        known = y.notna().to_numpy()
        print(f"total cost on {known.sum():,} labelled trucks: "
              f"{cost.total_cost(y[known].astype(int), out['predicted_class'][known]):,.0f}")


if __name__ == "__main__":
    main()
