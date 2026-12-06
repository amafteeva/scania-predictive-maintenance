"""Random search of LightGBM settings for the 5-class model, scored by out-of-fold cost.

Run from the project root:
    python3 scripts/tune.py [n_trials]

Writes data/processed/tuning_results.csv and data/processed/best_params.json, which
notebooks/03_train_lightgbm.ipynb picks up. Validation/test costs are recorded for
information only; the choice uses out-of-fold cost alone.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cost  # noqa: E402  (needs the src/ path above)
import modeling as M  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

SPACE = {
    "num_leaves": [15, 31, 63],
    "min_child_samples": [20, 50, 100, 200],
    "colsample_bytree": [0.3, 0.5, 0.8],
    "subsample": [0.7, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0],
    "learning_rate": [0.03, 0.05],
}
# Feature set chosen in notebooks/03_train_lightgbm.ipynb: everything except the trend features,
# which did not help (out-of-fold cost 7,658 vs 7,496).
EXCLUDE = ("trend__", "group_trend", "group_accel__")


def main(n_trials=8, seed=0):
    """Try random LightGBM settings and save the one with the lowest out-of-fold cost.

    Trial 0 always uses the current defaults, so the search can only keep or improve them.

    Args:
        n_trials: Number of settings to try, including the defaults.
        seed: Random seed for drawing the settings.
    """
    train, val, test = M.load_tables()
    feats = M.feature_set(train, EXCLUDE)
    val_prior = cost.class_prior(val["class_label"])
    rng = np.random.default_rng(seed)

    trials = [{}]                                   # trial 0 = current defaults
    while len(trials) < n_trials:
        trial = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        trial = {k: (v.item() if hasattr(v, "item") else v) for k, v in trial.items()}   # numpy -> plain Python
        if trial not in trials:
            trials.append(trial)

    rows = []
    for i, params in enumerate(trials):
        res = M.run(f"trial {i}", train, val, test, feats, "multi", params=params)
        row = M.evaluate(res, train, val, val_prior, test=test) | params | {"mean_iter": np.mean(res.n_iter)}
        rows.append(row)
        is_cost = lambda k, v: isinstance(v, float) and k.endswith("cost") or k == "oof_cost_per_1k"
        print({k: (round(v) if is_cost(k, v) else v) for k, v in row.items()}, flush=True)
        pd.DataFrame(rows).to_csv(M.btt.OUT / "tuning_results.csv", index=False)

    df = pd.DataFrame(rows)
    best = trials[int(df["oof_cost_per_1k"].idxmin())]
    (M.btt.OUT / "best_params.json").write_text(json.dumps(best, indent=1))
    print("best by out-of-fold cost:", best)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
