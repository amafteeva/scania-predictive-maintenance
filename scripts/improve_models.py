# %% [markdown]
# # Improving the Component X models
#
# Builds on `notebooks/03_train_lightgbm.ipynb`. Each step changes one thing and is kept only if the
# **out-of-fold (OOF) cost** improves by more than its noise (the fold-to-fold std).
#
# 1. **Honest early stopping.** `modeling.run` used to early-stop on the fold it then scored,
#    so the number of trees was picked with that fold's labels and OOF cost was optimistic.
#    It now early-stops on 15% of the *training* vehicles and refits.
# 2. **Seed bagging.** Average several models per fold: steadier probabilities, and the
#    decision is a threshold on them.
# 3. **Calibration.** Cross-fitted isotonic calibration of P(failure) before the prior shift.
# 4. **Re-test the trend features, binary and survival models** with the steadier setup;
#    earlier differences (e.g. 7,496 vs 7,703) were within noise.
# 5. **Blend** the calibrated models.
# 6. **Robustness check** without `cutoff_time` / `n_readouts` (the top-2 features by gain).
#
# Run from the project root after `python3 src/build_training_table.py`:
#     python3 scripts/improve_models.py            (full, slow: several bagged runs)
#     QUICK=1 python3 scripts/improve_models.py    (1 seed, for a fast first pass)
# Outputs: data/processed/improvement_results.csv and an updated submission file.

# %%
import os
import sys
import time
import warnings
from pathlib import Path

# Make src/ importable, whether run as a script, with %run, or pasted into a notebook.
ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd

import cost
import modeling as M

QUICK = os.environ.get("QUICK") == "1"
N_SEEDS = 1 if QUICK else 5
SURVIVAL_SEEDS = 1 if QUICK else 3          # survival fits 4 models per fold and seed
TREND = ("trend__", "group_trend", "group_accel__")
AGE = ("cutoff_time", "n_readouts")

train, val, test = M.load_tables()
w = train["sample_weight"].to_numpy()
val_prior = cost.class_prior(val["class_label"])
base_feats = M.feature_set(train, TREND)                  # current best set ("multi + recent shares")
trend_feats = M.feature_set(train)
print(f"{len(base_feats)} base features, {len(trend_feats)} with trends; seeds per fold: {N_SEEDS}")

results, rows = {}, []


def record(res, note=""):
    """Score a model, add it to the results table and print a one-line summary.

    Args:
        res: The model's ``modeling.Result``.
        note: Free-text note for the results table.

    Returns:
        ``res`` unchanged, so calls can be chained.
    """
    seconds = time.time() - record.t0
    mean, std = M.fold_costs(res, train)
    ev = M.evaluate(res, train, val, val_prior)
    results[res.name] = res
    rows.append({"model": res.name, "oof_cost_per_1k": mean, "oof_fold_std": std,
                 "val_cost": ev["val_cost"], "minutes": seconds / 60, "note": note})
    record.t0 = time.time()
    print(f"{res.name:<55} OOF {mean:7.0f} ± {std:4.0f}   val {ev['val_cost']:7.0f}   ({seconds/60:.1f} min)",
          flush=True)
    return res


record.t0 = time.time()   # start of the timer for the next record() call


def better(a, b):
    """Check whether model ``a`` really beats model ``b`` on out-of-fold cost.

    Args:
        a: Name of the challenger model.
        b: Name of the current model.

    Returns:
        True if ``a`` is cheaper than ``b`` by more than half of ``b``'s fold-to-fold
        standard deviation; otherwise False (keep ``b``).
    """
    ra = next(r for r in rows if r["model"] == a)
    rb = next(r for r in rows if r["model"] == b)
    return ra["oof_cost_per_1k"] < rb["oof_cost_per_1k"] - 0.5 * rb["oof_fold_std"]


def table():
    """Return all recorded results as a DataFrame indexed by model name, rounded for display."""
    return pd.DataFrame(rows).set_index("model").round({"oof_cost_per_1k": 0, "oof_fold_std": 0,
                                                       "val_cost": 0, "minutes": 1})

# %% [markdown]
# ## 1–3. Same model, fixed early stopping, bagging, calibration

# %%
cur = record(M.run("current (early stop on scored fold)", train, val, test, base_feats, "multi", es="fold"),
             "reproduces 03_train_lightgbm.ipynb")
r1 = record(M.run("inner early stopping", train, val, test, base_feats, "multi"), "honest OOF")
r2 = record(M.run(f"inner ES + {N_SEEDS}-seed bagging", train, val, test, base_feats, "multi",
                  n_seeds=N_SEEDS)) if N_SEEDS > 1 else r1
r3 = record(M.calibrate(r2, train, f"{r2.name} + calibrated"))
best = r3.name if better(r3.name, r2.name) else r2.name
print("carry forward:", best)
table()

# %% [markdown]
# Note: step 0 vs step 1 compares a biased number with an honest one. If step 1's OOF cost
# is *higher*, that is the optimism being removed, not the model getting worse; check
# `val_cost`, which neither setup touches.

# %% [markdown]
# ## 4. Re-test other model types with the steadier setup

# %%
def bagged(name, feats, kind, seeds=N_SEEDS):
    """Train a seed-bagged model and calibrate it.

    Args:
        name: Model name.
        feats: Feature columns.
        kind: ``"multi"``, ``"binary"`` or ``"survival"``.
        seeds: Number of models per fold to average.

    Returns:
        The calibrated ``modeling.Result``.
    """
    res = M.run(name, train, val, test, feats, kind, n_seeds=seeds)
    return M.calibrate(res, train, f"{name} + calibrated")


candidates = [best]
for name, feats, kind, seeds in [
    ("multi + trends", trend_feats, "multi", N_SEEDS),
    ("binary", base_feats, "binary", N_SEEDS),
    ("survival", base_feats, "survival", SURVIVAL_SEEDS),
]:
    candidates.append(record(bagged(name, feats, kind, seeds)).name)
table()

# %% [markdown]
# ## 5. Blend
# Average the calibrated models (each shifted to a common prior), then re-calibrate the blend.
# Two blends: all candidates, and the best two by OOF cost.

# %%
ranked = sorted(candidates, key=lambda n: next(r["oof_cost_per_1k"] for r in rows if r["model"] == n))
for members in (ranked, ranked[:2]):
    short = ["multi" if m == best else m.replace(" + calibrated", "") for m in members]
    label = "blend: " + " | ".join(short)
    blended = M.blend(label, [results[m] for m in members])
    candidates.append(record(M.calibrate(blended, train, f"{label} + calibrated")).name)

final_name = min(candidates, key=lambda n: next(r["oof_cost_per_1k"] for r in rows if r["model"] == n))
print("lowest OOF cost:", final_name)
table()

# %% [markdown]
# ## 6. Robustness: without truck age and readout count
# `cutoff_time` and `n_readouts` are the top-2 features by gain. Repaired trucks' records end
# at the repair, so a short history partly reflects *how the data was collected*, not wear.
# This run shows how much of the result depends on them; report it, but don't select on it.

# %%
age_free = [c for c in base_feats if not c.startswith(AGE)]
record(bagged("multi, no cutoff_time / n_readouts", age_free, "multi"), "robustness check only")
table()

# %% [markdown]
# ## 7. Final model vs current: validation and test with 95% intervals
# Test is used here only. The paired bootstrap resamples trucks and compares both models on
# the same resample; `p_cheaper` is the share of resamples where the new model costs less.

# %%
final = results[final_name]
summary = []
for split, y in (("val", val["class_label"]), ("test", test["class_label"])):
    new = M.predictions(final, split, val_prior)
    old = M.predictions(cur, split, val_prior)
    b_new, b_old = M.bootstrap_cost(y, new, old), M.bootstrap_cost(y, old)
    for label, b in (("current", b_old), (final_name, b_new)):
        summary.append({"split": split, "model": label, **{k: round(v) if k != "p_cheaper" else round(v, 3)
                                                             for k, v in b.items()}})
summary = pd.DataFrame(summary).set_index(["split", "model"])
print(summary)

for split, y in (("val", val["class_label"]), ("test", test["class_label"])):
    pred = M.predictions(final, split, val_prior)
    print(f"\n{split} confusion matrix (final model)")
    print(pd.crosstab(pd.Series(y.to_numpy(), name="actual"), pd.Series(pred, name="predicted")))

# %%
out_dir = M.btt.OUT
table().to_csv(out_dir / "improvement_results.csv")
summary.to_csv(out_dir / "improvement_final_vs_current.csv")
sub = pd.DataFrame({"vehicle_id": test["vehicle_id"],
                    "predicted_class": M.predictions(final, "test", val_prior)})
sub.to_csv(out_dir / "IDA_Industrial_challenge_2024_predictions_improved.csv", index=False)
print(f"\nresults -> {out_dir / 'improvement_results.csv'}")
print(f"submission ({len(sub)} rows) -> {out_dir / 'IDA_Industrial_challenge_2024_predictions_improved.csv'}")
