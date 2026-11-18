"""Model training and cost-based evaluation for the Component X tables.

Every experiment uses the table's vehicle-grouped `fold` column, trains LightGBM with the
table's `sample_weight`, and turns probabilities into classes with `cost.decide`. The
5 fold models are averaged for validation/test predictions (no refit).

Three model types:
  multi     5-class classifier
  binary    "failure within 48" classifier, expanded to 5 classes with the training
            failure-class mix
  survival  one classifier per horizon (6/12/24/48): "failure within h". A censored row
            (unrepaired truck, study ends < h after the cut-off) is unknown for that horizon
            and left out, so censoring is handled per horizon instead of calling it class 0.
            Cumulative risks F(6) <= F(12) <= F(24) <= F(48) become class probabilities.
"""
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

import build_training_table as btt
import cost

HORIZONS = (6, 12, 24, 48)

LGB_PARAMS = dict(
    learning_rate=0.05, n_estimators=2000, num_leaves=31, min_child_samples=50,
    colsample_bytree=0.5, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
    n_jobs=-1, verbose=-1, random_state=btt.SEED,
)
EARLY_STOP = 100


@dataclass
class Result:
    name: str
    oof: np.ndarray                 # (n_train, 5) out-of-fold probabilities, training class mix
    val: np.ndarray                 # (n_val, 5)
    test: np.ndarray                # (n_test, 5)
    train_prior: np.ndarray         # class mix the probabilities are calibrated to
    importance: pd.Series = field(repr=False, default=None)
    n_iter: list = field(default_factory=list)


def load_tables():
    P = btt.OUT
    train, val, test = (pd.read_parquet(P / f"{s}_table.parquet") for s in ("train", "validation", "test"))
    tte = pd.read_csv(btt.DATA / "train_tte.csv")
    t = train[["vehicle_id"]].merge(tte, on="vehicle_id", how="left")
    train["gap"] = (t["length_of_study_time_step"] - train["cutoff_time"]).to_numpy()
    train["repaired"] = (t["in_study_repair"] == 1).to_numpy()
    return train, val, test


def feature_set(train, exclude_prefixes=()):
    feats = [c for c in btt.feature_columns(train) if c not in ("gap", "repaired")]
    return [c for c in feats if not c.startswith(tuple(exclude_prefixes))]


def train_weights(train, censored_weight=1.0):
    w = train["sample_weight"].to_numpy(float).copy()
    w[train["censored"].to_numpy()] *= censored_weight
    return w


def _fit(X, y, w, Xv, yv, wv, objective, num_class=None, overrides=None):
    params = dict(LGB_PARAMS, **(overrides or {}), objective=objective)
    if num_class:
        params["num_class"] = num_class
    m = lgb.LGBMClassifier(**params)
    m.fit(X, y, sample_weight=w, eval_X=(Xv,), eval_y=(yv,), eval_sample_weight=[wv],
          callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    return m


def run(name, train, val, test, features, kind="multi", censored_weight=1.0, params=None):
    """Cross-validated LightGBM of the given kind. Returns a Result with OOF/val/test probabilities.
    `params` overrides entries of LGB_PARAMS (used for tuning)."""
    y = train["class_label"].to_numpy()
    w = train_weights(train, censored_weight)
    folds = train["fold"].to_numpy()
    X, Xval, Xtest = train[features], val[features], test[features]
    oof = np.zeros((len(train), 5))
    pv, pt = np.zeros((len(val), 5)), np.zeros((len(test), 5))
    imp = pd.Series(0.0, index=features)
    n_iter = []

    for k in range(btt.N_FOLDS):
        tr, va = folds != k, folds == k
        if kind == "multi":
            m = _fit(X[tr], y[tr], w[tr], X[va], y[va], w[va], "multiclass", 5, params)
            oof[va] = m.predict_proba(X[va])
            pv += m.predict_proba(Xval) / btt.N_FOLDS
            pt += m.predict_proba(Xtest) / btt.N_FOLDS
            models = [m]
        elif kind == "binary":
            yb = (y > 0).astype(int)
            m = _fit(X[tr], yb[tr], w[tr], X[va], yb[va], w[va], "binary", overrides=params)
            mix = cost.class_prior(y[tr], w[tr])[1:]
            mix = mix / mix.sum()
            expand = lambda p: np.column_stack([1 - p, p[:, None] * mix])
            oof[va] = expand(m.predict_proba(X[va])[:, 1])
            pv += expand(m.predict_proba(Xval)[:, 1]) / btt.N_FOLDS
            pt += expand(m.predict_proba(Xtest)[:, 1]) / btt.N_FOLDS
            models = [m]
        elif kind == "survival":
            gap, rep = train["gap"].to_numpy(), train["repaired"].to_numpy()
            F_oof, F_val, F_test, models = [], [], [], []
            for h in HORIZONS:
                known = rep | (gap >= h)                      # censored before h -> unknown
                yh = (rep & (gap <= h)).astype(int)
                a, b = tr & known, va & known
                m = _fit(X[a], yh[a], w[a], X[b], yh[b], w[b], "binary", overrides=params)
                F_oof.append(m.predict_proba(X[va])[:, 1])
                F_val.append(m.predict_proba(Xval)[:, 1])
                F_test.append(m.predict_proba(Xtest)[:, 1])
                models.append(m)
            oof[va] = _cum_to_classes(F_oof)
            pv += _cum_to_classes(F_val) / btt.N_FOLDS
            pt += _cum_to_classes(F_test) / btt.N_FOLDS
        else:
            raise ValueError(kind)
        for m in models:
            imp += pd.Series(m.booster_.feature_importance("gain"), index=features)
            n_iter.append(m.best_iteration_)

    # The prior the probabilities are calibrated to: label mix under the training weights,
    # except for survival, whose targets are not the class labels -> its mean OOF probability.
    prior = oof.T @ w / w.sum() if kind == "survival" else cost.class_prior(y, w)
    return Result(name, oof, pv, pt, prior, imp.sort_values(ascending=False), n_iter)


def _cum_to_classes(F):
    """Cumulative failure risks at HORIZONS -> probabilities for classes 0..4."""
    F = np.maximum.accumulate(np.column_stack(F), axis=1)       # enforce monotone in h
    F6, F12, F24, F48 = F.T
    return np.column_stack([1 - F48, F48 - F24, F24 - F12, F12 - F6, F6])


def blend(name, results):
    """Average of several Results' probabilities, each first shifted to a common prior."""
    common = np.mean([r.train_prior for r in results], axis=0)
    sh = lambda attr: np.mean([cost.shift_prior(getattr(r, attr), r.train_prior, common) for r in results], axis=0)
    return Result(name, sh("oof"), sh("val"), sh("test"), common)


def evaluate(res, train, val, target_prior, test=None):
    """Costs for one Result.

    oof_cost_per_1k: weighted OOF cost per 1,000 trucks at the TRAINING class mix (decisions
                     on unshifted probabilities): the main model-selection number.
    val_cost:        validation total cost after shifting probabilities to `target_prior`.
    test_cost:       same on test, only when `test` is passed (final check, not for tuning).
    """
    w = train["sample_weight"].to_numpy()
    oof_pred = cost.decide(cost.shift_prior(res.oof, res.train_prior, cost.class_prior(train["class_label"], w)))
    out = {
        "model": res.name,
        "oof_cost_per_1k": 1000 * cost.total_cost(train["class_label"], oof_pred, w) / w.sum(),
        "val_cost": cost.total_cost(val["class_label"],
                                    cost.decide(cost.shift_prior(res.val, res.train_prior, target_prior))),
    }
    if test is not None:
        out["test_cost"] = cost.total_cost(test["class_label"],
                                           cost.decide(cost.shift_prior(res.test, res.train_prior, target_prior)))
    return out


def confusion(y_true, proba, train_prior, target_prior):
    pred = cost.decide(cost.shift_prior(proba, train_prior, target_prior))
    return pd.crosstab(pd.Series(y_true, name="actual"), pd.Series(pred, name="predicted"))
