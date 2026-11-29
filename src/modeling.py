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

Early stopping (`es`):
  "inner"   default. Early-stops on ES_FRACTION of the *training* vehicles of each fold, then
            refits on all training vehicles with that many trees. The scored fold is never
            seen during training, so out-of-fold cost is an honest selection metric.
  "fold"    the original behaviour: early-stops on the scored fold itself. The number of
            trees is then chosen with that fold's labels, so its out-of-fold cost is
            optimistic. Kept only to reproduce earlier results.

`n_seeds` > 1 averages several models per fold (different LightGBM seeds and early-stopping
hold-outs): lower-variance probabilities, which matters because the decision is a threshold.
"""
from dataclasses import dataclass, field, replace

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import build_training_table as btt
import cost

HORIZONS = (6, 12, 24, 48)
ES_FRACTION = 0.15            # share of training vehicles held out for inner early stopping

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


def _fit(X, y, w, Xv, yv, wv, objective, num_class=None, overrides=None,
         es="inner", groups=None, seed=None):
    """One LightGBM model. Returns (model, number of trees chosen by early stopping).

    es="fold":  early-stop on (Xv, yv, wv), the fold being scored (original behaviour).
    es="inner": early-stop on ES_FRACTION of the training vehicles (`groups`), then refit on
                all of X with the chosen number of trees. (Xv, yv, wv) are not used."""
    params = dict(LGB_PARAMS, **(overrides or {}), objective=objective)
    if seed is not None:
        params["random_state"] = int(seed)
    if num_class:
        params["num_class"] = num_class
    stop = [lgb.early_stopping(EARLY_STOP, verbose=False)]

    if es == "fold":
        m = lgb.LGBMClassifier(**params)
        m.fit(X, y, sample_weight=w, eval_X=(Xv,), eval_y=(yv,), eval_sample_weight=[wv], callbacks=stop)
        return m, m.best_iteration_
    if es != "inner":
        raise ValueError(es)

    rng = np.random.default_rng(params["random_state"])
    vehicles = np.unique(groups)
    held = np.isin(groups, rng.choice(vehicles, max(1, int(len(vehicles) * ES_FRACTION)), replace=False))
    m = lgb.LGBMClassifier(**params)
    m.fit(X[~held], y[~held], sample_weight=w[~held], eval_X=(X[held],), eval_y=(y[held],),
          eval_sample_weight=[w[held]], callbacks=stop)
    n_trees = max(1, int(m.best_iteration_ or params["n_estimators"]))
    m = lgb.LGBMClassifier(**dict(params, n_estimators=n_trees))
    m.fit(X, y, sample_weight=w)
    return m, n_trees


def run(name, train, val, test, features, kind="multi", censored_weight=1.0, params=None,
        es="inner", n_seeds=1):
    """Cross-validated LightGBM of the given kind. Returns a Result with OOF/val/test probabilities.
    `params` overrides entries of LGB_PARAMS (used for tuning). `es` and `n_seeds`: see module
    docstring. Each fold averages `n_seeds` models; validation/test average all fold models."""
    y = train["class_label"].to_numpy()
    w = train_weights(train, censored_weight)
    folds = train["fold"].to_numpy()
    vid = train[btt.ID_COL].to_numpy()
    X, Xval, Xtest = train[features], val[features], test[features]
    oof = np.zeros((len(train), 5))
    pv, pt = np.zeros((len(val), 5)), np.zeros((len(test), 5))
    imp = pd.Series(0.0, index=features)
    n_iter = []
    if kind == "survival":
        gap, rep = train["gap"].to_numpy(), train["repaired"].to_numpy()

    for k in range(btt.N_FOLDS):
        tr, va = folds != k, folds == k
        for s in range(n_seeds):
            seed = btt.SEED + 1000 * s + k
            fit = lambda a, b, yy, obj, nc=None: _fit(X[a], yy[a], w[a], X[b], yy[b], w[b], obj, nc,
                                                      params, es, vid[a], seed)
            if kind == "multi":
                m, n = fit(tr, va, y, "multiclass", 5)
                p_va, p_val, p_test = m.predict_proba(X[va]), m.predict_proba(Xval), m.predict_proba(Xtest)
                models = [(m, n)]
            elif kind == "binary":
                yb = (y > 0).astype(int)
                m, n = fit(tr, va, yb, "binary")
                mix = cost.class_prior(y[tr], w[tr])[1:]
                mix = mix / mix.sum()
                expand = lambda p: np.column_stack([1 - p, p[:, None] * mix])
                p_va, p_val, p_test = (expand(m.predict_proba(Z)[:, 1]) for Z in (X[va], Xval, Xtest))
                models = [(m, n)]
            elif kind == "survival":
                F_oof, F_val, F_test, models = [], [], [], []
                for h in HORIZONS:
                    known = rep | (gap >= h)                      # censored before h -> unknown
                    yh = (rep & (gap <= h)).astype(int)
                    m, n = fit(tr & known, va & known, yh, "binary")
                    F_oof.append(m.predict_proba(X[va])[:, 1])
                    F_val.append(m.predict_proba(Xval)[:, 1])
                    F_test.append(m.predict_proba(Xtest)[:, 1])
                    models.append((m, n))
                p_va, p_val, p_test = (_cum_to_classes(F) for F in (F_oof, F_val, F_test))
            else:
                raise ValueError(kind)
            oof[va] += p_va / n_seeds
            pv += p_val / (btt.N_FOLDS * n_seeds)
            pt += p_test / (btt.N_FOLDS * n_seeds)
            for m, n in models:
                imp += pd.Series(m.booster_.feature_importance("gain"), index=features)
                n_iter.append(n)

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


# --------------------------------------------------------------------------- calibration
def calibrate(res, train, name=None):
    """Isotonic calibration of the failure probability P(class > 0), cross-fitted.

    The decision is effectively a threshold on P(failure), so its calibration decides the
    cost. For each fold, the calibration map is fitted on the other folds' out-of-fold
    predictions and applied to this fold, so OOF cost stays honest. Validation/test use a map
    fitted on all OOF predictions. Classes 1-4 keep their relative shares; only the total
    failure mass changes. The result is calibrated to the training class mix (weighted), so
    shift_prior with cost.class_prior(train labels, weights) as the source prior is exact."""
    y = (train["class_label"].to_numpy() > 0).astype(float)
    w = train["sample_weight"].to_numpy(float)
    folds = train["fold"].to_numpy()
    fail = lambda p: 1 - p[:, 0]
    iso = lambda m: IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
        fail(res.oof)[m], y[m], sample_weight=w[m])

    new_oof = np.empty(len(train))
    for k in range(btt.N_FOLDS):
        new_oof[folds == k] = iso(folds != k).predict(fail(res.oof)[folds == k])
    full = iso(np.ones(len(train), bool))
    train_prior = cost.class_prior(train["class_label"], w)
    mix = train_prior[1:] / train_prior[1:].sum()

    def rescale(p, new_fail):
        old = fail(p)
        shares = np.where(old[:, None] > 1e-12, p[:, 1:] / np.maximum(old, 1e-12)[:, None], mix)
        return np.column_stack([1 - new_fail, shares * new_fail[:, None]])

    return replace(res, name=name or f"{res.name} + calibrated",
                   oof=rescale(res.oof, new_oof),
                   val=rescale(res.val, full.predict(fail(res.val))),
                   test=rescale(res.test, full.predict(fail(res.test))),
                   train_prior=train_prior)


# --------------------------------------------------------------------------- uncertainty
def fold_costs(res, train):
    """OOF cost per 1,000 trucks for each fold separately -> (mean, std). Differences between
    models smaller than about one std are noise, not improvements."""
    w = train["sample_weight"].to_numpy()
    y = train["class_label"].to_numpy()
    folds = train["fold"].to_numpy()
    pred = cost.decide(cost.shift_prior(res.oof, res.train_prior, cost.class_prior(y, w)))
    per = [1000 * cost.total_cost(y[folds == k], pred[folds == k], w[folds == k]) / w[folds == k].sum()
           for k in range(btt.N_FOLDS)]
    return float(np.mean(per)), float(np.std(per, ddof=1))


def predictions(res, split, target_prior):
    """Cost-minimising classes for 'val' or 'test' after shifting to `target_prior`."""
    return cost.decide(cost.shift_prior(getattr(res, split), res.train_prior, target_prior))


def bootstrap_cost(y_true, pred, pred_ref=None, n_boot=2000, seed=0):
    """95% interval of total cost by resampling trucks. With `pred_ref`, also the interval of
    cost(pred) - cost(pred_ref) on the same resamples (negative = pred is cheaper)."""
    y_true = np.asarray(y_true, int)
    c = cost.COST[y_true, np.asarray(pred, int)]
    c_ref = None if pred_ref is None else cost.COST[y_true, np.asarray(pred_ref, int)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), (n_boot, len(y_true)))
    tot = c[idx].sum(axis=1)
    out = {"cost": float(c.sum()), "cost_lo": float(np.percentile(tot, 2.5)),
           "cost_hi": float(np.percentile(tot, 97.5))}
    if c_ref is not None:
        d = tot - c_ref[idx].sum(axis=1)
        out |= {"diff": float(c.sum() - c_ref.sum()), "diff_lo": float(np.percentile(d, 2.5)),
                "diff_hi": float(np.percentile(d, 97.5)), "p_cheaper": float((d < 0).mean())}
    return out
