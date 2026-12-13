"""Model training and cost-based evaluation for the Component X tables.

Every experiment uses the table's vehicle-grouped ``fold`` column, trains LightGBM with
the table's ``sample_weight``, and turns probabilities into classes with
``cost.decide``. Validation/test predictions are the average of the 5 fold models (no
refit on all data).

Three model types (``kind``):
    multi:    A 5-class classifier.
    binary:   A "failure within 48" classifier. Its failure risk is spread over classes
              1-4 using the training failure mix.
    survival: One classifier per horizon (6/12/24/48), each predicting "failure within
              h". A censored row (unrepaired truck whose study ends less than h after
              the cut-off) is unknown for that horizon and left out, so censoring is
              handled per horizon instead of calling it class 0. The cumulative risks
              F(6) <= F(12) <= F(24) <= F(48) become class probabilities.

Early stopping (``es``):
    inner: The default. Early-stops on ``ES_FRACTION`` of each fold's *training* trucks,
           then refits on all training trucks with that many trees. The scored fold is
           never seen during training, so the out-of-fold cost is an honest selection
           metric.
    fold:  The original behaviour: early-stops on the scored fold itself. The number of
           trees is then chosen with that fold's labels, so its out-of-fold cost is
           optimistic. Kept only to reproduce earlier results.

``n_seeds`` > 1 averages several models per fold (different LightGBM seeds and
early-stopping hold-outs). That gives steadier probabilities, which matters because the
decision is a threshold on them.
"""
from dataclasses import dataclass, field, replace

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import build_training_table as btt
import cost

HORIZONS = (6, 12, 24, 48)
ES_FRACTION = 0.15            # share of training trucks held out for inner early stopping

LGB_PARAMS = dict(
    learning_rate=0.05, n_estimators=2000, num_leaves=31, min_child_samples=50,
    colsample_bytree=0.5, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
    n_jobs=-1, verbose=-1, random_state=btt.SEED,
)
EARLY_STOP = 100


@dataclass
class Result:
    """Predicted class probabilities of one cross-validated model.

    Attributes:
        name: Model name, used as its label in result tables.
        oof: Out-of-fold probabilities on train, shape ``(n_train, 5)``.
        val: Validation probabilities, shape ``(n_val, 5)``.
        test: Test probabilities, shape ``(n_test, 5)``.
        train_prior: Class mix the probabilities are calibrated to. Pass it to
            ``cost.shift_prior`` as the source prior.
        importance: Total LightGBM gain per feature, highest first (None for an MLP).
        n_iter: Number of trees (or epochs) kept for each fitted model.
        models: The fitted fold models, only when ``run(..., keep_models=True)``: one
            list of LightGBM classifiers per (fold, seed), averaged for new data.
        calibrator: Set by ``calibrate``: ``(isotonic map fitted on all out-of-fold
            predictions, failure-class mix)``, for ``apply_calibration`` on new data.
    """

    name: str
    oof: np.ndarray
    val: np.ndarray
    test: np.ndarray
    train_prior: np.ndarray
    importance: pd.Series = field(repr=False, default=None)
    n_iter: list = field(default_factory=list)
    models: list = field(repr=False, default_factory=list)
    calibrator: tuple = field(repr=False, default=None)


def load_tables():
    """Load the train, validation and test tables built by ``build_training_table.py``.

    Two helper columns are added to train for the survival model: ``gap`` (time from
    the cut-off to the end of the truck's study) and ``repaired``.

    Returns:
        A tuple ``(train, val, test)`` of DataFrames.
    """
    processed = btt.OUT
    train, val, test = (pd.read_parquet(processed / f"{split}_table.parquet")
                        for split in ("train", "validation", "test"))
    tte = pd.read_csv(btt.DATA / "train_tte.csv")
    study = train[["vehicle_id"]].merge(tte, on="vehicle_id", how="left")
    train["gap"] = (study["length_of_study_time_step"] - train["cutoff_time"]).to_numpy()
    train["repaired"] = (study["in_study_repair"] == 1).to_numpy()
    return train, val, test


def feature_set(train, exclude_prefixes=()):
    """List the feature columns, optionally leaving out some feature families.

    Args:
        train: The training table.
        exclude_prefixes: Column-name prefixes to drop, e.g. ``("trend__",)``.

    Returns:
        List of feature column names (never ``gap`` or ``repaired``).
    """
    features = [c for c in btt.feature_columns(train) if c not in ("gap", "repaired")]
    return [c for c in features if not c.startswith(tuple(exclude_prefixes))]


def train_weights(train, censored_weight=1.0):
    """Return the training weight of each row.

    Args:
        train: The training table.
        censored_weight: Extra multiplier for censored rows (uncertain class-0 labels).

    Returns:
        Array of ``sample_weight`` values, with censored rows scaled by ``censored_weight``.
    """
    weights = train["sample_weight"].to_numpy(float).copy()
    weights[train["censored"].to_numpy()] *= censored_weight
    return weights


def _fit(X, y, w, X_eval, y_eval, w_eval, objective, num_class=None, overrides=None,
         es="inner", groups=None, seed=None):
    """Fit one LightGBM model with early stopping.

    Args:
        X: Training features.
        y: Training labels.
        w: Training weights.
        X_eval: Features of the scored fold (used only when ``es="fold"``).
        y_eval: Labels of the scored fold (used only when ``es="fold"``).
        w_eval: Weights of the scored fold (used only when ``es="fold"``).
        objective: LightGBM objective, ``"multiclass"`` or ``"binary"``.
        num_class: Number of classes for ``"multiclass"``.
        overrides: Entries that replace ``LGB_PARAMS``.
        es: ``"inner"`` stops early on a vehicle-grouped share (``ES_FRACTION``) of the
            training data and then refits on all of it; ``"fold"`` stops early on
            ``(X_eval, y_eval, w_eval)``.
        groups: Truck id per training row, so the inner hold-out keeps trucks together.
        seed: Random seed; defaults to the one in ``LGB_PARAMS``.

    Returns:
        A tuple ``(model, n_trees)``: the fitted ``LGBMClassifier`` and the number of
        trees chosen by early stopping.

    Raises:
        ValueError: If ``es`` is not ``"inner"`` or ``"fold"``.
    """
    params = dict(LGB_PARAMS, **(overrides or {}), objective=objective)
    if seed is not None:
        params["random_state"] = int(seed)
    if num_class:
        params["num_class"] = num_class
    stop = [lgb.early_stopping(EARLY_STOP, verbose=False)]

    if es == "fold":
        model = lgb.LGBMClassifier(**params)
        model.fit(X, y, sample_weight=w, eval_X=(X_eval,), eval_y=(y_eval,),
                  eval_sample_weight=[w_eval], callbacks=stop)
        return model, model.best_iteration_
    if es != "inner":
        raise ValueError(es)

    # Hold out a random share of the training trucks, find the number of trees on them,
    # then refit on all training rows with that many trees.
    rng = np.random.default_rng(params["random_state"])
    trucks = np.unique(groups)
    held_out = rng.choice(trucks, max(1, int(len(trucks) * ES_FRACTION)), replace=False)
    held = np.isin(groups, held_out)
    model = lgb.LGBMClassifier(**params)
    model.fit(X[~held], y[~held], sample_weight=w[~held], eval_X=(X[held],), eval_y=(y[held],),
              eval_sample_weight=[w[held]], callbacks=stop)
    n_trees = max(1, int(model.best_iteration_ or params["n_estimators"]))
    model = lgb.LGBMClassifier(**dict(params, n_estimators=n_trees))
    model.fit(X, y, sample_weight=w)
    return model, n_trees


def run(name, train, val, test, features, kind="multi", censored_weight=1.0, params=None,
        es="inner", n_seeds=1, keep_models=False):
    """Train a cross-validated LightGBM model and collect its probabilities.

    Each fold averages ``n_seeds`` models; validation/test average all the fold models.

    Args:
        name: Model name for the result tables.
        train: Training table (from ``load_tables``).
        val: Validation table.
        test: Test table.
        features: Feature columns to use.
        kind: ``"multi"``, ``"binary"`` or ``"survival"`` (see the module docstring).
        censored_weight: Weight multiplier for censored rows.
        params: Entries that replace ``LGB_PARAMS`` (used for tuning).
        es: Early-stopping mode, ``"inner"`` or ``"fold"`` (see the module docstring).
        n_seeds: Number of models per fold to average.
        keep_models: Keep the fitted models in ``Result.models`` (needed to predict on
            new data, see ``scripts/inference.py``).

    Returns:
        A ``Result`` with out-of-fold, validation and test probabilities.

    Raises:
        ValueError: If ``kind`` is not one of the three types.
    """
    y = train["class_label"].to_numpy()
    w = train_weights(train, censored_weight)
    folds = train["fold"].to_numpy()
    truck_ids = train[btt.ID_COL].to_numpy()
    X, X_val, X_test = train[features], val[features], test[features]
    oof = np.zeros((len(train), 5))
    val_proba, test_proba = np.zeros((len(val), 5)), np.zeros((len(test), 5))
    importance = pd.Series(0.0, index=features)
    n_iter, kept = [], []
    if kind == "survival":
        gap, repaired = train["gap"].to_numpy(), train["repaired"].to_numpy()

    for k in range(btt.N_FOLDS):
        in_train, in_fold = folds != k, folds == k
        for s in range(n_seeds):
            seed = btt.SEED + 1000 * s + k

            def fit(rows, eval_rows, target, objective, num_class=None):
                return _fit(X[rows], target[rows], w[rows], X[eval_rows], target[eval_rows], w[eval_rows],
                            objective, num_class, params, es, truck_ids[rows], seed)

            if kind == "multi":
                model, n_trees = fit(in_train, in_fold, y, "multiclass", 5)
                p_fold, p_val, p_test = (model.predict_proba(Z) for Z in (X[in_fold], X_val, X_test))
                models = [(model, n_trees)]
            elif kind == "binary":
                failed = (y > 0).astype(int)
                model, n_trees = fit(in_train, in_fold, failed, "binary")
                # Spread P(failure) over classes 1-4 with the training failure mix.
                failure_mix = cost.class_prior(y[in_train], w[in_train])[1:]
                failure_mix = failure_mix / failure_mix.sum()

                def to_classes(p_fail):
                    return np.column_stack([1 - p_fail, p_fail[:, None] * failure_mix])

                p_fold, p_val, p_test = (to_classes(model.predict_proba(Z)[:, 1])
                                         for Z in (X[in_fold], X_val, X_test))
                models = [(model, n_trees)]
            elif kind == "survival":
                risk_fold, risk_val, risk_test, models = [], [], [], []
                for h in HORIZONS:
                    known = repaired | (gap >= h)                 # censored before h -> unknown
                    fails_within_h = (repaired & (gap <= h)).astype(int)
                    model, n_trees = fit(in_train & known, in_fold & known, fails_within_h, "binary")
                    risk_fold.append(model.predict_proba(X[in_fold])[:, 1])
                    risk_val.append(model.predict_proba(X_val)[:, 1])
                    risk_test.append(model.predict_proba(X_test)[:, 1])
                    models.append((model, n_trees))
                p_fold, p_val, p_test = (_cum_to_classes(F) for F in (risk_fold, risk_val, risk_test))
            else:
                raise ValueError(kind)

            oof[in_fold] += p_fold / n_seeds
            val_proba += p_val / (btt.N_FOLDS * n_seeds)
            test_proba += p_test / (btt.N_FOLDS * n_seeds)
            if keep_models:
                kept.append([model for model, _ in models])
            for model, n_trees in models:
                importance += pd.Series(model.booster_.feature_importance("gain"), index=features)
                n_iter.append(n_trees)

    # The prior the probabilities are calibrated to: the label mix under the training
    # weights. Survival targets are not the class labels, so for it use the mean OOF
    # probability instead.
    prior = oof.T @ w / w.sum() if kind == "survival" else cost.class_prior(y, w)
    return Result(name, oof, val_proba, test_proba, prior, importance.sort_values(ascending=False), n_iter,
                  kept)


def _cum_to_classes(F):
    """Turn cumulative failure risks into class probabilities.

    Args:
        F: List of four arrays, P(failure within h) for h in ``HORIZONS``.

    Returns:
        Probabilities for classes 0-4, shape ``(n, 5)``.
    """
    F = np.maximum.accumulate(np.column_stack(F), axis=1)       # risk can't drop as h grows
    F6, F12, F24, F48 = F.T
    return np.column_stack([1 - F48, F48 - F24, F24 - F12, F12 - F6, F6])


def blend(name, results):
    """Average several models' probabilities after shifting them to a common prior.

    Args:
        name: Name of the blended model.
        results: List of ``Result`` objects to average.

    Returns:
        A ``Result`` whose ``train_prior`` is the mean of the members' priors.
    """
    common = np.mean([r.train_prior for r in results], axis=0)

    def average(attr):
        return np.mean([cost.shift_prior(getattr(r, attr), r.train_prior, common) for r in results], axis=0)

    return Result(name, average("oof"), average("val"), average("test"), common)


def evaluate(res, train, val, target_prior, test=None):
    """Compute the costs used to compare models.

    Args:
        res: The model's ``Result``.
        train: Training table (labels, weights).
        val: Validation table (labels).
        target_prior: Class mix to shift validation/test probabilities to.
        test: Test table. Pass it only for a final check, never for choosing models.

    Returns:
        Dict with:
            model: ``res.name``.
            oof_cost_per_1k: Weighted out-of-fold cost per 1,000 trucks at the training
                class mix. This is the main number for choosing models.
            val_cost: Total validation cost after shifting to ``target_prior``.
            test_cost: Same on test; only present when ``test`` is passed.
    """
    w = train["sample_weight"].to_numpy()
    train_mix = cost.class_prior(train["class_label"], w)
    oof_pred = cost.decide(cost.shift_prior(res.oof, res.train_prior, train_mix))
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
    """Build the confusion matrix of the cost-minimising predictions.

    Args:
        y_true: Actual classes.
        proba: Predicted probabilities, calibrated to ``train_prior``.
        train_prior: Class mix of ``proba``.
        target_prior: Class mix to shift to before deciding.

    Returns:
        DataFrame with actual classes as rows and predicted classes as columns.
    """
    pred = cost.decide(cost.shift_prior(proba, train_prior, target_prior))
    return pd.crosstab(pd.Series(y_true, name="actual"), pd.Series(pred, name="predicted"))


# --------------------------------------------------------------------------- calibration
def calibrate(res, train, name=None):
    """Calibrate the failure probability P(class > 0) with cross-fitted isotonic regression.

    The decision is in effect a threshold on P(failure), so how well that number is
    calibrated decides the cost. For each fold, the calibration map is fitted on the
    other folds' out-of-fold predictions and applied to this fold, so the out-of-fold
    cost stays honest. Validation/test use a map fitted on all out-of-fold predictions.
    Classes 1-4 keep their relative shares; only the total failure probability changes.

    Args:
        res: The model's ``Result``.
        train: Training table (labels, weights, folds).
        name: Name of the calibrated model; defaults to ``"<name> + calibrated"``.

    Returns:
        A new ``Result``, calibrated to the weighted training class mix, so
        ``cost.shift_prior`` with that mix as the source prior is exact.
    """
    failed = (train["class_label"].to_numpy() > 0).astype(float)
    w = train["sample_weight"].to_numpy(float)
    folds = train["fold"].to_numpy()

    def p_fail(proba):
        return 1 - proba[:, 0]

    def fit_isotonic(rows):
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        return iso.fit(p_fail(res.oof)[rows], failed[rows], sample_weight=w[rows])

    new_oof = np.empty(len(train))
    for k in range(btt.N_FOLDS):
        new_oof[folds == k] = fit_isotonic(folds != k).predict(p_fail(res.oof)[folds == k])
    full_map = fit_isotonic(np.ones(len(train), bool))
    train_prior = cost.class_prior(train["class_label"], w)
    failure_mix = train_prior[1:] / train_prior[1:].sum()
    calibrator = (full_map, failure_mix)

    return replace(res, name=name or f"{res.name} + calibrated",
                   oof=_replace_p_fail(res.oof, new_oof, failure_mix),
                   val=apply_calibration(res.val, calibrator),
                   test=apply_calibration(res.test, calibrator),
                   train_prior=train_prior, calibrator=calibrator)


def _replace_p_fail(proba, new_p_fail, failure_mix):
    """Replace P(failure), keeping each row's split between classes 1-4."""
    old = 1 - proba[:, 0]
    shares = np.where(old[:, None] > 1e-12, proba[:, 1:] / np.maximum(old, 1e-12)[:, None], failure_mix)
    return np.column_stack([1 - new_p_fail, shares * new_p_fail[:, None]])


def apply_calibration(proba, calibrator):
    """Apply a calibration from ``calibrate`` (``Result.calibrator``) to new probabilities.

    Args:
        proba: Uncalibrated probabilities from the same model, shape ``(n, 5)``.
        calibrator: ``(isotonic map, failure-class mix)`` from ``Result.calibrator``.

    Returns:
        Calibrated probabilities, at the weighted training class mix.
    """
    full_map, failure_mix = calibrator
    return _replace_p_fail(proba, full_map.predict(1 - proba[:, 0]), failure_mix)


# --------------------------------------------------------------------------- uncertainty
def fold_costs(res, train):
    """Compute the out-of-fold cost per 1,000 trucks for each fold separately.

    Differences between models smaller than about one standard deviation are noise,
    not improvements.

    Args:
        res: The model's ``Result``.
        train: Training table (labels, weights, folds).

    Returns:
        A tuple ``(mean, std)`` over the folds.
    """
    w = train["sample_weight"].to_numpy()
    y = train["class_label"].to_numpy()
    folds = train["fold"].to_numpy()
    pred = cost.decide(cost.shift_prior(res.oof, res.train_prior, cost.class_prior(y, w)))
    per_fold = []
    for k in range(btt.N_FOLDS):
        in_fold = folds == k
        per_fold.append(1000 * cost.total_cost(y[in_fold], pred[in_fold], w[in_fold]) / w[in_fold].sum())
    return float(np.mean(per_fold)), float(np.std(per_fold, ddof=1))


def predictions(res, split, target_prior):
    """Return the cost-minimising classes for validation or test.

    Args:
        res: The model's ``Result``.
        split: ``"val"`` or ``"test"``.
        target_prior: Class mix to shift the probabilities to first.

    Returns:
        Integer array of predicted classes.
    """
    return cost.decide(cost.shift_prior(getattr(res, split), res.train_prior, target_prior))


def bootstrap_cost(y_true, pred, pred_ref=None, n_boot=2000, seed=0):
    """Estimate a 95% interval for the total cost by resampling trucks.

    Args:
        y_true: Actual classes.
        pred: Predicted classes.
        pred_ref: Optional predictions of a reference model. If given, the cost
            difference is also bootstrapped on the same resamples.
        n_boot: Number of bootstrap resamples.
        seed: Random seed.

    Returns:
        Dict with ``cost``, ``cost_lo`` and ``cost_hi``. With ``pred_ref`` also
        ``diff`` (negative means ``pred`` is cheaper), ``diff_lo``, ``diff_hi`` and
        ``p_cheaper`` (share of resamples where ``pred`` costs less).
    """
    y_true = np.asarray(y_true, int)
    costs = cost.COST[y_true, np.asarray(pred, int)]
    ref_costs = None if pred_ref is None else cost.COST[y_true, np.asarray(pred_ref, int)]
    rng = np.random.default_rng(seed)
    resamples = rng.integers(0, len(y_true), (n_boot, len(y_true)))
    totals = costs[resamples].sum(axis=1)
    out = {"cost": float(costs.sum()), "cost_lo": float(np.percentile(totals, 2.5)),
           "cost_hi": float(np.percentile(totals, 97.5))}
    if ref_costs is not None:
        diffs = totals - ref_costs[resamples].sum(axis=1)
        out |= {"diff": float(costs.sum() - ref_costs.sum()), "diff_lo": float(np.percentile(diffs, 2.5)),
                "diff_hi": float(np.percentile(diffs, 97.5)), "p_cheaper": float((diffs < 0).mean())}
    return out
