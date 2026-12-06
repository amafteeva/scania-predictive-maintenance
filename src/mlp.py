"""Multilayer perceptron (MLP) for the Component X tables, in the same framework as modeling.py.

``run`` returns a ``modeling.Result``, so evaluate / calibrate / blend / fold_costs /
bootstrap_cost work unchanged, and the MLP can be compared (and blended) with LightGBM.

Why the preprocessing matters for a neural network (trees don't need any of it):
    * Counters reach ~1e9 and are very skewed -> signed log1p, then standardise.
    * Missing values (NaN, or inf from divisions) -> median imputation plus a
      missing-indicator column.
    * Outliers -> clip the standardised values to [-5, 5].
    * Truck specifications (categorical) -> one-hot.
All of it is fitted on the training part of each fold only, so nothing leaks into the
scored fold.

Training: Adam, mini-batches, an L2 penalty and the table's ``sample_weight``. Two losses
(``MLPConfig.loss``):
    ce:   Weighted cross-entropy (sklearn ``MLPClassifier``). It learns probabilities;
          the cost rule is applied afterwards by ``cost.decide``.
    cost: The challenge cost itself (the NumPy network ``CostMLP``). The softmax outputs
          p are treated as a randomised decision, so the loss is the expected cost
          ``sum_k p_k * COST[y, k]``, divided by ``COST.max()`` to sit on the same scale
          as cross-entropy. This is the smooth version of ``total_cost``: it pushes
          probability onto the cheapest class for each truck. Pure expected-cost
          training is non-convex and its gradient vanishes once p is confidently wrong,
          so ``ce_mix`` times the cross-entropy is added to keep it stable (``ce_mix=0``
          is pure cost). The outputs are then decision scores tuned to the training
          class mix, not calibrated probabilities: ``shift_prior`` to the validation mix
          is only approximate for them, and ``modeling.calibrate`` re-calibrates
          P(failure).

Early stopping uses ``ES_FRACTION`` of the *training* trucks (grouped by truck, like
``modeling.run`` with ``es="inner"``); the epoch with the lowest weighted hold-out loss
(the training objective) is kept.

Requires scikit-learn >= 1.7 (``MLPClassifier.partial_fit`` with ``sample_weight``).
"""
import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import build_training_table as btt
import cost
import modeling as M

if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) < (1, 7):
    raise ImportError(f"mlp.py needs scikit-learn >= 1.7 (you have {sklearn.__version__}): "
                      "pip install -U scikit-learn")

ES_FRACTION = 0.15
CLASSES = np.arange(5)


@dataclass
class MLPConfig:
    """Settings for one MLP.

    Attributes:
        hidden: Number of neurons in each hidden layer.
        alpha: L2 penalty strength.
        lr: Adam learning rate.
        batch_size: Mini-batch size.
        max_epochs: Maximum number of passes over the training data.
        patience: Stop after this many epochs without improvement on the hold-out.
        loss: ``"ce"`` (cross-entropy) or ``"cost"`` (expected challenge cost).
        ce_mix: Only for ``loss="cost"``: weight of the stabilising cross-entropy term.
    """

    hidden: tuple = (256, 128)
    alpha: float = 1e-3
    lr: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 60
    patience: int = 6
    loss: str = "ce"
    ce_mix: float = 0.1

    def label(self):
        """Return a short readable name, e.g. ``"MLP 128, alpha 0.001"``."""
        out = f"MLP {'-'.join(map(str, self.hidden))}, alpha {self.alpha:g}"
        if self.loss == "cost":
            out += f", cost loss (ce_mix {self.ce_mix:g})"
        return out


@dataclass
class History:
    """Loss after every epoch of one training run.

    Attributes:
        train_loss: Loss on the training part, one value per epoch.
        val_loss: Loss on the early-stopping hold-out, one value per epoch.
        best_epoch: Epoch (1-based) whose weights were kept.
    """

    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    best_epoch: int = 0


# --------------------------------------------------------------------------- preprocessing
def _signed_log1p(x):
    """Apply ``sign(x) * log(1 + |x|)``, turning inf into NaN so it gets imputed.

    Args:
        x: Array-like of numbers.

    Returns:
        Float64 array of the same shape.
    """
    x = np.asarray(x, dtype=np.float64)
    x = np.where(np.isfinite(x), x, np.nan)
    return np.sign(x) * np.log1p(np.abs(x))


def _clip(x):
    """Clip standardised values to [-5, 5] to limit the effect of outliers."""
    return np.clip(x, -5, 5)


def make_preprocessor(train, features):
    """Build the (unfitted) preprocessing pipeline for the MLP.

    Args:
        train: Training table, used to tell categorical from numeric columns.
        features: Feature columns to preprocess.

    Returns:
        A ``ColumnTransformer``: numeric columns get signed log1p, median imputation
        with missing indicators, standardisation and clipping; categorical columns get
        one-hot encoding.
    """
    categorical_cols = [c for c in features if isinstance(train[c].dtype, pd.CategoricalDtype)]
    numeric_cols = [c for c in features if c not in categorical_cols]
    numeric = make_pipeline(
        FunctionTransformer(_signed_log1p, feature_names_out="one-to-one"),
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        FunctionTransformer(_clip, feature_names_out="one-to-one"),
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="missing"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return ColumnTransformer([("num", numeric, numeric_cols), ("cat", categorical, categorical_cols)])


def _as_object(df, features):
    """Convert categoricals to plain objects so the imputer/encoder accept unseen levels and NaN.

    Args:
        df: A table.
        features: Columns to keep.

    Returns:
        A copy of ``df[features]`` with categorical columns as object dtype.
    """
    out = df[features].copy()
    for column in out.columns:
        if isinstance(out[column].dtype, pd.CategoricalDtype):
            out[column] = out[column].astype(object)
    return out


# --------------------------------------------------------------------------- cost loss
COST_SCALE = float(cost.COST.max())


def cost_loss(y, P, w, ce_mix=0.0):
    """Compute the weighted mean expected cost (scaled), plus an optional cross-entropy term.

    Per row: ``sum_k P[k] * COST[y, k] / COST_SCALE - ce_mix * log P[y]``.

    Args:
        y: Actual classes, shape ``(n,)``.
        P: Predicted probabilities, shape ``(n, 5)``.
        w: Row weights, shape ``(n,)``.
        ce_mix: Weight of the cross-entropy term (0 = pure expected cost).

    Returns:
        The weighted mean loss as a float.
    """
    y = np.asarray(y, int)
    P = np.clip(P, 1e-12, 1.0)
    per_row = (P * cost.COST[y]).sum(axis=1) / COST_SCALE
    if ce_mix:
        per_row = per_row - ce_mix * np.log(P[np.arange(len(y)), y])
    return float(np.average(per_row, weights=w))


def cost_loss_grad(y, P, w, ce_mix=0.0):
    """Compute the gradient of ``cost_loss`` with respect to the softmax logits.

    Args:
        y: Actual classes, shape ``(n,)``.
        P: Softmax outputs, shape ``(n, 5)``.
        w: Row weights, shape ``(n,)``.
        ce_mix: Weight of the cross-entropy term.

    Returns:
        Gradient array of shape ``(n, 5)``, already weighted by ``w / w.sum()``.
    """
    y = np.asarray(y, int)
    C = cost.COST[y] / COST_SCALE
    G = P * (C - (P * C).sum(axis=1, keepdims=True))      # d E[cost] / d logits
    if ce_mix:
        G = G + ce_mix * (P - np.eye(5)[y])                # d CE / d logits
    return G * (w / w.sum())[:, None]


class CostMLP:
    """Small NumPy MLP (ReLU hidden layers, softmax output) trained with Adam on ``cost_loss``.

    It offers the two methods ``fit_one`` needs from ``MLPClassifier``: ``partial_fit``
    (one epoch) and ``predict_proba``. The L2 penalty matches sklearn's:
    ``alpha / 2 * ||W||^2 / batch size``.

    Args:
        hidden: Number of neurons in each hidden layer.
        alpha: L2 penalty strength.
        lr: Adam learning rate.
        batch_size: Mini-batch size.
        ce_mix: Weight of the cross-entropy term in the loss.
        random_state: Seed for weight initialisation and shuffling.
        beta1: Adam decay rate for the first moment.
        beta2: Adam decay rate for the second moment.
        eps: Adam's small constant for numerical stability.
    """

    def __init__(self, hidden, alpha, lr, batch_size, ce_mix, random_state,
                 beta1=0.9, beta2=0.999, eps=1e-8):
        self.hidden, self.alpha, self.lr, self.batch_size = tuple(hidden), alpha, lr, batch_size
        self.ce_mix, self.rng = ce_mix, np.random.default_rng(random_state)
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.params = None

    def _init(self, n_in):
        """Create the weights (Glorot-uniform, as ``MLPClassifier``) and the Adam state."""
        sizes = (n_in, *self.hidden, len(CLASSES))
        self.params = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            self.params += [self.rng.uniform(-limit, limit, (fan_in, fan_out)), np.zeros(fan_out)]
        self.m = [np.zeros_like(p) for p in self.params]   # Adam first moments
        self.v = [np.zeros_like(p) for p in self.params]   # Adam second moments
        self.t = 0                                         # Adam step count

    def _forward(self, X):
        """Run the network.

        Args:
            X: Inputs, shape ``(n, n_in)``.

        Returns:
            A tuple ``(activations, P)``: the input and each hidden layer's output (the
            last entry is the output logits), and the softmax probabilities.
        """
        activations = [X]
        n_layers = len(self.params) // 2
        for i in range(n_layers):
            z = activations[-1] @ self.params[2 * i] + self.params[2 * i + 1]
            is_hidden = i < n_layers - 1
            activations.append(np.maximum(z, 0) if is_hidden else z)
        z = activations[-1] - activations[-1].max(axis=1, keepdims=True)   # for numerical stability
        P = np.exp(z)
        return activations, P / P.sum(axis=1, keepdims=True)

    def _step(self, X, y, w):
        """Do one Adam update on a mini-batch, using backpropagation of ``cost_loss``."""
        activations, P = self._forward(X)
        delta = cost_loss_grad(y, P, w, self.ce_mix)
        grads = [None] * len(self.params)
        for i in reversed(range(len(self.params) // 2)):
            W = self.params[2 * i]
            grads[2 * i] = activations[i].T @ delta + self.alpha * W / len(X)
            grads[2 * i + 1] = delta.sum(axis=0)
            if i:
                delta = (delta @ W.T) * (activations[i] > 0)    # back through the ReLU
        self.t += 1
        lr = self.lr * np.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= lr * m / (np.sqrt(v) + self.eps)

    def partial_fit(self, X, y, sample_weight=None, classes=None):
        """Train for one epoch of shuffled mini-batches.

        Args:
            X: Preprocessed inputs.
            y: Actual classes.
            sample_weight: Optional row weights; batches whose weights sum to 0 are skipped.
            classes: Ignored; accepted for compatibility with ``MLPClassifier``.

        Returns:
            self
        """
        X = np.asarray(X, np.float64)
        if self.params is None:
            self._init(X.shape[1])
        w = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, float)
        order = self.rng.permutation(len(X))
        for start in range(0, len(X), self.batch_size):
            batch = order[start:start + self.batch_size]
            if w[batch].sum() > 0:
                self._step(X[batch], y[batch], w[batch])
        return self

    def predict_proba(self, X):
        """Return the softmax probabilities, shape ``(n, 5)``."""
        return self._forward(np.asarray(X, np.float64))[1]


# --------------------------------------------------------------------------- training
def _make_net(cfg, seed):
    """Create an untrained network for ``cfg.loss``.

    Args:
        cfg: The ``MLPConfig``.
        seed: Random seed.

    Returns:
        An ``MLPClassifier`` for ``"ce"`` or a ``CostMLP`` for ``"cost"``.

    Raises:
        ValueError: If ``cfg.loss`` is neither.
    """
    if cfg.loss == "ce":
        return MLPClassifier(hidden_layer_sizes=cfg.hidden, alpha=cfg.alpha, learning_rate_init=cfg.lr,
                             batch_size=cfg.batch_size, solver="adam", shuffle=True, random_state=seed)
    if cfg.loss == "cost":
        return CostMLP(cfg.hidden, cfg.alpha, cfg.lr, cfg.batch_size, cfg.ce_mix, seed)
    raise ValueError(f"unknown loss {cfg.loss!r} (use 'ce' or 'cost')")


def _objective(cfg):
    """Return the loss function ``f(y, P, w)`` used to track training and stop early.

    Args:
        cfg: The ``MLPConfig``.

    Returns:
        ``cost_loss`` for ``loss="cost"``, otherwise the weighted cross-entropy (log loss).
    """
    if cfg.loss == "cost":
        return lambda y, P, w: cost_loss(y, P, w, cfg.ce_mix)
    return lambda y, P, w: log_loss(y, P, sample_weight=w, labels=CLASSES)


def fit_one(X, y, w, groups, cfg, seed):
    """Train one MLP with early stopping on a hold-out of whole trucks.

    Args:
        X: Preprocessed training inputs.
        y: Actual classes.
        w: Row weights.
        groups: Truck id per row, so a truck is never split between training and hold-out.
        cfg: The ``MLPConfig``.
        seed: Random seed for the hold-out and the network.

    Returns:
        A tuple ``(model, history)``: the network from the best epoch, and the loss
        after every epoch.
    """
    rng = np.random.default_rng(seed)
    trucks = np.unique(groups)
    held = np.isin(groups, rng.choice(trucks, max(1, int(len(trucks) * ES_FRACTION)), replace=False))
    X_fit, y_fit, w_fit = X[~held], y[~held], w[~held]
    X_hold, y_hold, w_hold = X[held], y[held], w[held]

    net, objective = _make_net(cfg, seed), _objective(cfg)
    history, best, best_loss, epochs_without_gain = History(), None, np.inf, 0
    for epoch in range(1, cfg.max_epochs + 1):
        net.partial_fit(X_fit, y_fit, sample_weight=w_fit, classes=CLASSES)
        history.train_loss.append(objective(y_fit, net.predict_proba(X_fit), w_fit))
        loss = objective(y_hold, net.predict_proba(X_hold), w_hold)
        history.val_loss.append(loss)
        if loss < best_loss - 1e-4:
            best, best_loss, epochs_without_gain, history.best_epoch = copy.deepcopy(net), loss, 0, epoch
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= cfg.patience:
                break
    return best, history


def run(name, train, val, test, features, cfg=None, n_seeds=1, censored_weight=1.0, verbose=True):
    """Train a cross-validated MLP on the table's vehicle-grouped folds.

    Same output as ``modeling.run``, so the result works with the same evaluation tools.

    Args:
        name: Model name for the result tables.
        train: Training table.
        val: Validation table.
        test: Test table.
        features: Feature columns to use.
        cfg: The ``MLPConfig``; defaults to ``MLPConfig()``.
        n_seeds: Number of networks per fold to average.
        censored_weight: Weight multiplier for censored rows.
        verbose: Print the best epoch and loss of every network.

    Returns:
        A ``modeling.Result``, with two extra attributes: ``histories`` (one ``History``
        per network) and ``n_inputs`` (number of inputs after preprocessing).
    """
    cfg = cfg or MLPConfig()
    y = train["class_label"].to_numpy()
    w = M.train_weights(train, censored_weight)
    w = w / w.mean()                               # keep the loss on a sensible scale
    folds = train["fold"].to_numpy()
    truck_ids = train[btt.ID_COL].to_numpy()
    T, V, S = (_as_object(d, features) for d in (train, val, test))

    oof = np.zeros((len(train), 5))
    val_proba, test_proba = np.zeros((len(val), 5)), np.zeros((len(test), 5))
    histories, n_iter = [], []
    for k in range(btt.N_FOLDS):
        in_train, in_fold = folds != k, folds == k
        prep = make_preprocessor(train, features).fit(T[in_train])
        X_train, X_fold, X_val, X_test = (prep.transform(Z) for Z in (T[in_train], T[in_fold], V, S))
        for s in range(n_seeds):
            seed = btt.SEED + 1000 * s + k
            net, history = fit_one(X_train, y[in_train], w[in_train], truck_ids[in_train], cfg, seed)
            oof[in_fold] += net.predict_proba(X_fold) / n_seeds
            val_proba += net.predict_proba(X_val) / (btt.N_FOLDS * n_seeds)
            test_proba += net.predict_proba(X_test) / (btt.N_FOLDS * n_seeds)
            histories.append(history)
            n_iter.append(history.best_epoch)
            if verbose:
                print(f"  fold {k} seed {s}: best epoch {history.best_epoch}, "
                      f"val loss {min(history.val_loss):.4f}", flush=True)
    res = M.Result(name, oof, val_proba, test_proba, cost.class_prior(y, w), None, n_iter)
    res.histories = histories
    res.n_inputs = X_train.shape[1]
    return res
