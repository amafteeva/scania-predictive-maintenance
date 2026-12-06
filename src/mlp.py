"""Multilayer perceptron (MLP) for the Component X tables, in the same framework as modeling.py.

Returns a modeling.Result, so evaluate / calibrate / blend / fold_costs / bootstrap_cost work
unchanged and the MLP can be compared with (and blended with) LightGBM.

Why the preprocessing matters for a neural network (trees don't need any of it):
  * counters reach ~1e9 and are very skewed -> signed log1p, then standardise
  * missing values (NaN, inf from divisions) -> median imputation + a missing-indicator column
  * outliers -> clip standardised values to [-5, 5]
  * truck specifications (categorical) -> one-hot
All of it is fitted on the training part of each fold only, so nothing leaks into the scored fold.

Training: Adam, mini-batches, L2 penalty, the table's sample_weight. Two losses (MLPConfig.loss):
  "ce"    weighted cross-entropy (sklearn MLPClassifier). Learns probabilities; the cost rule
          is applied afterwards by cost.decide.
  "cost"  the challenge cost itself (NumPy network, CostMLP). Softmax outputs p are treated as
          a randomised decision, so the loss is the expected cost  sum_k p_k * COST[y, k]
          (divided by COST.max() to sit on the same scale as cross-entropy). This is the
          smooth version of total_cost: it pushes probability mass onto the cheapest class
          for each truck. Pure expected-cost training is non-convex and its gradient vanishes
          once p is confidently wrong, so `ce_mix` * cross-entropy is added as a stabiliser
          (ce_mix=0 is pure cost). The outputs are then decision scores tuned for the
          training class mix, not calibrated probabilities: shift_prior to the validation mix
          is only approximate for them, and M.calibrate re-calibrates P(failure).
Early stopping on ES_FRACTION of the *training* vehicles (grouped by vehicle, like
modeling.run with es="inner"); the epoch with the lowest weighted hold-out loss (the
training objective) is kept.

Requires scikit-learn >= 1.7 (MLPClassifier.partial_fit with sample_weight).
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
    hidden: tuple = (256, 128)        # neurons per hidden layer
    alpha: float = 1e-3               # L2 penalty
    lr: float = 1e-3                  # Adam learning rate
    batch_size: int = 256
    max_epochs: int = 60
    patience: int = 6                 # stop after this many epochs without improvement
    loss: str = "ce"                  # "ce" (cross-entropy) or "cost" (expected challenge cost)
    ce_mix: float = 0.1               # loss="cost" only: weight of the cross-entropy stabiliser

    def label(self):
        out = f"MLP {'-'.join(map(str, self.hidden))}, alpha {self.alpha:g}"
        if self.loss == "cost":
            out += f", cost loss (ce_mix {self.ce_mix:g})"
        return out


@dataclass
class History:
    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    best_epoch: int = 0


# --------------------------------------------------------------------------- preprocessing
def _signed_log1p(x):
    x = np.asarray(x, dtype=np.float64)
    x = np.where(np.isfinite(x), x, np.nan)
    return np.sign(x) * np.log1p(np.abs(x))


def _clip(x):
    return np.clip(x, -5, 5)


def make_preprocessor(train, features):
    cat = [c for c in features if isinstance(train[c].dtype, pd.CategoricalDtype)]
    num = [c for c in features if c not in cat]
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
    return ColumnTransformer([("num", numeric, num), ("cat", categorical, cat)])


def _as_object(df, features):
    """Categoricals as plain objects so the imputer/encoder accept unseen levels and NaN."""
    out = df[features].copy()
    for c in out.columns:
        if isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].astype(object)
    return out


# --------------------------------------------------------------------------- cost loss
COST_SCALE = float(cost.COST.max())


def cost_loss(y, P, w, ce_mix=0.0):
    """Weighted mean of expected cost / COST_SCALE  +  ce_mix * cross-entropy."""
    y = np.asarray(y, int)
    P = np.clip(P, 1e-12, 1.0)
    per = (P * cost.COST[y]).sum(axis=1) / COST_SCALE
    if ce_mix:
        per = per - ce_mix * np.log(P[np.arange(len(y)), y])
    return float(np.average(per, weights=w))


def cost_loss_grad(y, P, w, ce_mix=0.0):
    """Gradient of cost_loss with respect to the softmax logits (n, 5)."""
    y = np.asarray(y, int)
    C = cost.COST[y] / COST_SCALE
    G = P * (C - (P * C).sum(axis=1, keepdims=True))      # d E[cost] / d logits
    if ce_mix:
        G = G + ce_mix * (P - np.eye(5)[y])                # d CE / d logits
    return G * (w / w.sum())[:, None]


class CostMLP:
    """Small NumPy MLP (ReLU hidden layers, softmax output) trained with Adam on cost_loss.
    Same interface as MLPClassifier where fit_one needs it: partial_fit (one epoch) and
    predict_proba. L2 penalty as in sklearn: alpha/2 * ||W||^2 / batch size."""

    def __init__(self, hidden, alpha, lr, batch_size, ce_mix, random_state,
                 beta1=0.9, beta2=0.999, eps=1e-8):
        self.hidden, self.alpha, self.lr, self.batch_size = tuple(hidden), alpha, lr, batch_size
        self.ce_mix, self.rng = ce_mix, np.random.default_rng(random_state)
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.params = None

    def _init(self, n_in):
        sizes = (n_in, *self.hidden, len(CLASSES))
        self.params = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            # Glorot-uniform, as MLPClassifier
            lim = np.sqrt(6.0 / (a + b))
            self.params += [self.rng.uniform(-lim, lim, (a, b)), np.zeros(b)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def _forward(self, X):
        acts = [X]
        n_layers = len(self.params) // 2
        for i in range(n_layers):
            z = acts[-1] @ self.params[2 * i] + self.params[2 * i + 1]
            acts.append(np.maximum(z, 0) if i < n_layers - 1 else z)
        z = acts[-1] - acts[-1].max(axis=1, keepdims=True)
        P = np.exp(z)
        return acts, P / P.sum(axis=1, keepdims=True)

    def _step(self, X, y, w):
        acts, P = self._forward(X)
        delta = cost_loss_grad(y, P, w, self.ce_mix)
        grads = [None] * len(self.params)
        for i in reversed(range(len(self.params) // 2)):
            W = self.params[2 * i]
            grads[2 * i] = acts[i].T @ delta + self.alpha * W / len(X)
            grads[2 * i + 1] = delta.sum(axis=0)
            if i:
                delta = (delta @ W.T) * (acts[i] > 0)
        self.t += 1
        lr = self.lr * np.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            p -= lr * m / (np.sqrt(v) + self.eps)

    def partial_fit(self, X, y, sample_weight=None, classes=None):
        """One epoch of shuffled mini-batches."""
        X = np.asarray(X, np.float64)
        if self.params is None:
            self._init(X.shape[1])
        w = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, float)
        order = self.rng.permutation(len(X))
        for start in range(0, len(X), self.batch_size):
            b = order[start:start + self.batch_size]
            if w[b].sum() > 0:
                self._step(X[b], y[b], w[b])
        return self

    def predict_proba(self, X):
        return self._forward(np.asarray(X, np.float64))[1]


# --------------------------------------------------------------------------- training
def _make_net(cfg, seed):
    if cfg.loss == "ce":
        return MLPClassifier(hidden_layer_sizes=cfg.hidden, alpha=cfg.alpha, learning_rate_init=cfg.lr,
                             batch_size=cfg.batch_size, solver="adam", shuffle=True, random_state=seed)
    if cfg.loss == "cost":
        return CostMLP(cfg.hidden, cfg.alpha, cfg.lr, cfg.batch_size, cfg.ce_mix, seed)
    raise ValueError(f"unknown loss {cfg.loss!r} (use 'ce' or 'cost')")


def _objective(cfg):
    if cfg.loss == "cost":
        return lambda y, P, w: cost_loss(y, P, w, cfg.ce_mix)
    return lambda y, P, w: log_loss(y, P, sample_weight=w, labels=CLASSES)


def fit_one(X, y, w, groups, cfg, seed):
    """Train one MLP (loss per cfg.loss) with early stopping on a vehicle-grouped hold-out
    of (X, y, w). X must already be preprocessed. Returns (best model, History)."""
    rng = np.random.default_rng(seed)
    vehicles = np.unique(groups)
    held = np.isin(groups, rng.choice(vehicles, max(1, int(len(vehicles) * ES_FRACTION)), replace=False))
    Xt, yt, wt = X[~held], y[~held], w[~held]
    Xh, yh, wh = X[held], y[held], w[held]

    net, objective = _make_net(cfg, seed), _objective(cfg)
    hist, best, best_loss, wait = History(), None, np.inf, 0
    for epoch in range(1, cfg.max_epochs + 1):
        net.partial_fit(Xt, yt, sample_weight=wt, classes=CLASSES)
        hist.train_loss.append(objective(yt, net.predict_proba(Xt), wt))
        loss = objective(yh, net.predict_proba(Xh), wh)
        hist.val_loss.append(loss)
        if loss < best_loss - 1e-4:
            best, best_loss, wait, hist.best_epoch = copy.deepcopy(net), loss, 0, epoch
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    return best, hist


def run(name, train, val, test, features, cfg=None, n_seeds=1, censored_weight=1.0, verbose=True):
    """Cross-validated MLP on the table's vehicle-grouped folds. Same output as modeling.run."""
    cfg = cfg or MLPConfig()
    y = train["class_label"].to_numpy()
    w = M.train_weights(train, censored_weight)
    w = w / w.mean()                               # keep the loss on a sensible scale
    folds = train["fold"].to_numpy()
    vid = train[btt.ID_COL].to_numpy()
    T, V, S = (_as_object(d, features) for d in (train, val, test))

    oof = np.zeros((len(train), 5))
    pv, pt = np.zeros((len(val), 5)), np.zeros((len(test), 5))
    histories, n_iter = [], []
    for k in range(btt.N_FOLDS):
        tr, va = folds != k, folds == k
        prep = make_preprocessor(train, features).fit(T[tr])
        Xtr, Xva, Xval, Xtest = (prep.transform(Z) for Z in (T[tr], T[va], V, S))
        for s in range(n_seeds):
            seed = btt.SEED + 1000 * s + k
            net, hist = fit_one(Xtr, y[tr], w[tr], vid[tr], cfg, seed)
            oof[va] += net.predict_proba(Xva) / n_seeds
            pv += net.predict_proba(Xval) / (btt.N_FOLDS * n_seeds)
            pt += net.predict_proba(Xtest) / (btt.N_FOLDS * n_seeds)
            histories.append(hist)
            n_iter.append(hist.best_epoch)
            if verbose:
                print(f"  fold {k} seed {s}: best epoch {hist.best_epoch}, "
                      f"val loss {min(hist.val_loss):.4f}", flush=True)
    res = M.Result(name, oof, pv, pt, cost.class_prior(y, w), None, n_iter)
    res.histories = histories
    res.n_inputs = Xtr.shape[1]
    return res
