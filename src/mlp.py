"""Multilayer perceptron (MLP) for the Component X tables, in the same framework as modeling.py.

Returns a modeling.Result, so evaluate / calibrate / blend / fold_costs / bootstrap_cost work
unchanged and the MLP can be compared with (and blended with) LightGBM.

Why the preprocessing matters for a neural network (trees don't need any of it):
  * counters reach ~1e9 and are very skewed -> signed log1p, then standardise
  * missing values (NaN, inf from divisions) -> median imputation + a missing-indicator column
  * outliers -> clip standardised values to [-5, 5]
  * truck specifications (categorical) -> one-hot
All of it is fitted on the training part of each fold only, so nothing leaks into the scored fold.

Training: weighted cross-entropy (the table's sample_weight), Adam, mini-batches, L2 penalty.
Early stopping on ES_FRACTION of the *training* vehicles (grouped by vehicle, like
modeling.run with es="inner"); the epoch with the lowest weighted validation log loss is kept.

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

    def label(self):
        return f"MLP {'-'.join(map(str, self.hidden))}, alpha {self.alpha:g}"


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


# --------------------------------------------------------------------------- training
def fit_one(X, y, w, groups, cfg, seed):
    """Train one MLP with early stopping on a vehicle-grouped hold-out of (X, y, w).
    X must already be preprocessed. Returns (best model, History)."""
    rng = np.random.default_rng(seed)
    vehicles = np.unique(groups)
    held = np.isin(groups, rng.choice(vehicles, max(1, int(len(vehicles) * ES_FRACTION)), replace=False))
    Xt, yt, wt = X[~held], y[~held], w[~held]
    Xh, yh, wh = X[held], y[held], w[held]

    net = MLPClassifier(hidden_layer_sizes=cfg.hidden, alpha=cfg.alpha, learning_rate_init=cfg.lr,
                        batch_size=cfg.batch_size, solver="adam", shuffle=True, random_state=seed)
    hist, best, best_loss, wait = History(), None, np.inf, 0
    for epoch in range(1, cfg.max_epochs + 1):
        net.partial_fit(Xt, yt, sample_weight=wt, classes=CLASSES)
        hist.train_loss.append(log_loss(yt, net.predict_proba(Xt), sample_weight=wt, labels=CLASSES))
        loss = log_loss(yh, net.predict_proba(Xh), sample_weight=wh, labels=CLASSES)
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
