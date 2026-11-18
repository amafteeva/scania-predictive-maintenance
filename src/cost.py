"""Challenge cost metric and cost-minimising decisions (IDA 2024, Component X).

The score is total misclassification cost, not accuracy. A missed failure costs 200-500,
a false alarm 7-10, so the right prediction is the class with the lowest *expected* cost
under calibrated probabilities, never the argmax class.
"""
import numpy as np

# COST[actual, predicted], from the challenge PDF
COST = np.array([
    [0,   7,   8,   9,  10],
    [200, 0,   7,   8,   9],
    [300, 200, 0,   7,   8],
    [400, 300, 200, 0,   7],
    [500, 400, 300, 200, 0],
])


def total_cost(y_true, y_pred, sample_weight=None):
    """Challenge score: sum of COST[actual, predicted] (optionally weighted per row)."""
    c = COST[np.asarray(y_true, int), np.asarray(y_pred, int)]
    return float(c.sum() if sample_weight is None else (c * np.asarray(sample_weight)).sum())


def class_prior(y, sample_weight=None, n_classes=5):
    """Class frequencies, optionally weighted."""
    p = np.bincount(np.asarray(y, int), weights=sample_weight, minlength=n_classes)
    return p / p.sum()


def shift_prior(proba, train_prior, target_prior):
    """Re-weight predicted probabilities from the training class mix to the deployment mix
    (Saerens et al. 2002). Train cut-offs contain more failures than validation/test, so
    uncorrected probabilities over-state risk."""
    w = np.asarray(target_prior) / np.asarray(train_prior)
    p = np.asarray(proba) * w
    return p / p.sum(axis=1, keepdims=True)


def decide(proba, cost=COST):
    """Class with the lowest expected cost for each row of (n, 5) probabilities."""
    return (np.asarray(proba) @ cost).argmin(axis=1)
