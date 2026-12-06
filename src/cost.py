"""Challenge cost metric and cost-minimising decisions (IDA 2024, Component X).

The challenge is scored by total misclassification cost, not accuracy. Missing a failure
costs 200-500, while a false alarm costs only 7-10. So the best prediction for a truck is
the class with the lowest *expected* cost under calibrated probabilities, which is often
not the most likely class.

Typical use:

    prior = class_prior(val["class_label"])
    proba = shift_prior(model_proba, train_prior, prior)
    pred = decide(proba)
    score = total_cost(val["class_label"], pred)
"""
import numpy as np

# COST[actual, predicted], copied from the challenge PDF.
# Row 0: false alarms (an unnecessary workshop check).
# Rows 1-4: missed or late warnings (risk of a breakdown on the road).
COST = np.array([
    [0,   7,   8,   9,  10],
    [200, 0,   7,   8,   9],
    [300, 200, 0,   7,   8],
    [400, 300, 200, 0,   7],
    [500, 400, 300, 200, 0],
])


def total_cost(y_true, y_pred, sample_weight=None):
    """Compute the challenge score: the summed cost of every prediction.

    Args:
        y_true: Actual classes (0-4), one per truck or row.
        y_pred: Predicted classes (0-4), same length as ``y_true``.
        sample_weight: Optional weight per row. When given, each row's cost is
            multiplied by its weight before summing.

    Returns:
        The total cost as a float. Lower is better.
    """
    costs = COST[np.asarray(y_true, int), np.asarray(y_pred, int)]
    if sample_weight is None:
        return float(costs.sum())
    return float((costs * np.asarray(sample_weight)).sum())


def class_prior(y, sample_weight=None, n_classes=5):
    """Compute how often each class occurs.

    Args:
        y: Class labels (0 to ``n_classes - 1``).
        sample_weight: Optional weight per row, so weighted rows count more or less.
        n_classes: Number of classes. Classes that never occur get a share of 0.

    Returns:
        Array of shape ``(n_classes,)`` with each class's share; sums to 1.
    """
    counts = np.bincount(np.asarray(y, int), weights=sample_weight, minlength=n_classes)
    return counts / counts.sum()


def shift_prior(proba, train_prior, target_prior):
    """Adjust predicted probabilities to a different class mix (Saerens et al., 2002).

    The training cut-offs contain more failures than validation and test do, so a model
    trained on them overstates the risk. Each class probability is multiplied by
    ``target_prior / train_prior`` and every row is then rescaled to sum to 1.

    Args:
        proba: Predicted probabilities, shape ``(n, 5)``, calibrated to ``train_prior``.
        train_prior: Class mix the model was trained on, shape ``(5,)``.
        target_prior: Class mix of the data being predicted, shape ``(5,)``.

    Returns:
        Adjusted probabilities, shape ``(n, 5)``; each row sums to 1.
    """
    ratio = np.asarray(target_prior) / np.asarray(train_prior)
    shifted = np.asarray(proba) * ratio
    return shifted / shifted.sum(axis=1, keepdims=True)


def decide(proba, cost=COST):
    """Pick the class with the lowest expected cost for each row.

    The expected cost of predicting class ``k`` is ``sum_j P(actual = j) * cost[j, k]``.
    Because missed failures are so expensive, a truck is flagged even when its failure
    probability is only a few percent.

    Args:
        proba: Class probabilities, shape ``(n, 5)``.
        cost: Cost matrix indexed ``[actual, predicted]``. Defaults to the challenge's.

    Returns:
        Integer array of shape ``(n,)`` with the cheapest class per row.
    """
    expected_cost = np.asarray(proba) @ cost
    return expected_cost.argmin(axis=1)
