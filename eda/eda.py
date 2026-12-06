"""Basic exploratory data analysis of the Scania Component X dataset.

Prints summaries of the specifications, targets and operational readouts of every split.
Findings are written up in eda/EDA_results.md.

Run from the project root:
    python3 eda/eda.py > eda/eda_output.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent.parent / "data"
SPLITS = ["train", "validation", "test"]


def section(title):
    """Print a section heading framed by lines of ``=``."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_readouts(split):
    """Load one split's operational readouts with float32 sensor columns.

    Args:
        split: ``"train"``, ``"validation"`` or ``"test"``.

    Returns:
        DataFrame with one row per readout, in file order.
    """
    path = DATA / f"{split}_operational_readouts.csv"
    cols = pd.read_csv(path, nrows=0).columns
    dtypes = {c: np.float32 for c in cols if c not in ("vehicle_id", "time_step")}
    return pd.read_csv(path, dtype=dtypes)


def eda_specifications():
    """Print the size and missing values of each split's specifications, and train's top levels."""
    section("SPECIFICATIONS")
    for split in SPLITS:
        df = pd.read_csv(DATA / f"{split}_specifications.csv")
        print(f"\n{split}: {df.shape}, unique vehicles={df.vehicle_id.nunique()}, "
              f"missing={df.isna().sum().sum()}")
        if split == "train":
            for col in df.columns.drop("vehicle_id"):
                counts = df[col].value_counts()
                print(f"  {col}: {len(counts)} levels | top: "
                      + ", ".join(f"{k}={v}" for k, v in counts.head(4).items()))


def eda_targets():
    """Print the repair rate and study length in train, and the class mix of validation and test."""
    section("TARGETS")
    tte = pd.read_csv(DATA / "train_tte.csv")
    print(f"train_tte: {tte.shape}")
    print(tte.in_study_repair.value_counts().rename("in_study_repair").to_string())
    print(f"repair rate: {tte.in_study_repair.mean():.2%}")
    print("\nlength_of_study_time_step by repair status:")
    print(tte.groupby("in_study_repair").length_of_study_time_step.describe().round(1).to_string())

    for split in ["validation", "test"]:
        labels = pd.read_csv(DATA / f"{split}_labels.csv")
        print(f"\n{split}_labels: {labels.shape}")
        dist = labels.class_label.value_counts().sort_index()
        print(pd.DataFrame({"count": dist, "pct": (dist / len(labels) * 100).round(2)}).to_string())


def eda_readouts(split, tte=None):
    """Print summaries of one split's readouts: shape, sensor groups, missing values and more.

    Also checks that the counters never decrease within a truck (they are cumulative).

    Args:
        split: ``"train"``, ``"validation"`` or ``"test"``.
        tte: Optional time-to-event table. If given, the sensors whose last value
            correlates most with ``in_study_repair`` are listed too.

    Returns:
        The readouts, sorted by truck and time.
    """
    section(f"OPERATIONAL READOUTS: {split}")
    df = load_readouts(split)
    features = df.columns.drop(["vehicle_id", "time_step"])
    print(f"shape: {df.shape}, memory: {df.memory_usage().sum() / 1e9:.2f} GB")
    print(f"vehicles: {df.vehicle_id.nunique()}, features: {len(features)}")

    groups = features.str.split("_").str[0]
    sizes = groups.value_counts()
    print(f"sensor groups: {len(sizes)} "
          f"({(sizes == 1).sum()} single counters, {(sizes > 1).sum()} histograms)")
    print("histogram bin counts: " + ", ".join(f"{g}={n}" for g, n in sizes[sizes > 1].items()))

    per_vehicle = df.groupby("vehicle_id").size()
    print("\nreadouts per vehicle:")
    print(per_vehicle.describe().round(1).to_string())
    print(f"\ntime_step range: {df.time_step.min():.1f} to {df.time_step.max():.1f}")

    missing = df[features].isna().mean().sort_values(ascending=False)
    print(f"\noverall missing rate: {df[features].isna().values.mean():.2%}")
    print(f"rows with any missing: {df[features].isna().any(axis=1).mean():.2%}")
    print("top 10 features by missing rate:")
    print((missing.head(10) * 100).round(2).to_string())

    stats = df[features].describe().T
    print("\nfeature summary (first 10):")
    print(stats.head(10).round(1).to_string())
    print(f"\nconstant features: {(stats['std'] == 0).sum()}")
    print(f"features with negative values: {(stats['min'] < 0).sum()}")

    # Counters are cumulative, so they should be non-decreasing within a vehicle.
    df = df.sort_values(["vehicle_id", "time_step"])
    diffs = df.groupby("vehicle_id")[list(features)].diff()
    print(f"share of negative step-to-step diffs (non-cumulative behaviour): "
          f"{(diffs < 0).values.sum() / diffs.notna().values.sum():.4%}")

    if tte is not None:
        last = df.groupby("vehicle_id").last()[features]
        last = last.join(tte.set_index("vehicle_id").in_study_repair)
        corr = last[features].corrwith(last.in_study_repair).abs().sort_values(ascending=False)
        print("\ntop 10 features (last readout) by |corr| with in_study_repair:")
        print(corr.head(10).round(3).to_string())
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    eda_specifications()
    eda_targets()
    tte = pd.read_csv(DATA / "train_tte.csv")
    eda_readouts("train", tte)
    for split in ["validation", "test"]:
        eda_readouts(split)
