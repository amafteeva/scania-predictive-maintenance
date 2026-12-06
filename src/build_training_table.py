"""Build model-ready tables for the Scania Component X challenge.

Each row is one truck at one cut-off readout. Features only use readouts at or before
that cut-off, the same way validation and test trucks are cut off at a "last" readout.

How validation and test were cut off (found in the data, not stated in the PDF):
    The "last" readout is not picked uniformly at random. Dropping the final 0-12
    readouts of each train truck reproduces the validation cut-off times and readout
    counts (KS ~0.06); a uniform pick does not (KS ~0.31). So the training cut-offs are
    drawn from each truck's last ``MAX_DROPPED + 1`` readouts. Many of them fall inside
    the final 48 time units of trucks that were never repaired. The organisers label
    those class 0 (validation is 97% class 0), so we do the same and flag them in the
    ``censored`` column.

Sensor scales differ between splits (also found in the data):
    In validation and test almost every sensor group equals the train value times a
    constant (e.g. group 272 x0.15 in validation, x0.85 in test), and the factor is the
    same across quantiles, so it is a rescaling, not different trucks.
    ``harmonise_scales`` estimates each group's factor per split and divides it out of
    the raw readouts before the features are built. The factors are saved to
    ``scale_factors.json``.

Run from the project root:
    python3 src/build_training_table.py

Outputs (git-ignored):
    data/processed/{train,validation,test}_table.parquet, feature_columns.json and
    scale_factors.json
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"          # Component X files only; the APS dataset in data/aps is never read here
OUT = DATA / "processed"

ID_COL = "vehicle_id"
NON_FEATURE_COLS = [ID_COL, "class_label", "fold", "censored", "sample_weight",
                    "in_study_repair", "length_of_study_time_step"]

# Class windows from the challenge PDF, in time units before failure: class -> (low, high]
CLASS_WINDOWS = {4: (0, 6), 3: (6, 12), 2: (12, 24), 1: (24, 48)}
HORIZON = 48                  # a readout is class 0 only if there is no failure within this many time units
RECENT_WINDOW = 24            # look-back for the "change" and "recent rate" features
TREND_WINDOWS = (12, 24, 48)  # look-backs for the scale-free trend ratios (recent rate / lifetime rate)
MAX_DROPPED = 12              # validation/test keep the history up to one of the last 0..MAX_DROPPED readouts
N_CUTOFFS = 3                 # cut-offs per truck, drawn without replacement from that tail
N_FOLDS = 5
SEED = 42


# --------------------------------------------------------------------------- loading
def load_readouts(split):
    """Load one split's operational readouts, sorted by truck and time.

    Args:
        split: ``"train"``, ``"validation"`` or ``"test"``.

    Returns:
        DataFrame with one row per readout. Sensor columns are float32 to save memory.

    Raises:
        AssertionError: If a truck has two readouts at the same time step.
    """
    path = DATA / f"{split}_operational_readouts.csv"
    columns = pd.read_csv(path, nrows=0).columns
    dtypes = {c: np.float32 for c in columns if c not in (ID_COL, "time_step")}
    readouts = pd.read_csv(path, dtype=dtypes)
    readouts = readouts.sort_values([ID_COL, "time_step"], kind="stable").reset_index(drop=True)
    assert not readouts.duplicated([ID_COL, "time_step"]).any(), f"{split}: duplicate (vehicle, time_step)"
    return readouts


def sensor_columns(readouts):
    """Return the sensor columns, named like ``"397_6"`` (sensor group _ bin index).

    Args:
        readouts: Readouts DataFrame.

    Returns:
        List of sensor column names, in table order.
    """
    return [c for c in readouts.columns if re.fullmatch(r"\d+_\d+", c)]


def sensor_groups(sensors):
    """Group sensor columns by their prefix (single counters and histograms alike).

    Args:
        sensors: Sensor column names such as ``["167_0", "397_0", "397_1"]``.

    Returns:
        Dict mapping each group prefix to its columns, e.g.
        ``{"167": ["167_0"], "397": ["397_0", "397_1"]}``.
    """
    groups = {}
    for column in sensors:
        groups.setdefault(column.split("_")[0], []).append(column)
    return groups


def histogram_groups(sensors):
    """Like ``sensor_groups``, but only groups with more than one bin (histograms).

    Args:
        sensors: Sensor column names.

    Returns:
        Dict mapping each histogram's prefix to its bin columns.
    """
    return {group: cols for group, cols in sensor_groups(sensors).items() if len(cols) > 1}


# --------------------------------------------------------------------------- labels
def label_train_readouts(readouts, tte):
    """Give every training readout a class label and mark the uncertain (censored) ones.

    Repaired trucks: time to failure = repair time - readout time, binned with
    ``CLASS_WINDOWS``. Readouts more than ``HORIZON`` before the repair are class 0.

    Trucks never repaired during the study are class 0. If the study ends less than
    ``HORIZON`` after the readout, that label is censored: a failure just after the study
    ended is possible. The organisers still label such validation/test readouts 0, so we
    do the same and return a mask, so models can down-weight those rows if it helps.

    Args:
        readouts: Training readouts from ``load_readouts("train")``.
        tte: The time-to-event table (``train_tte.csv``).

    Returns:
        A tuple ``(label, censored)``: ``label`` is a float Series of classes 0-4 aligned
        with ``readouts``; ``censored`` is a boolean array, True where the class-0 label
        is uncertain.

    Raises:
        ValueError: If a readout falls after its truck's study end (a bad join or units).
        AssertionError: If a readout has no tte record or ends up without a label.
    """
    merged = readouts[[ID_COL, "time_step"]].merge(tte, on=ID_COL, how="left", validate="m:1")
    assert merged["length_of_study_time_step"].notna().all(), "readouts without a tte record"

    time_left = merged["length_of_study_time_step"] - merged["time_step"]
    if (time_left < 0).any():
        n_trucks = merged.loc[time_left < 0, ID_COL].nunique()
        raise ValueError(f"{(time_left < 0).sum()} readouts on {n_trucks} vehicles fall after the study end; "
                         "check the join / time units before labelling")

    repaired = merged["in_study_repair"] == 1
    label = pd.Series(np.nan, index=merged.index)
    label[repaired & (time_left > HORIZON)] = 0
    for cls, (low, high) in CLASS_WINDOWS.items():
        label[repaired & (time_left > low) & (time_left <= high)] = cls
    # A readout taken at the repair itself (time_left == 0) is the most urgent class.
    label[repaired & (time_left == 0)] = 4
    label[~repaired] = 0
    censored = (~repaired & (time_left < HORIZON)).to_numpy()
    assert label.notna().all()
    return label, censored


def choose_train_cutoffs(readouts, rng):
    """Pick the training cut-off readouts, the same way validation/test were cut off.

    For each truck, ``N_CUTOFFS`` readouts are drawn without replacement from its last
    ``MAX_DROPPED + 1`` readouts.

    Args:
        readouts: Readouts sorted by truck and time.
        rng: ``numpy.random.Generator`` used for the draw.

    Returns:
        Sorted array of row positions in ``readouts`` to use as cut-offs.
    """
    readouts_from_end = readouts.groupby(ID_COL, sort=False).cumcount(ascending=False).to_numpy()
    candidates = pd.DataFrame({ID_COL: readouts[ID_COL].to_numpy(), "row": np.arange(len(readouts))})
    candidates = candidates[readouts_from_end <= MAX_DROPPED]
    # Shuffle within each truck by sorting on a random key, then take the first few.
    candidates = candidates.assign(r=rng.random(len(candidates))).sort_values([ID_COL, "r"])
    return np.sort(candidates.groupby(ID_COL).head(N_CUTOFFS)["row"].to_numpy())


# --------------------------------------------------------------------------- features
def _value_before(filled, cut, sensors, window):
    """Look up each truck's sensor values ``window`` time units before its cut-off.

    Uses the latest readout of the same truck at or before ``cut-off time - window``.

    Args:
        filled: All readouts, forward-filled within each truck.
        cut: The cut-off rows of ``filled``.
        sensors: Sensor columns to look up.
        window: How far back to look, in time units.

    Returns:
        A tuple ``(values, elapsed)``: ``values`` has shape ``(len(cut), len(sensors))``;
        ``elapsed`` is the time between that earlier readout and the cut-off (NaN when
        there is no earlier readout).
    """
    cut_time = cut["time_step"].to_numpy()
    left = cut[[ID_COL, "time_step"]].assign(lookup=cut_time - window, _i=np.arange(len(cut)))
    right = filled[[ID_COL, "time_step"] + sensors].rename(
        columns={"time_step": "lookup", **{c: f"prev__{c}" for c in sensors}})
    right = right.assign(prev_time=right["lookup"])
    earlier = pd.merge_asof(left.sort_values("lookup"), right.sort_values("lookup"),
                            on="lookup", by=ID_COL, direction="backward", allow_exact_matches=True)
    earlier = earlier.sort_values("_i").reset_index(drop=True)
    elapsed = (cut_time - earlier["prev_time"].to_numpy()).astype(np.float32)
    elapsed[elapsed <= 0] = np.nan
    return earlier[[f"prev__{c}" for c in sensors]].to_numpy(np.float32), elapsed


def _histogram_shares(values, hists, positions, prefix, positive_only=False):
    """Each histogram bin's share of its histogram's total.

    Args:
        values: Sensor values, shape ``(n, n_sensors)``.
        hists: Histogram groups from ``histogram_groups``.
        positions: Sensor column name -> column index in ``values``.
        prefix: Prefix for the output feature names.
        positive_only: If True, a total that is not positive gives NaN; otherwise only a
            total of exactly zero does.

    Returns:
        Dict of feature name -> array of shares.
    """
    shares = {}
    for cols in hists.values():
        block = values[:, [positions[c] for c in cols]]
        total = block.sum(axis=1, keepdims=True)
        if positive_only:
            total[~(total > 0)] = np.nan
        else:
            total[total == 0] = np.nan
        for column, share in zip(cols, (block / total).T):
            shares[f"{prefix}__{column}"] = share
    return shares


def build_features(readouts, cutoff_rows, specs, spec_categories):
    """Build the feature table for the given cut-off readouts.

    Only readouts at or before each cut-off are used, so nothing from the future leaks in.
    Feature families (sensor columns are cumulative counters):

    * ``last__``: the value at the cut-off.
    * ``rate__``: lifetime rate, value / truck age.
    * ``change__`` and ``recent_rate__``: increase over the last ``RECENT_WINDOW``, and
      that increase per time unit.
    * ``share__`` and ``recent_share__``: each histogram bin's share of its histogram,
      over the truck's lifetime and over the last ``RECENT_WINDOW``.
    * ``trend__``, ``group_trend{w}__`` and ``group_accel__``: recent rate / lifetime
      rate, which does not depend on sensor scale.
    * The truck's specification columns, as categoricals.

    Args:
        readouts: Readouts sorted by truck and time.
        cutoff_rows: Row positions in ``readouts`` to build features for.
        specs: The split's specifications table.
        spec_categories: Specification column -> categories seen in train. Levels not
            seen in train become NaN.

    Returns:
        DataFrame with ``vehicle_id`` followed by the features, one row per cut-off.
    """
    sensors = sensor_columns(readouts)
    hists = histogram_groups(sensors)
    positions = {c: i for i, c in enumerate(sensors)}

    # Counters are cumulative, so carry the last observed value forward within a truck.
    by_truck = readouts.groupby(ID_COL, sort=False)
    filled = pd.concat([readouts[[ID_COL, "time_step"]], by_truck[sensors].ffill(),
                        by_truck.cumcount().add(1).rename("n_readouts")], axis=1).copy()

    cut = filled.iloc[cutoff_rows].reset_index(drop=True)
    cut_time = cut["time_step"].to_numpy()

    age = cut_time.astype(np.float32).copy()
    age[age <= 0] = np.nan
    last = cut[sensors].to_numpy(np.float32)
    lookback = {w: _value_before(filled, cut, sensors, w) for w in TREND_WINDOWS}

    # Increase since the latest readout at or before (cut-off - RECENT_WINDOW), same truck only.
    previous, elapsed = lookback[RECENT_WINDOW]
    change = last - previous

    feats = pd.DataFrame({
        "cutoff_time": cut_time,  # float64, so it matches the raw time_step exactly
        "n_readouts": cut["n_readouts"].to_numpy(np.float32),
        "recent_dt": elapsed,
    })
    feats = pd.concat([
        feats,
        pd.DataFrame(last, columns=[f"last__{c}" for c in sensors]),
        pd.DataFrame(last / age[:, None], columns=[f"rate__{c}" for c in sensors]),
        pd.DataFrame(change, columns=[f"change__{c}" for c in sensors]),
        pd.DataFrame(change / elapsed[:, None], columns=[f"recent_rate__{c}" for c in sensors]),
    ], axis=1)

    # Histogram shape at the cut-off, and over the last RECENT_WINDOW. Lifetime shares
    # barely move late in a truck's life; recent shares show how it is used now.
    shares = _histogram_shares(last, hists, positions, "share")
    shares |= _histogram_shares(change, hists, positions, "recent_share", positive_only=True)
    feats = pd.concat([feats, pd.DataFrame(shares)], axis=1)

    # Trends: recent rate / lifetime rate. They compare a sensor with itself, so they don't
    # depend on sensor scale. Per sensor for RECENT_WINDOW; per group total for every
    # window, plus the short-vs-long "acceleration".
    with np.errstate(divide="ignore", invalid="ignore"):
        lifetime_rate = last / age[:, None]
        recent_rate = change / elapsed[:, None]
        trends = {f"trend__{c}": v for c, v in zip(sensors, (recent_rate / lifetime_rate).T)}
        for group, cols in sensor_groups(sensors).items():
            idx = [positions[c] for c in cols]
            group_last = last[:, idx].sum(axis=1)
            group_lifetime_rate = group_last / age
            group_recent_rate = {}
            for window, (earlier, dt) in lookback.items():
                group_recent_rate[window] = (group_last - earlier[:, idx].sum(axis=1)) / dt
                trends[f"group_trend{window}__{group}"] = group_recent_rate[window] / group_lifetime_rate
            trends[f"group_accel__{group}"] = (group_recent_rate[min(TREND_WINDOWS)]
                                               / group_recent_rate[max(TREND_WINDOWS)])
    trends = pd.DataFrame(trends).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    feats = pd.concat([feats, trends], axis=1)

    table = pd.concat([cut[[ID_COL]], feats], axis=1)
    table = table.merge(specs, on=ID_COL, how="left", validate="m:1")
    for column, categories in spec_categories.items():
        known = table[column].where(table[column].isin(categories))   # levels unseen in train -> NaN
        table[column] = pd.Categorical(known, categories=categories)
    return table


def feature_columns(table):
    """Return the model inputs: every column except ids, labels, weights and folds.

    Args:
        table: A table from this module.

    Returns:
        List of feature column names.
    """
    return [c for c in table.columns if c not in NON_FEATURE_COLS]


# --------------------------------------------------------------------------- tables
def build_train(spec_categories, rng):
    """Build the training table: ``N_CUTOFFS`` labelled cut-offs per truck, with folds.

    Adds ``class_label``, ``censored``, ``sample_weight`` (each truck counts once in
    total, as in validation/test) and ``fold`` (vehicle-grouped, stratified by whether
    the truck was ever repaired).

    Args:
        spec_categories: Specification column -> categories seen in train.
        rng: ``numpy.random.Generator`` used to choose the cut-offs.

    Returns:
        The training table.
    """
    readouts = load_readouts("train")
    tte = pd.read_csv(DATA / "train_tte.csv")
    specs = pd.read_csv(DATA / "train_specifications.csv")

    label, censored = label_train_readouts(readouts, tte)
    print(f"train readouts: {len(readouts):,}  censored class-0 labels (< {HORIZON} follow-up): "
          f"{censored.sum():,}")
    print("readout-level labels:", label.value_counts().sort_index().to_dict())

    rows = choose_train_cutoffs(readouts, rng)
    table = build_features(readouts, rows, specs, spec_categories)
    table.insert(1, "class_label", label.iloc[rows].astype(int).to_numpy())
    table.insert(2, "censored", censored[rows])
    # Each truck counts once in total, as in validation/test (one cut-off per truck).
    table.insert(3, "sample_weight", 1.0 / table.groupby(ID_COL)[ID_COL].transform("size"))

    # Vehicle-grouped folds, stratified by whether the truck was ever repaired.
    repaired = table[[ID_COL]].merge(tte, on=ID_COL, how="left")["in_study_repair"]
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    table.insert(4, "fold", -1)
    for k, (_, idx) in enumerate(splitter.split(table, repaired, groups=table[ID_COL])):
        table.loc[idx, "fold"] = k
    assert table.groupby(ID_COL)["fold"].nunique().max() == 1, "a vehicle spans several folds"
    return table


def group_rate_totals(table, sensors):
    """Sum each sensor group's lifetime rates per row.

    Args:
        table: Feature table with ``rate__`` columns.
        sensors: Sensor column names.

    Returns:
        DataFrame with one column per sensor group.
    """
    return pd.DataFrame({group: table[[f"rate__{c}" for c in cols]].sum(axis=1, min_count=1)
                         for group, cols in sensor_groups(sensors).items()})


def harmonise_scales(readouts, table, train_table):
    """Divide each sensor group in ``readouts`` by its scale factor relative to train.

    The factor is the median, over the 25/50/75/90th percentiles, of the ratio between
    this split's and train's group-total lifetime rate at the cut-off. Train cut-offs are
    sampled like validation/test ones, so the two distributions are comparable, and the
    ratio is flat across percentiles (a pure rescaling).

    Args:
        readouts: This split's readouts. Modified in place.
        table: Features built from the unscaled ``readouts``.
        train_table: The training table to compare against.

    Returns:
        Dict of sensor group -> factor that was divided out (1.0 if it can't be estimated).
    """
    sensors = sensor_columns(readouts)
    ours, reference = group_rate_totals(table, sensors), group_rate_totals(train_table, sensors)
    factors = {}
    for group, cols in sensor_groups(sensors).items():
        quantiles = [(ours[group].quantile(q), reference[group].quantile(q)) for q in (0.25, 0.5, 0.75, 0.9)]
        ratios = [a / b for a, b in quantiles if b > 0 and a > 0]
        factors[group] = float(np.median(ratios)) if ratios else 1.0
        readouts[cols] = readouts[cols] / np.float32(factors[group])
    return factors


def build_eval(split, spec_categories, train_table=None, factors_out=None):
    """Build the validation or test table: one row per truck at its official last readout.

    Args:
        split: ``"validation"`` or ``"test"``.
        spec_categories: Specification column -> categories seen in train.
        train_table: If given, sensor scales are matched to train with
            ``harmonise_scales`` before the final features are built.
        factors_out: Optional dict; the scale factors are stored in it under ``split``.

    Returns:
        The table, with ``class_label`` when the split's labels file exists.
    """
    readouts = load_readouts(split)
    specs = pd.read_csv(DATA / f"{split}_specifications.csv")
    last_rows = readouts.groupby(ID_COL).tail(1).index.to_numpy()   # the official cut-off
    table = build_features(readouts, last_rows, specs, spec_categories)
    if train_table is not None:
        factors = harmonise_scales(readouts, table, train_table)
        if factors_out is not None:
            factors_out[split] = factors
        table = build_features(readouts, last_rows, specs, spec_categories)
    labels_path = DATA / f"{split}_labels.csv"
    if labels_path.exists():
        labels = pd.read_csv(labels_path)
        table = table.merge(labels, on=ID_COL, how="left", validate="1:1")
        table.insert(1, "class_label", table.pop("class_label"))
    return table


def main():
    """Build and save the train, validation and test tables, with sanity checks."""
    rng = np.random.default_rng(SEED)
    train_specs = pd.read_csv(DATA / "train_specifications.csv")
    spec_categories = {c: sorted(train_specs[c].dropna().unique()) for c in train_specs.columns if c != ID_COL}

    OUT.mkdir(parents=True, exist_ok=True)
    tables = {"train": build_train(spec_categories, rng)}
    factors = {}
    for split in ("validation", "test"):
        tables[split] = build_eval(split, spec_categories, tables["train"], factors)
    (OUT / "scale_factors.json").write_text(json.dumps(factors, indent=1))
    print("sensor scale factors vs train (divided out):")
    print(pd.DataFrame(factors).round(3).T.to_string())

    ids = {split: set(table[ID_COL]) for split, table in tables.items()}
    assert not (ids["train"] & ids["validation"]) and not (ids["train"] & ids["test"]) \
        and not (ids["validation"] & ids["test"]), "vehicle appears in more than one split"

    feats = feature_columns(tables["train"])
    assert ID_COL not in feats
    for split, table in tables.items():
        assert feature_columns(table) == feats, f"{split}: feature columns differ from train"
        table.to_parquet(OUT / f"{split}_table.parquet", index=False)
        message = f"{split}: {table.shape[0]:,} rows, {table[ID_COL].nunique():,} vehicles"
        if "class_label" in table:
            message += f", classes {table['class_label'].value_counts().sort_index().to_dict()}"
        print(message)
    (OUT / "feature_columns.json").write_text(json.dumps(feats, indent=1))
    print(f"{len(feats)} feature columns -> {OUT}")


if __name__ == "__main__":
    main()
