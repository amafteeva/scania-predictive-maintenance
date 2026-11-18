"""Build model-ready tables for the Scania Component X challenge.

One row = one vehicle at one cut-off readout. Features use only readouts at or
before that cut-off, mirroring validation/test where the history is truncated at
a randomly chosen "last" readout.

How validation/test were truncated (checked against the data, not stated in the PDF):
the "last" readout is NOT a uniformly random readout. Dropping the final 0..12 readouts
of each train vehicle reproduces the validation cut-off times and readout counts
(KS ~0.06), a uniform pick does not (KS ~0.31). So train cut-offs are drawn from each
vehicle's last MAX_DROPPED + 1 readouts. Those cut-offs mostly fall inside the final
48 time units of unrepaired trucks, which the organisers label class 0 (validation is
97% class 0), so censored readouts are labelled 0 as well and flagged in `censored`.

Sensor scales differ between splits (also checked against the data): in validation and
test almost every sensor group is the train value times a constant (e.g. group 272 x0.15 in
validation, x0.85 in test), flat across quantiles, so it is a rescaling, not different trucks.
`harmonise_scales` estimates each group's factor per split and divides it out of the raw
readouts before the features are built; the factors are saved to scale_factors.json.

Run from the project root:  python3 src/build_training_table.py
Outputs (git-ignored):       data/processed/{train,validation,test}_table.parquet
"""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"          # Component X files only; the APS dataset lives in data/aps and is never read here
OUT = DATA / "processed"

ID_COL = "vehicle_id"
NON_FEATURE_COLS = [ID_COL, "class_label", "fold", "censored", "sample_weight",
                    "in_study_repair", "length_of_study_time_step"]

# Class windows from the challenge PDF (time units before failure): class -> (low, high]
CLASS_WINDOWS = {4: (0, 6), 3: (6, 12), 2: (12, 24), 1: (24, 48)}
HORIZON = 48                  # a readout is class 0 only if no failure within this many time units
RECENT_WINDOW = 24            # look-back for "change" and "recent rate" features
TREND_WINDOWS = (12, 24, 48)  # look-backs for scale-free trend ratios (recent rate / lifetime rate)
MAX_DROPPED = 12              # validation/test keep the history up to the last 0..MAX_DROPPED readouts
N_CUTOFFS = 3                 # cut-offs per vehicle, drawn without replacement from that tail
N_FOLDS = 5
SEED = 42


# --------------------------------------------------------------------------- loading
def load_readouts(split):
    path = DATA / f"{split}_operational_readouts.csv"
    cols = pd.read_csv(path, nrows=0).columns
    dtypes = {c: np.float32 for c in cols if c not in (ID_COL, "time_step")}
    df = pd.read_csv(path, dtype=dtypes)
    df = df.sort_values([ID_COL, "time_step"], kind="stable").reset_index(drop=True)
    assert not df.duplicated([ID_COL, "time_step"]).any(), f"{split}: duplicate (vehicle, time_step)"
    return df


def sensor_columns(readouts):
    return [c for c in readouts.columns if re.fullmatch(r"\d+_\d+", c)]


def sensor_groups(sensors):
    """All sensor groups (single counters and histograms): prefix -> columns."""
    groups = {}
    for c in sensors:
        groups.setdefault(c.split("_")[0], []).append(c)
    return groups


def histogram_groups(sensors):
    groups = {}
    for c in sensors:
        groups.setdefault(c.split("_")[0], []).append(c)
    return {g: cols for g, cols in groups.items() if len(cols) > 1}


# --------------------------------------------------------------------------- labels
def label_train_readouts(readouts, tte):
    """Class label per training readout, plus a mask of censored labels.

    Repaired vehicles: time-to-failure = repair time - readout time, binned by CLASS_WINDOWS;
    more than HORIZON before the repair -> class 0.
    Unrepaired vehicles: no repair seen during the study -> class 0. When the study ends less
    than HORIZON after the readout this is censored (a failure just after the study end is
    possible); the organisers still label such validation/test readouts 0, so we do the same
    and return the mask so models can down-weight those rows if it helps.
    """
    m = readouts[[ID_COL, "time_step"]].merge(tte, on=ID_COL, how="left", validate="m:1")
    assert m["length_of_study_time_step"].notna().all(), "readouts without a tte record"

    gap = m["length_of_study_time_step"] - m["time_step"]
    if (gap < 0).any():
        bad = m.loc[gap < 0, ID_COL].nunique()
        raise ValueError(f"{(gap < 0).sum()} readouts on {bad} vehicles fall after the study end; "
                         "check the join / time units before labelling")

    repaired = m["in_study_repair"] == 1
    label = pd.Series(np.nan, index=m.index)
    label[repaired & (gap > HORIZON)] = 0
    for cls, (lo, hi) in CLASS_WINDOWS.items():
        label[repaired & (gap > lo) & (gap <= hi)] = cls
    # gap == 0 on a repaired vehicle: readout at the repair itself -> most urgent class
    label[repaired & (gap == 0)] = 4
    label[~repaired] = 0
    censored = (~repaired & (gap < HORIZON)).to_numpy()
    assert label.notna().all()
    return label, censored


def choose_train_cutoffs(readouts, rng):
    """N_CUTOFFS cut-off readouts per vehicle, drawn without replacement from its last
    MAX_DROPPED + 1 readouts, the same tail validation/test cut-offs come from."""
    from_end = readouts.groupby(ID_COL, sort=False).cumcount(ascending=False).to_numpy()
    cand = pd.DataFrame({ID_COL: readouts[ID_COL].to_numpy(), "row": np.arange(len(readouts))})
    cand = cand[from_end <= MAX_DROPPED]
    cand = cand.assign(r=rng.random(len(cand))).sort_values([ID_COL, "r"])
    return np.sort(cand.groupby(ID_COL).head(N_CUTOFFS)["row"].to_numpy())


# --------------------------------------------------------------------------- features
def _value_before(filled, cut, sensors, window):
    """Sensor values at each cut-off vehicle's latest readout at or before (cut-off - window),
    and the time elapsed since it (NaN if there is none)."""
    t = cut["time_step"].to_numpy()
    left = cut[[ID_COL, "time_step"]].assign(lookup=t - window, _i=np.arange(len(cut)))
    right = filled[[ID_COL, "time_step"] + sensors].rename(
        columns={"time_step": "lookup", **{c: f"prev__{c}" for c in sensors}})
    right = right.assign(prev_time=right["lookup"])
    prev = pd.merge_asof(left.sort_values("lookup"), right.sort_values("lookup"),
                         on="lookup", by=ID_COL, direction="backward", allow_exact_matches=True)
    prev = prev.sort_values("_i").reset_index(drop=True)
    dt = (t - prev["prev_time"].to_numpy()).astype(np.float32)
    dt[dt <= 0] = np.nan
    return prev[[f"prev__{c}" for c in sensors]].to_numpy(np.float32), dt


def build_features(readouts, cutoff_rows, specs, spec_categories):
    """Features for the given cut-off rows, using only readouts at or before each cut-off."""
    sensors = sensor_columns(readouts)
    hists = histogram_groups(sensors)

    # Counters are cumulative: carry the last observed value forward within a vehicle.
    grouped = readouts.groupby(ID_COL, sort=False)
    filled = pd.concat([readouts[[ID_COL, "time_step"]], grouped[sensors].ffill(),
                        grouped.cumcount().add(1).rename("n_readouts")], axis=1).copy()

    cut = filled.iloc[cutoff_rows].reset_index(drop=True)
    t = cut["time_step"].to_numpy()

    age = t.astype(np.float32).copy()
    age[age <= 0] = np.nan
    last = cut[sensors].to_numpy(np.float32)
    lookback = {w: _value_before(filled, cut, sensors, w) for w in TREND_WINDOWS}

    # Value at the latest readout at or before (cut-off - RECENT_WINDOW), same vehicle only.
    prev, dt = lookback[RECENT_WINDOW]
    change = last - prev

    blocks = {
        "cutoff_time": t,  # float64, so it matches raw time_step exactly
        "n_readouts": cut["n_readouts"].to_numpy(np.float32),
        "recent_dt": dt,
    }
    feats = pd.DataFrame(blocks)
    feats = pd.concat([
        feats,
        pd.DataFrame(last, columns=[f"last__{c}" for c in sensors]),
        pd.DataFrame(last / age[:, None], columns=[f"rate__{c}" for c in sensors]),
        pd.DataFrame(change, columns=[f"change__{c}" for c in sensors]),
        pd.DataFrame(change / dt[:, None], columns=[f"recent_rate__{c}" for c in sensors]),
    ], axis=1)

    # Histogram shape at the cut-off: each bin's share of its histogram's total.
    shares = {}
    for g, cols in hists.items():
        block = cut[cols].to_numpy(np.float32)
        total = block.sum(axis=1, keepdims=True)
        total[total == 0] = np.nan
        for c, s in zip(cols, (block / total).T):
            shares[f"share__{c}"] = s
    # Recent histogram shape: each bin's share of the histogram's increase over the last
    # RECENT_WINDOW. Cumulative shares barely move late in life; recent ones show current usage.
    pos = {c: i for i, c in enumerate(sensors)}
    for g, cols in hists.items():
        block = change[:, [pos[c] for c in cols]]
        total = block.sum(axis=1, keepdims=True)
        total[~(total > 0)] = np.nan
        for c, s in zip(cols, (block / total).T):
            shares[f"recent_share__{c}"] = s
    feats = pd.concat([feats, pd.DataFrame(shares)], axis=1)

    # Trends: recent rate / lifetime rate. Ratios of one sensor's own values, so they don't
    # depend on sensor scale. Per sensor for RECENT_WINDOW; per group total for every window,
    # plus the short-vs-long acceleration.
    with np.errstate(divide="ignore", invalid="ignore"):
        lifetime = last / age[:, None]
        trends = {f"trend__{c}": v for c, v in zip(sensors, ((change / dt[:, None]) / lifetime).T)}
        pos = {c: i for i, c in enumerate(sensors)}
        for g, cols in sensor_groups(sensors).items():
            idx = [pos[c] for c in cols]
            g_last = last[:, idx].sum(axis=1)
            g_life = g_last / age
            g_recent = {}
            for w, (p, d) in lookback.items():
                g_recent[w] = (g_last - p[:, idx].sum(axis=1)) / d
                trends[f"group_trend{w}__{g}"] = g_recent[w] / g_life
            trends[f"group_accel__{g}"] = g_recent[min(TREND_WINDOWS)] / g_recent[max(TREND_WINDOWS)]
    trends = pd.DataFrame(trends).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    feats = pd.concat([feats, trends], axis=1)

    out = pd.concat([cut[[ID_COL]], feats], axis=1)
    out = out.merge(specs, on=ID_COL, how="left", validate="m:1")
    for col, cats in spec_categories.items():
        seen = out[col].where(out[col].isin(cats))           # levels unseen in train -> NaN
        out[col] = pd.Categorical(seen, categories=cats)
    return out


def feature_columns(table):
    """Model inputs: everything except identifiers, labels and fold assignments."""
    return [c for c in table.columns if c not in NON_FEATURE_COLS]


# --------------------------------------------------------------------------- main
def build_train(spec_categories, rng):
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
    # Each vehicle counts once in total, as in validation/test (one cut-off per vehicle).
    table.insert(3, "sample_weight", 1.0 / table.groupby(ID_COL)[ID_COL].transform("size"))

    # Vehicle-grouped folds, stratified by whether the vehicle was ever repaired.
    repaired = table[[ID_COL]].merge(tte, on=ID_COL, how="left")["in_study_repair"]
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    table.insert(4, "fold", -1)
    for k, (_, idx) in enumerate(sgkf.split(table, repaired, groups=table[ID_COL])):
        table.loc[idx, "fold"] = k
    assert table.groupby(ID_COL)["fold"].nunique().max() == 1, "a vehicle spans several folds"
    return table


def group_rate_totals(table, sensors):
    """Per-row lifetime rate summed over each sensor group's bins."""
    return pd.DataFrame({g: table[[f"rate__{c}" for c in cols]].sum(axis=1, min_count=1)
                         for g, cols in sensor_groups(sensors).items()})


def harmonise_scales(readouts, table, train_table):
    """Divide each sensor group of `readouts` by its scale factor relative to train.

    Factor = median over the 25/50/75/90th percentiles of (split / train) group-total lifetime
    rate at the cut-off. Train cut-offs are sampled like validation/test ones, so the two
    distributions are comparable, and the ratio is flat across percentiles (a pure rescaling)."""
    sensors = sensor_columns(readouts)
    ours, ref = group_rate_totals(table, sensors), group_rate_totals(train_table, sensors)
    factors = {}
    for g, cols in sensor_groups(sensors).items():
        qs = [(ours[g].quantile(q), ref[g].quantile(q)) for q in (0.25, 0.5, 0.75, 0.9)]
        ratios = [a / b for a, b in qs if b > 0 and a > 0]
        factors[g] = float(np.median(ratios)) if ratios else 1.0
        readouts[cols] = readouts[cols] / np.float32(factors[g])
    return factors


def build_eval(split, spec_categories, train_table=None, factors_out=None):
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

    ids = {s: set(t[ID_COL]) for s, t in tables.items()}
    assert not (ids["train"] & ids["validation"]) and not (ids["train"] & ids["test"]) \
        and not (ids["validation"] & ids["test"]), "vehicle appears in more than one split"

    feats = feature_columns(tables["train"])
    assert ID_COL not in feats
    for split, table in tables.items():
        assert feature_columns(table) == feats, f"{split}: feature columns differ from train"
        table.to_parquet(OUT / f"{split}_table.parquet", index=False)
        msg = f"{split}: {table.shape[0]:,} rows, {table[ID_COL].nunique():,} vehicles"
        if "class_label" in table:
            msg += f", classes {table['class_label'].value_counts().sort_index().to_dict()}"
        print(msg)
    (OUT / "feature_columns.json").write_text(json.dumps(feats, indent=1))
    print(f"{len(feats)} feature columns -> {OUT}")


if __name__ == "__main__":
    main()
