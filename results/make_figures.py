"""Figures for results/RESULTS.md.

Run from the project root:
    python3 results/make_figures.py

Reads the CSVs in data/processed/ written by scripts/improve_models.py and
notebooks/04_train_mlp.ipynb. Numbers from notebooks/03_train_lightgbm.ipynb and
scripts/inference.py (they save no CSV of them) are copied from their outputs below.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Reference palette (dataviz skill): slots 1-2 + chrome
BLUE, ORANGE = "#2a78d6", "#eb6834"
GREY, LIGHT_GREY = "#898781", "#c3c2b7"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": LIGHT_GREY, "axes.labelcolor": INK2, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 24, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "savefig.dpi": 200, "savefig.bbox": "tight",
})

COST = np.array([[0, 7, 8, 9, 10], [200, 0, 7, 8, 9], [300, 200, 0, 7, 8],
                 [400, 300, 200, 0, 7], [500, 400, 300, 200, 0]])


def fmt(x):
    """Format a number with thousands separators and no decimals, e.g. ``29,671``."""
    return f"{x:,.0f}"


def subtitle(ax, text):
    """Write a grey subtitle just above the plot area of ``ax``."""
    ax.text(0, 1.015, text, transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")


# ----------------------------------------------------------------------------------------
# 1. Where the cost comes from: test cost split into missed failures and false alarms
# Test confusion matrix of the final model ("LightGBM (calibrated)", scripts/inference.py), rows = actual 0-4.
final_cm = {0: (3315, 1588), 1: (9, 17), 2: (3, 12), 3: (9, 32), 4: (9, 51)}   # (pred 0, pred 4)
test_counts = {k: sum(v) for k, v in final_cm.items()}


def split_cost(pred0, pred4):
    """Split a model's test cost into its three parts.

    Args:
        pred0: Actual class -> number of trucks predicted 0.
        pred4: Actual class -> number of trucks predicted 4.

    Returns:
        A tuple ``(missed, alarms, caught)``: the cost of missed failures, of false
        alarms, and of failures that were caught (the small late-warning cost).
    """
    missed = sum(pred0[c] * COST[c, 0] for c in range(1, 5))
    alarms = pred4[0] * COST[0, 4]
    caught = sum(pred4[c] * COST[c, 4] for c in range(1, 5))
    return missed, alarms, caught


rows = {
    "Always predict 0": split_cost(test_counts, {c: 0 for c in range(5)}),
    "Always predict 4": split_cost({c: 0 for c in range(5)}, test_counts),
    "Final model": split_cost({c: v[0] for c, v in final_cm.items()},
                              {c: v[1] for c, v in final_cm.items()}),
}
assert round(sum(rows["Final model"])) == 27153, "does not match the final model's test cost"

fig, ax = plt.subplots(figsize=(8, 3.2))
names = list(rows)[::-1]
y = np.arange(len(names))
for i, n in enumerate(names):
    missed, alarms, caught = rows[n]
    left = 0
    for val, color, label in ((missed, ORANGE, "Missed failures"), (alarms, BLUE, "False alarms"),
                              (caught, LIGHT_GREY, "Caught failures (late-warning cost)")):
        if val:
            ax.barh(i, val, left=left, height=0.55, color=color, edgecolor=SURFACE, linewidth=2,
                    label=label if i == 0 or n == "Final model" else None)
        left += val
    ax.text(left + 800, i, fmt(left), va="center", fontweight="bold", color=INK)
ax.set_yticks(y, names)
ax.set_xlim(0, 64000)
ax.xaxis.set_major_formatter(lambda v, _: fmt(v))
ax.grid(axis="y", visible=False)
ax.set_xlabel("total cost on the test set")
ax.set_title("The final model roughly halves the cost of the naive strategies")
subtitle(ax, "Test set, 5,045 trucks. False alarms make up about 60% of the remaining cost, missed failures 40%.")
h, l = ax.get_legend_handles_labels()
uniq = dict(zip(l, h))
ax.legend(uniq.values(), uniq.keys(), frameon=False, loc="lower right", fontsize=9)
fig.savefig(OUT / "1_cost_breakdown.png")
plt.close(fig)

# ----------------------------------------------------------------------------------------
# 2. Which failures are caught: per class, test set
classes = [4, 3, 2, 1]
labels = {4: "Class 4\nfails within 6", 3: "Class 3\nwithin 6–12", 2: "Class 2\nwithin 12–24",
          1: "Class 1\nwithin 24–48"}
fig, ax = plt.subplots(figsize=(8, 3.4))
for i, c in enumerate(classes):
    miss, caught = final_cm[c]
    n = miss + caught
    ax.barh(i, caught / n, height=0.55, color=BLUE, edgecolor=SURFACE, linewidth=2,
            label="Caught" if i == 0 else None)
    ax.barh(i, miss / n, left=caught / n, height=0.55, color=ORANGE, edgecolor=SURFACE, linewidth=2,
            label="Missed" if i == 0 else None)
    ax.text(1.02, i, f"{caught} of {n} caught  ·  missing one costs {COST[c, 0]}",
            va="center", color=INK2, fontsize=9)
ax.set_yticks(range(len(classes)), [labels[c] for c in classes])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.grid(axis="y", visible=False)
ax.set_xlabel("share of failing trucks in the class (time units until failure)")
ax.set_title("Failures due within 12 time units are caught more often than later ones")
subtitle(ax, "Final model, test set, 142 failing trucks. The 9 missed class-4 trucks alone cost 4,500.")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2, fontsize=9)
fig.savefig(OUT / "2_failures_caught_by_class.png")
plt.close(fig)

# ----------------------------------------------------------------------------------------
# 3. Experiment log: OOF and validation cost, side by side (two scales -> two panels)
# notebooks/03_train_lightgbm.ipynb outputs (sections 1-6)
exp = pd.DataFrame([
    ("Multiclass (528 features)", 7718, 31145, "kept"),
    ("Binary: fails within 48", 7814, 30760, "rejected"),
    ("+ recent histogram shares", 7496, 29559, "final"),   # the final model's feature set
    ("+ trend features", 7703, 28817, "rejected"),
    ("Censored rows ×0.5", 7700, 29076, "rejected"),
    ("Censored rows ×0.25", 7820, 31889, "rejected"),
    ("Censored rows dropped", 8169, 33021, "rejected"),
    ("Survival model", 8074, 31516, "rejected"),
    ("Blend: multi + survival", 7806, 31186, "rejected"),
    ("Top 100 features", 7659, 29315, "rejected"),
    ("Top 200 features", 7599, 29943, "rejected"),
    ("Top 300 features", 7533, 28800, "rejected"),
], columns=["model", "oof", "val", "status"])
NOISE = 7721 - 7496          # same model re-run (scripts/improve_models.py) -> run-to-run noise

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True, gridspec_kw={"wspace": 0.08})
yy = np.arange(len(exp))[::-1]
final_row = exp.index[exp.status == "final"][0]
for ax, col, title in ((a1, "oof", "Out-of-fold cost per 1,000 trucks (train)"),
                       (a2, "val", "Validation cost")):
    colors = [BLUE if s == "final" else GREY for s in exp.status]
    ax.hlines(yy, exp[col].min() * 0.97, exp[col], color=GRID, lw=1, zorder=1)
    ax.scatter(exp[col], yy, s=[70 if s == "final" else 40 for s in exp.status], c=colors,
               zorder=3, edgecolor=SURFACE, linewidth=1.5)
    ax.set_title(title, fontsize=10, fontweight="normal", color=INK2, loc="left", pad=8)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(lambda v, _: fmt(v))
    ax.set_xlim(exp[col].min() * 0.97, exp[col].max() * 1.02)
ref = exp.oof[final_row]
a1.axvspan(ref - NOISE, ref + NOISE, color=BLUE, alpha=0.08, lw=0, zorder=0)
a1.text(ref + NOISE + 15, yy[0] + 0.45, f"run-to-run noise (±{NOISE})", color=BLUE, fontsize=8, va="center")
a1.set_yticks(yy, exp.model)
for lbl, s in zip(a1.get_yticklabels(), exp.status):
    if s == "final":
        lbl.set_color(BLUE); lbl.set_fontweight("bold")
fig.suptitle("Most feature and model changes stayed within the noise", x=0.125, ha="left",
             fontsize=12, fontweight="bold", y=1.03)
fig.text(0.125, 0.975, "Selected by out-of-fold cost (left). Validation (right) was a second check. "
         "Blue marks the feature set the final model uses.", color=INK2, fontsize=9)
fig.savefig(OUT / "3_experiment_log.png")
plt.close(fig)

# ----------------------------------------------------------------------------------------
# 4. Test cost with 95% bootstrap intervals for the comparable models
imp = pd.read_csv(DATA / "improvement_final_vs_current.csv")
mlp = pd.read_csv(DATA / "mlp_final_comparison.csv")
imp_t = imp[imp.split == "test"].set_index("model")
mlp_t = mlp[mlp.split == "test"].set_index("model")


def interval(s):
    """Parse an interval string like ``"25,100–34,500"`` into ``(25100.0, 34500.0)``."""
    lo, hi = s.replace(",", "").split("–")
    return float(lo), float(hi)


models = [
    ("Notebook 03 model (re-run)", "gradient boosting", imp_t.loc["current", "cost"],
     imp_t.loc["current", "cost_lo"], imp_t.loc["current", "cost_hi"]),
    ("Blend: binary + multi, calibrated", "gradient boosting",
     imp_t.loc["blend: binary | multi + calibrated", "cost"],
     imp_t.loc["blend: binary | multi + calibrated", "cost_lo"],
     imp_t.loc["blend: binary | multi + calibrated", "cost_hi"]),
]
# The MLP's name depends on the settings of the last notebook run (size, alpha, loss),
# so look it up instead of hard-coding it.
mlp_name = next(n for n in mlp_t.index if n.startswith("MLP"))
mlp_label = "MLP (cost loss), calibrated" if "cost loss" in mlp_name else "MLP, calibrated"
for name, label, fam in (("LightGBM (calibrated)", "Final model: LightGBM, calibrated", "gradient boosting"),
                         ("blend: LightGBM + MLP (calibrated)", "Blend: LightGBM + MLP, calibrated", "ensemble"),
                         (mlp_name, mlp_label, "neural network")):
    lo, hi = interval(mlp_t.loc[name, "95% interval"])
    models.append((label, fam, mlp_t.loc[name, "cost"], lo, hi))
models.sort(key=lambda m: m[2])

fig, ax = plt.subplots(figsize=(8, 3.6))
for i, (name, fam, c, lo, hi) in enumerate(models):
    color = BLUE if fam == "gradient boosting" else ORANGE
    ax.hlines(i, lo, hi, color=color, lw=2, alpha=0.45)
    ax.scatter(c, i, s=60, color=color, zorder=3, edgecolor=SURFACE, linewidth=1.5)
    ax.text(hi + 400, i, fmt(c), va="center", color=INK, fontsize=9)
ax.set_yticks(range(len(models)), [m[0] for m in models])
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_xlim(20000, 41000)
ax.xaxis.set_major_formatter(lambda v, _: fmt(v))
ax.set_xlabel("total cost on the test set (dot) with 95% bootstrap interval (line)")
ax.set_title("On test, all models overlap; the MLP alone is the most expensive")
subtitle(ax, "Blue: gradient boosting. Orange: includes the MLP. For reference, always predicting 4 costs 49,671.")
fig.savefig(OUT / "4_test_cost_intervals.png")
plt.close(fig)

# ----------------------------------------------------------------------------------------
# 5. What the model looks at: top 15 features by LightGBM gain (notebooks/03_train_lightgbm.ipynb, section 5)
imp15 = pd.Series({
    "cutoff_time": 7506, "n_readouts": 6302, "recent_rate__158_6": 5326, "recent_rate__459_9": 3913,
    "rate__397_0": 3269, "recent_dt": 2940, "recent_rate__397_3": 2817, "rate__459_9": 2633,
    "share__397_6": 2472, "recent_rate__167_5": 2220, "share__397_0": 2205, "last__397_6": 2184,
    "Spec_1": 2129, "rate__158_6": 2126, "recent_rate__397_2": 2105,
})
age = {"cutoff_time", "n_readouts", "recent_dt"}
fig, ax = plt.subplots(figsize=(8, 4.6))
yy = np.arange(len(imp15))
ax.barh(yy, imp15.values, height=0.6, color=[GREY if f in age else BLUE for f in imp15.index],
        edgecolor=SURFACE, linewidth=2)
ax.set_yticks(yy, imp15.index, fontfamily="monospace", fontsize=9)
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.xaxis.set_major_formatter(lambda v, _: fmt(v))
ax.set_xlabel("total gain over the 5 folds")
ax.set_title("Truck age and recent usage rates drive the predictions")
subtitle(ax, "Top 15 of 625 features. Grey: truck age and readout timing. Blue: sensor usage and truck specification.")
fig.savefig(OUT / "5_feature_importance.png")
plt.close(fig)

print("figures ->", OUT)
