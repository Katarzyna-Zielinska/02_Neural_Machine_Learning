
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
    EcephysProjectCache
)


# ============================================================
# CONFIGURATION
# ============================================================

SESSION_ID = 757216464

MANIFEST_PATH = Path("data/allen_cache/manifest.json")

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

METRICS = [
    "firing_rate",
    "snr",
    "isi_violations",
    "presence_ratio",
    "amplitude_cutoff",
    "isolation_distance",
    "d_prime",
]


# ============================================================
# LOAD SESSION
# ============================================================

print("\n========== LOADING ALLEN BRAIN OBSERVATORY DATA ==========")

cache = EcephysProjectCache.from_warehouse(
    manifest=str(MANIFEST_PATH),
    timeout=3600
)

session = cache.get_session_data(SESSION_ID)

units = session.units.copy()

print("Session ID:", SESSION_ID)
print("Number of units:", len(units))


# ============================================================
# DATA VALIDATION
# ============================================================

print("\n========== DATA VALIDATION ==========")

required_columns = METRICS + ["probe_id"]

missing_columns = [
    column for column in required_columns
    if column not in units.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("All required columns are available.")

for column in METRICS:
    units[column] = pd.to_numeric(
        units[column],
        errors="coerce"
    )

print("\nMissing values per metric:")

print(
    units[METRICS]
    .isna()
    .sum()
    .to_string()
)


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

print("\n========== DESCRIPTIVE STATISTICS ==========")

summary = units[METRICS].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95]
).T

summary["missing_values"] = units[METRICS].isna().sum()

print(summary.round(4).to_string())

summary.to_csv(
    RESULTS_DIR / "unit_quality_summary.csv"
)


# ============================================================
# UNIT COUNTS PER PROBE
# ============================================================

print("\n========== UNITS PER PROBE ==========")

probe_counts = (
    units.groupby("probe_id")
    .agg(
        unit_count=("probe_id", "size"),
        mean_firing_rate=("firing_rate", "mean"),
        median_firing_rate=("firing_rate", "median"),
        median_snr=("snr", "median"),
        median_isi_violations=("isi_violations", "median"),
        median_presence_ratio=("presence_ratio", "median"),
        median_amplitude_cutoff=("amplitude_cutoff", "median"),
    )
    .sort_index()
)

print(probe_counts.round(4).to_string())

probe_counts.to_csv(
    RESULTS_DIR / "unit_quality_by_probe.csv"
)


# ============================================================
# DISTRIBUTION PLOTS
# ============================================================

print("\n========== GENERATING QUALITY CONTROL FIGURE ==========")

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(
    nrows=3,
    ncols=3,
    figsize=(15, 12)
)

axes = axes.flatten()

for index, metric in enumerate(METRICS):

    ax = axes[index]

    values = units[metric].dropna()
    values = values[np.isfinite(values)]

    if len(values) == 0:
        ax.set_title(f"{metric} (no valid data)")
        ax.set_visible(True)
        continue

    sns.histplot(
        values,
        bins=40,
        kde=True,
        ax=ax
    )

    ax.set_title(metric.replace("_", " ").title())
    ax.set_xlabel(metric)
    ax.set_ylabel("Number of units")

    ax.axvline(
        values.median(),
        linestyle="--",
        linewidth=1.5,
        label=f"Median: {values.median():.3f}"
    )

    ax.legend()

# Hide unused panels
for index in range(len(METRICS), len(axes)):
    axes[index].set_visible(False)

fig.suptitle(
    "Neuronal Unit Quality Control",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout()

figure_path = FIGURES_DIR / "unit_quality_control.png"

fig.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Session:", SESSION_ID)
print("Total units:", len(units))
print("Number of probes:", units["probe_id"].nunique())

print("\nMetric summary saved to:")
print(RESULTS_DIR / "unit_quality_summary.csv")

print("\nProbe summary saved to:")
print(RESULTS_DIR / "unit_quality_by_probe.csv")

print("\nFigure saved to:")
print(figure_path)

print("\nNo units were removed.")
print("No arbitrary quality thresholds were applied.")

print("\n========== QC COMPLETE ==========")
