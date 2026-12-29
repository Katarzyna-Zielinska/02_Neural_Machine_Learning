
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SPIKE_DATA_PATH = RESULTS_DIR / "spike_counts_gabor.npz"
METADATA_PATH = RESULTS_DIR / "gabor_trial_metadata.csv"

ORIENTATIONS = [0.0, 45.0, 90.0]

BIN_WIDTH = 0.050

FIGURE_PATH = FIGURES_DIR / "psth_population.png"


# ============================================================
# LOAD PREPARED DATA
# ============================================================

print("\n========== LOADING PREPARED DATA ==========")

if not SPIKE_DATA_PATH.exists():
    raise FileNotFoundError(SPIKE_DATA_PATH)

if not METADATA_PATH.exists():
    raise FileNotFoundError(METADATA_PATH)

data = np.load(SPIKE_DATA_PATH)

spike_counts = data["spike_counts"]
unit_ids = data["unit_ids"]
labels = data["labels"]
bin_edges = data["bin_edges"]

trial_metadata = pd.read_csv(METADATA_PATH)

print("Spike count matrix:", spike_counts.shape)
print("Number of units:", len(unit_ids))
print("Number of trials:", len(labels))


# ============================================================
# VALIDATE DATA
# ============================================================

print("\n========== VALIDATING DATA ==========")

if spike_counts.ndim != 3:
    raise ValueError(
        "Spike count matrix must have three dimensions."
    )

n_trials, n_units, n_bins = spike_counts.shape

if n_trials != len(labels):
    raise ValueError(
        "Number of trials does not match labels."
    )

if n_units != len(unit_ids):
    raise ValueError(
        "Number of units does not match unit IDs."
    )

if len(trial_metadata) != n_trials:
    raise ValueError(
        "Trial metadata does not match spike count matrix."
    )

if not np.array_equal(
    labels,
    trial_metadata["orientation"].to_numpy()
):
    raise ValueError(
        "Orientation labels do not match trial metadata."
    )

if not np.array_equal(
    np.unique(labels),
    np.array(ORIENTATIONS)
):
    raise ValueError(
        "Unexpected orientation classes."
    )

if len(bin_edges) != n_bins + 1:
    raise ValueError(
        "Bin edges do not match spike count matrix."
    )

bin_widths = np.diff(bin_edges)

if not np.allclose(bin_widths, BIN_WIDTH):
    raise ValueError(
        "Unexpected bin widths."
    )

if np.any(spike_counts < 0):
    raise ValueError(
        "Negative spike counts detected."
    )

bin_centers = (
    bin_edges[:-1] + bin_edges[1:]
) / 2

print("Data validation successful.")
print("Number of bins:", n_bins)
print("Bin centers:", bin_centers)


# ============================================================
# CALCULATE PSTH PER NEURON AND ORIENTATION
# ============================================================

print("\n========== CALCULATING NEURONAL PSTH ==========")

# Dictionary:
# orientation -> array (units x time bins)

psth_by_orientation = {}

for orientation in ORIENTATIONS:

    mask = labels == orientation

    orientation_counts = spike_counts[mask]

    n_orientation_trials = orientation_counts.shape[0]

    # Mean spike count per trial, neuron and time bin.
    mean_counts = orientation_counts.mean(axis=0)

    # Convert spike counts into firing rate (Hz).
    psth = mean_counts / BIN_WIDTH

    psth_by_orientation[orientation] = psth

    print(
        f"Orientation {orientation:.0f}°: "
        f"{n_orientation_trials} trials, "
        f"PSTH shape={psth.shape}"
    )


# ============================================================
# CALCULATE POPULATION PSTH
# ============================================================

print("\n========== CALCULATING POPULATION PSTH ==========")

population_rows = []

for orientation in ORIENTATIONS:

    psth = psth_by_orientation[orientation]

    for bin_idx in range(n_bins):

        unit_rates = psth[:, bin_idx]

        population_rows.append({

            "orientation": orientation,

            "bin_index": bin_idx + 1,

            "bin_start": bin_edges[bin_idx],

            "bin_stop": bin_edges[bin_idx + 1],

            "bin_center": bin_centers[bin_idx],

            "mean_firing_rate": unit_rates.mean(),

            "median_firing_rate": np.median(unit_rates),

            "std_firing_rate": unit_rates.std(ddof=1),

            "sem_firing_rate": (
                unit_rates.std(ddof=1)
                / np.sqrt(n_units)
            )

        })

population_summary = pd.DataFrame(
    population_rows
)

print(
    population_summary.round(4).to_string(index=False)
)


# ============================================================
# CREATE UNIT-LEVEL PSTH TABLE
# ============================================================

print("\n========== CREATING UNIT-LEVEL PSTH TABLE ==========")

unit_psth_rows = []

for orientation in ORIENTATIONS:

    psth = psth_by_orientation[orientation]

    for unit_idx, unit_id in enumerate(unit_ids):

        row = {
            "unit_id": unit_id,
            "orientation": orientation
        }

        for bin_idx in range(n_bins):

            row[
                f"bin_{bin_idx + 1}_firing_rate"
            ] = psth[unit_idx, bin_idx]

        unit_psth_rows.append(row)

unit_psth_df = pd.DataFrame(
    unit_psth_rows
)

unit_psth_path = (
    RESULTS_DIR / "psth_by_unit.csv"
)

unit_psth_df.to_csv(
    unit_psth_path,
    index=False
)

print("Unit-level PSTH saved:", unit_psth_path)


# ============================================================
# SAVE POPULATION SUMMARY
# ============================================================

print("\n========== SAVING POPULATION SUMMARY ==========")

population_path = (
    RESULTS_DIR / "psth_population_summary.csv"
)

population_summary.to_csv(
    population_path,
    index=False
)

print("Population summary saved:", population_path)


# ============================================================
# FIGURE 1: POPULATION PSTH
# ============================================================

print("\n========== GENERATING PSTH FIGURE ==========")

sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(
    figsize=(10, 6)
)

for orientation in ORIENTATIONS:

    subset = population_summary[
        population_summary["orientation"] == orientation
    ]

    x = subset["bin_center"].to_numpy()

    mean = subset["mean_firing_rate"].to_numpy()

    sem = subset["sem_firing_rate"].to_numpy()

    ax.plot(
        x,
        mean,
        marker="o",
        linewidth=2,
        label=f"{orientation:.0f}°"
    )

    ax.fill_between(
        x,
        mean - sem,
        mean + sem,
        alpha=0.15
    )

ax.set_title(
    "Population Peristimulus Time Histogram (PSTH)"
)

ax.set_xlabel(
    "Time after stimulus onset (s)"
)

ax.set_ylabel(
    "Mean firing rate (Hz)"
)

ax.set_xticks(bin_centers)

ax.legend(
    title="Gabor orientation"
)

fig.tight_layout()

fig.savefig(
    FIGURE_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("PSTH figure saved:", FIGURE_PATH)


# ============================================================
# FIGURE 2: PSTH HEATMAP
# ============================================================

print("\n========== GENERATING PSTH HEATMAP ==========")

fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(15, 7),
    sharey=True
)

for ax, orientation in zip(axes, ORIENTATIONS):

    psth = psth_by_orientation[orientation]

    sns.heatmap(
        psth,
        cmap="viridis",
        xticklabels=[
            f"{edge:.2f}"
            for edge in bin_edges[:-1]
        ],
        yticklabels=False,
        cbar=True,
        ax=ax
    )

    ax.set_title(
        f"Orientation {orientation:.0f}°"
    )

    ax.set_xlabel(
        "Time after stimulus onset (s)"
    )

    ax.set_ylabel(
        "Neurons"
    )

fig.suptitle(
    "Neuronal PSTH Heatmaps by Gabor Orientation",
    fontsize=15
)

fig.tight_layout()

heatmap_path = (
    FIGURES_DIR / "psth_heatmap_by_orientation.png"
)

fig.savefig(
    heatmap_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("PSTH heatmap saved:", heatmap_path)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Number of neurons:", n_units)
print("Number of trials:", n_trials)
print("Number of orientations:", len(ORIENTATIONS))
print("Number of time bins:", n_bins)

print(
    "Response window:",
    round(float(bin_edges[-1] - bin_edges[0]), 3),
    "s"
)

print("\nMean population firing rate by orientation:")

for orientation in ORIENTATIONS:

    mean_rate = psth_by_orientation[orientation].mean()

    print(
        f"{orientation:.0f}°: "
        f"{mean_rate:.4f} Hz"
    )

print("\nSaved files:")

print("results/psth_by_unit.csv")

print("results/psth_population_summary.csv")

print("results/figures/psth_population.png")

print("results/figures/psth_heatmap_by_orientation.png")

print("\nNo units or trials were removed.")

print("\n========== PSTH ANALYSIS COMPLETE ==========")
