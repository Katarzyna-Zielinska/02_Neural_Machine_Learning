
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import kruskal


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SPIKE_DATA_PATH = RESULTS_DIR / "spike_counts_gabor.npz"
METADATA_PATH = RESULTS_DIR / "gabor_trial_metadata.csv"

ORIENTATIONS = [0.0, 45.0, 90.0]

RESPONSE_WINDOW = 0.200

ALPHA = 0.05

OUTPUT_UNIT_PATH = (
    RESULTS_DIR / "neural_response_selectivity_by_unit.csv"
)

OUTPUT_SUMMARY_PATH = (
    RESULTS_DIR / "neural_response_selectivity_summary.csv"
)

FIGURE_SELECTIVITY_PATH = (
    FIGURES_DIR / "neural_selectivity_distribution.png"
)

FIGURE_TUNING_PATH = (
    FIGURES_DIR / "population_orientation_tuning.png"
)


# ============================================================
# BENJAMINI-HOCHBERG FDR CORRECTION
# ============================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(p_values, dtype=float)

    n = len(p_values)

    adjusted = np.full(n, np.nan, dtype=float)

    valid_mask = np.isfinite(p_values)

    valid_p = p_values[valid_mask]

    if len(valid_p) == 0:
        return adjusted

    m = len(valid_p)

    order = np.argsort(valid_p)

    sorted_p = valid_p[order]

    ranks = np.arange(1, m + 1)

    sorted_adjusted = (
        sorted_p * m / ranks
    )

    sorted_adjusted = np.minimum.accumulate(
        sorted_adjusted[::-1]
    )[::-1]

    sorted_adjusted = np.clip(
        sorted_adjusted,
        0.0,
        1.0
    )

    adjusted_valid = np.empty(m, dtype=float)

    adjusted_valid[order] = sorted_adjusted

    adjusted[valid_mask] = adjusted_valid

    return adjusted


# ============================================================
# LOAD DATA
# ============================================================

print("\n========== LOADING DATA ==========")

if not SPIKE_DATA_PATH.exists():
    raise FileNotFoundError(SPIKE_DATA_PATH)

if not METADATA_PATH.exists():
    raise FileNotFoundError(METADATA_PATH)

data = np.load(SPIKE_DATA_PATH)

spike_counts = data["spike_counts"]
unit_ids = data["unit_ids"]
labels = data["labels"]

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

if np.any(spike_counts < 0):
    raise ValueError(
        "Negative spike counts detected."
    )

print("Data validation successful.")


# ============================================================
# CALCULATE TRIAL-LEVEL FIRING RATES
# ============================================================

print("\n========== CALCULATING FIRING RATES ==========")

# Sum spike counts across all four time bins.
# Convert counts to firing rate over the 200 ms response window.

trial_firing_rates = (
    spike_counts.sum(axis=2) / RESPONSE_WINDOW
)

if trial_firing_rates.shape != (n_trials, n_units):
    raise ValueError(
        "Unexpected trial firing rate matrix shape."
    )

print(
    "Trial firing rate matrix:",
    trial_firing_rates.shape
)

print(
    "Mean trial firing rate:",
    round(float(trial_firing_rates.mean()), 4),
    "Hz"
)


# ============================================================
# CALCULATE ORIENTATION-SPECIFIC RESPONSES
# ============================================================

print("\n========== CALCULATING ORIENTATION RESPONSES ==========")

orientation_masks = {
    orientation: labels == orientation
    for orientation in ORIENTATIONS
}

for orientation, mask in orientation_masks.items():

    print(
        f"Orientation {orientation:.0f}°: "
        f"{int(mask.sum())} trials"
    )


# Matrix:
# rows = neurons
# columns = orientations

mean_response = np.zeros(
    (n_units, len(ORIENTATIONS)),
    dtype=float
)

median_response = np.zeros_like(mean_response)

std_response = np.zeros_like(mean_response)

for orientation_idx, orientation in enumerate(ORIENTATIONS):

    mask = orientation_masks[orientation]

    responses = trial_firing_rates[mask]

    mean_response[:, orientation_idx] = (
        responses.mean(axis=0)
    )

    median_response[:, orientation_idx] = (
        np.median(responses, axis=0)
    )

    std_response[:, orientation_idx] = (
        responses.std(axis=0, ddof=1)
    )


# ============================================================
# PREFERRED ORIENTATION AND SELECTIVITY INDEX
# ============================================================

print("\n========== CALCULATING SELECTIVITY INDEX ==========")

preferred_indices = np.argmax(
    mean_response,
    axis=1
)

preferred_orientation = np.array(
    ORIENTATIONS
)[preferred_indices]

maximum_response = mean_response.max(axis=1)

minimum_response = mean_response.min(axis=1)

response_sum = maximum_response + minimum_response

selectivity_index = np.divide(
    maximum_response - minimum_response,
    response_sum,
    out=np.zeros(n_units, dtype=float),
    where=response_sum > 0
)

print(
    "Mean selectivity index:",
    round(float(selectivity_index.mean()), 4)
)

print(
    "Median selectivity index:",
    round(float(np.median(selectivity_index)), 4)
)


# ============================================================
# KRUSKAL-WALLIS TEST PER NEURON
# ============================================================

print("\n========== KRUSKAL-WALLIS TEST ==========")

p_values = np.full(
    n_units,
    np.nan,
    dtype=float
)

h_statistics = np.full(
    n_units,
    np.nan,
    dtype=float
)

for unit_idx in range(n_units):

    groups = [
        trial_firing_rates[
            orientation_masks[orientation],
            unit_idx
        ]
        for orientation in ORIENTATIONS
    ]

    if all(np.all(group == group[0]) for group in groups):

        h_statistics[unit_idx] = 0.0
        p_values[unit_idx] = 1.0

    else:

        try:

            result = kruskal(*groups)

            h_statistics[unit_idx] = result.statistic

            p_values[unit_idx] = result.pvalue

        except ValueError:

            h_statistics[unit_idx] = np.nan
            p_values[unit_idx] = np.nan


# ============================================================
# FDR CORRECTION
# ============================================================

print("\n========== FDR CORRECTION ==========")

q_values = benjamini_hochberg(p_values)

significant = (
    np.isfinite(q_values)
    & (q_values < ALPHA)
)

n_tested = int(np.isfinite(p_values).sum())

n_significant = int(significant.sum())

print("Number of neurons tested:", n_tested)

print("Significant neurons after FDR:", n_significant)

if n_tested > 0:

    print(
        "Percentage significant:",
        round(100 * n_significant / n_tested, 2),
        "%"
    )


# ============================================================
# CREATE UNIT-LEVEL RESULTS
# ============================================================

print("\n========== CREATING UNIT-LEVEL RESULTS ==========")

results = pd.DataFrame({

    "unit_id": unit_ids,

    "mean_rate_0_deg": mean_response[:, 0],

    "mean_rate_45_deg": mean_response[:, 1],

    "mean_rate_90_deg": mean_response[:, 2],

    "median_rate_0_deg": median_response[:, 0],

    "median_rate_45_deg": median_response[:, 1],

    "median_rate_90_deg": median_response[:, 2],

    "std_rate_0_deg": std_response[:, 0],

    "std_rate_45_deg": std_response[:, 1],

    "std_rate_90_deg": std_response[:, 2],

    "preferred_orientation": preferred_orientation,

    "maximum_firing_rate": maximum_response,

    "minimum_firing_rate": minimum_response,

    "selectivity_index": selectivity_index,

    "kruskal_h": h_statistics,

    "p_value": p_values,

    "fdr_q_value": q_values,

    "significant_after_fdr": significant

})

results = results.sort_values(
    "selectivity_index",
    ascending=False
).reset_index(drop=True)

results.to_csv(
    OUTPUT_UNIT_PATH,
    index=False
)

print("Unit-level results saved:", OUTPUT_UNIT_PATH)


# ============================================================
# POPULATION SUMMARY
# ============================================================

print("\n========== POPULATION SUMMARY ==========")

summary_rows = []

for orientation_idx, orientation in enumerate(ORIENTATIONS):

    rates = mean_response[:, orientation_idx]

    summary_rows.append({

        "orientation": orientation,

        "mean_firing_rate": rates.mean(),

        "median_firing_rate": np.median(rates),

        "std_firing_rate": rates.std(ddof=1),

        "number_of_preferred_units": int(
            np.sum(preferred_orientation == orientation)
        )

    })

population_summary = pd.DataFrame(summary_rows)

print(
    population_summary.round(4).to_string(index=False)
)

print("\nSelectivity index summary:")

print(
    results["selectivity_index"].describe().round(4)
)

print("\nStatistical summary:")

print("Neurons tested:", n_tested)

print("Neurons significant after FDR:", n_significant)

print("FDR threshold:", ALPHA)


# ============================================================
# SAVE SUMMARY
# ============================================================

population_summary.to_csv(
    OUTPUT_SUMMARY_PATH,
    index=False
)

print("\nPopulation summary saved:", OUTPUT_SUMMARY_PATH)


# ============================================================
# FIGURE 1: SELECTIVITY INDEX DISTRIBUTION
# ============================================================

print("\n========== GENERATING SELECTIVITY FIGURE ==========")

sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(
    figsize=(9, 6)
)

sns.histplot(
    results["selectivity_index"],
    bins=30,
    kde=True,
    ax=ax
)

ax.axvline(
    results["selectivity_index"].median(),
    linestyle="--",
    linewidth=2,
    label="Median SI"
)

ax.set_title(
    "Distribution of Neuronal Orientation Selectivity"
)

ax.set_xlabel(
    "Selectivity Index (SI)"
)

ax.set_ylabel(
    "Number of neurons"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_SELECTIVITY_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Selectivity distribution saved:",
    FIGURE_SELECTIVITY_PATH
)


# ============================================================
# FIGURE 2: POPULATION ORIENTATION TUNING
# ============================================================

print("\n========== GENERATING POPULATION TUNING FIGURE ==========")

fig, ax = plt.subplots(
    figsize=(9, 6)
)

x = np.arange(len(ORIENTATIONS))

population_means = mean_response.mean(axis=0)

population_sems = (
    mean_response.std(axis=0, ddof=1)
    / np.sqrt(n_units)
)

ax.errorbar(
    x,
    population_means,
    yerr=population_sems,
    marker="o",
    linewidth=2,
    capsize=5
)

ax.set_xticks(x)

ax.set_xticklabels([
    f"{orientation:.0f}°"
    for orientation in ORIENTATIONS
])

ax.set_title(
    "Population Response to Gabor Orientations"
)

ax.set_xlabel(
    "Gabor orientation"
)

ax.set_ylabel(
    "Mean firing rate (Hz)"
)

fig.tight_layout()

fig.savefig(
    FIGURE_TUNING_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Population tuning figure saved:",
    FIGURE_TUNING_PATH
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Number of neurons:", n_units)

print("Number of trials:", n_trials)

print("Number of orientations:", len(ORIENTATIONS))

print(
    "Response window:",
    RESPONSE_WINDOW,
    "s"
)

print(
    "Mean selectivity index:",
    round(float(selectivity_index.mean()), 4)
)

print(
    "Median selectivity index:",
    round(float(np.median(selectivity_index)), 4)
)

print(
    "Neurons significant after FDR:",
    n_significant,
    "/",
    n_tested
)

print("\nSaved files:")

print(OUTPUT_UNIT_PATH)

print(OUTPUT_SUMMARY_PATH)

print(FIGURE_SELECTIVITY_PATH)

print(FIGURE_TUNING_PATH)

print("\nNo units or trials were removed.")

print("\n========== NEURAL RESPONSE SELECTIVITY ANALYSIS COMPLETE ==========")
