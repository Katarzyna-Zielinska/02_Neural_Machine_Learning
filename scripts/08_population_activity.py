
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

RESPONSE_WINDOW = 0.200

N_NEURONS_CORRELATION_PLOT = 50

OUTPUT_RESPONSE_PATH = (
    RESULTS_DIR / "population_response_vectors.csv"
)

OUTPUT_SIMILARITY_PATH = (
    RESULTS_DIR / "population_pattern_similarity.csv"
)

OUTPUT_DISTANCE_PATH = (
    RESULTS_DIR / "population_pattern_distances.csv"
)

OUTPUT_CORRELATION_PATH = (
    RESULTS_DIR / "population_noise_correlation.npz"
)

FIGURE_RESPONSE_PATH = (
    FIGURES_DIR / "population_response_heatmap.png"
)

FIGURE_CORRELATION_PATH = (
    FIGURES_DIR / "population_noise_correlation.png"
)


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

print("\n========== CALCULATING TRIAL FIRING RATES ==========")

# Sum spike counts across the four 50 ms bins.
# Convert to firing rate over the 200 ms response window.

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
    "Mean firing rate:",
    round(float(trial_firing_rates.mean()), 4),
    "Hz"
)


# ============================================================
# BUILD ORIENTATION-SPECIFIC POPULATION VECTORS
# ============================================================

print("\n========== BUILDING POPULATION RESPONSE VECTORS ==========")

# Each row represents one orientation.
# Each column represents one neuron.

population_response = np.zeros(
    (len(ORIENTATIONS), n_units),
    dtype=float
)

for orientation_idx, orientation in enumerate(ORIENTATIONS):

    mask = labels == orientation

    orientation_responses = trial_firing_rates[mask]

    population_response[orientation_idx] = (
        orientation_responses.mean(axis=0)
    )

    print(
        f"Orientation {orientation:.0f}°: "
        f"{int(mask.sum())} trials"
    )

print(
    "Population response matrix:",
    population_response.shape
)


# ============================================================
# STANDARDIZE NEURONAL RESPONSES
# ============================================================

print("\n========== STANDARDIZING NEURONAL RESPONSES ==========")

# Standardization is performed separately for each neuron,
# using all trials from the three orientations.

neuron_means = trial_firing_rates.mean(axis=0)

neuron_stds = trial_firing_rates.std(
    axis=0,
    ddof=0
)

zscore_responses = np.divide(
    trial_firing_rates - neuron_means,
    neuron_stds,
    out=np.zeros_like(trial_firing_rates),
    where=neuron_stds > 0
)

# Calculate standardized population vectors.

population_zscore = np.zeros_like(
    population_response
)

for orientation_idx, orientation in enumerate(ORIENTATIONS):

    mask = labels == orientation

    population_zscore[orientation_idx] = (
        zscore_responses[mask].mean(axis=0)
    )

print("Standardized population vectors calculated.")

print(
    "Neurons with zero response variance:",
    int(np.sum(neuron_stds == 0))
)


# ============================================================
# POPULATION PATTERN SIMILARITY
# ============================================================

print("\n========== CALCULATING POPULATION SIMILARITY ==========")

# Cosine similarity between standardized population vectors.

vector_norms = np.linalg.norm(
    population_zscore,
    axis=1
)

normalized_vectors = np.divide(
    population_zscore,
    vector_norms[:, np.newaxis],
    out=np.zeros_like(population_zscore),
    where=vector_norms[:, np.newaxis] > 0
)

cosine_similarity = (
    normalized_vectors @ normalized_vectors.T
)

# Pearson correlation between population vectors.

pearson_similarity = np.corrcoef(
    population_zscore
)

pearson_similarity = np.nan_to_num(
    pearson_similarity,
    nan=0.0
)

similarity_df = pd.DataFrame(
    cosine_similarity,
    index=ORIENTATIONS,
    columns=ORIENTATIONS
)

similarity_df.index.name = "orientation"

pearson_df = pd.DataFrame(
    pearson_similarity,
    index=ORIENTATIONS,
    columns=ORIENTATIONS
)

pearson_df.index.name = "orientation"

print("\nCosine similarity:")

print(similarity_df.round(4).to_string())

print("\nPearson correlation between population patterns:")

print(pearson_df.round(4).to_string())

similarity_df.to_csv(
    OUTPUT_SIMILARITY_PATH
)


# ============================================================
# POPULATION PATTERN DISTANCES
# ============================================================

print("\n========== CALCULATING POPULATION DISTANCES ==========")

# Euclidean distance between standardized population vectors.
# Divide by sqrt(number of neurons) to obtain an RMS distance
# per neuron rather than a distance that scales with population size.

distance_matrix = np.zeros(
    (len(ORIENTATIONS), len(ORIENTATIONS)),
    dtype=float
)

for i in range(len(ORIENTATIONS)):

    for j in range(len(ORIENTATIONS)):

        difference = (
            population_zscore[i] - population_zscore[j]
        )

        distance_matrix[i, j] = (
            np.linalg.norm(difference)
            / np.sqrt(n_units)
        )

distance_df = pd.DataFrame(
    distance_matrix,
    index=ORIENTATIONS,
    columns=ORIENTATIONS
)

distance_df.index.name = "orientation"

print("\nStandardized Euclidean distances (RMS per neuron):")

print(distance_df.round(4).to_string())

distance_df.to_csv(
    OUTPUT_DISTANCE_PATH
)


# ============================================================
# NOISE CORRELATIONS BETWEEN NEURONS
# ============================================================

print("\n========== CALCULATING NOISE CORRELATIONS ==========")

# For each orientation, subtract the corresponding
# orientation-specific mean response from each trial.
#
# This removes the mean stimulus-dependent response.
# The remaining values represent trial-to-trial deviations
# from the orientation-specific mean.

residual_responses = np.zeros_like(
    trial_firing_rates
)

for orientation in ORIENTATIONS:

    mask = labels == orientation

    orientation_mean = (
        trial_firing_rates[mask].mean(axis=0)
    )

    residual_responses[mask] = (
        trial_firing_rates[mask] - orientation_mean
    )

print(
    "Residual response matrix:",
    residual_responses.shape
)

# Select neurons with the highest residual variance
# for visualization only.

residual_variances = residual_responses.var(
    axis=0,
    ddof=1
)

selected_indices = np.argsort(
    residual_variances
)[::-1][:N_NEURONS_CORRELATION_PLOT]

selected_unit_ids = unit_ids[selected_indices]

selected_residuals = residual_responses[
    :,
    selected_indices
]

noise_correlation = np.corrcoef(
    selected_residuals,
    rowvar=False
)

noise_correlation = np.nan_to_num(
    noise_correlation,
    nan=0.0,
    posinf=0.0,
    neginf=0.0
)

print(
    "Noise correlation matrix:",
    noise_correlation.shape
)

# Calculate summary statistics excluding the diagonal.

off_diagonal_mask = ~np.eye(
    noise_correlation.shape[0],
    dtype=bool
)

off_diagonal_correlations = (
    noise_correlation[off_diagonal_mask]
)

print(
    "Mean noise correlation:",
    round(float(off_diagonal_correlations.mean()), 4)
)

print(
    "Median noise correlation:",
    round(float(np.median(off_diagonal_correlations)), 4)
)

print(
    "Standard deviation:",
    round(float(off_diagonal_correlations.std()), 4)
)

# Save the selected neuron IDs and their correlation matrix.

np.savez_compressed(
    OUTPUT_CORRELATION_PATH,
    noise_correlation=noise_correlation,
    selected_unit_ids=selected_unit_ids,
    selected_indices=selected_indices
)

print(
    "Noise correlation data saved:",
    OUTPUT_CORRELATION_PATH
)


# ============================================================
# SAVE POPULATION RESPONSE VECTORS
# ============================================================

print("\n========== SAVING POPULATION RESPONSE VECTORS ==========")

response_rows = []

for orientation_idx, orientation in enumerate(ORIENTATIONS):

    for unit_idx, unit_id in enumerate(unit_ids):

        response_rows.append({

            "orientation": orientation,

            "unit_id": unit_id,

            "mean_firing_rate": (
                population_response[orientation_idx, unit_idx]
            ),

            "standardized_response": (
                population_zscore[orientation_idx, unit_idx]
            )

        })

response_df = pd.DataFrame(response_rows)

response_df.to_csv(
    OUTPUT_RESPONSE_PATH,
    index=False
)

print(
    "Population response vectors saved:",
    OUTPUT_RESPONSE_PATH
)


# ============================================================
# FIGURE 1: STANDARDIZED POPULATION RESPONSE HEATMAP
# ============================================================

print("\n========== GENERATING POPULATION RESPONSE HEATMAP ==========")

sns.set_theme(style="whitegrid")

# Sort neurons by the orientation with the highest
# standardized population response.

preferred_indices = np.argmax(
    population_zscore,
    axis=0
)

sort_order = np.lexsort((
    np.arange(n_units),
    preferred_indices
))

sorted_population = population_zscore[:, sort_order]

fig, ax = plt.subplots(
    figsize=(15, 5)
)

sns.heatmap(
    sorted_population,
    cmap="vlag",
    center=0,
    xticklabels=False,
    yticklabels=[
        f"{orientation:.0f}°"
        for orientation in ORIENTATIONS
    ],
    cbar_kws={
        "label": "Mean standardized response (z-score)"
    },
    ax=ax
)

ax.set_title(
    "Population Activity Patterns by Gabor Orientation"
)

ax.set_xlabel(
    "Neurons (grouped by preferred orientation)"
)

ax.set_ylabel(
    "Gabor orientation"
)

fig.tight_layout()

fig.savefig(
    FIGURE_RESPONSE_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Population response heatmap saved:",
    FIGURE_RESPONSE_PATH
)


# ============================================================
# FIGURE 2: NOISE CORRELATION MATRIX
# ============================================================

print("\n========== GENERATING NOISE CORRELATION HEATMAP ==========")

fig, ax = plt.subplots(
    figsize=(10, 8)
)

sns.heatmap(
    noise_correlation,
    cmap="vlag",
    center=0,
    vmin=-1,
    vmax=1,
    xticklabels=False,
    yticklabels=False,
    cbar_kws={
        "label": "Noise correlation"
    },
    ax=ax
)

ax.set_title(
    f"Noise Correlations Between {len(selected_indices)} Neurons"
)

ax.set_xlabel(
    "Selected neurons"
)

ax.set_ylabel(
    "Selected neurons"
)

fig.tight_layout()

fig.savefig(
    FIGURE_CORRELATION_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Noise correlation heatmap saved:",
    FIGURE_CORRELATION_PATH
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

print("\nMean population firing rate by orientation:")

for orientation_idx, orientation in enumerate(ORIENTATIONS):

    mean_rate = population_response[
        orientation_idx
    ].mean()

    print(
        f"{orientation:.0f}°: "
        f"{mean_rate:.4f} Hz"
    )

print("\nPopulation pattern similarity:")

print(similarity_df.round(4).to_string())

print("\nPopulation pattern distances:")

print(distance_df.round(4).to_string())

print(
    "\nMean noise correlation:",
    round(float(off_diagonal_correlations.mean()), 4)
)

print("\nSaved files:")

print(OUTPUT_RESPONSE_PATH)

print(OUTPUT_SIMILARITY_PATH)

print(OUTPUT_DISTANCE_PATH)

print(OUTPUT_CORRELATION_PATH)

print(FIGURE_RESPONSE_PATH)

print(FIGURE_CORRELATION_PATH)

print("\nNo units or trials were removed.")

print("\n========== POPULATION ACTIVITY ANALYSIS COMPLETE ==========")
