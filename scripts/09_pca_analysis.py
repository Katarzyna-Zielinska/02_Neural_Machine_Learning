
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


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

RANDOM_STATE = 42

OUTPUT_VARIANCE_PATH = (
    RESULTS_DIR / "pca_explained_variance.csv"
)

OUTPUT_SCORES_PATH = (
    RESULTS_DIR / "pca_trial_scores.csv"
)

OUTPUT_LOADINGS_PATH = (
    RESULTS_DIR / "pca_neuron_loadings.csv"
)

OUTPUT_SUMMARY_PATH = (
    RESULTS_DIR / "pca_summary.csv"
)

FIGURE_VARIANCE_PATH = (
    FIGURES_DIR / "pca_explained_variance.png"
)

FIGURE_SCATTER_PATH = (
    FIGURES_DIR / "pca_population_projection.png"
)

FIGURE_LOADINGS_PATH = (
    FIGURES_DIR / "pca_neuron_loadings.png"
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
# BUILD TRIAL-LEVEL FIRING RATE MATRIX
# ============================================================

print("\n========== BUILDING FIRING RATE MATRIX ==========")

trial_firing_rates = (
    spike_counts.sum(axis=2) / RESPONSE_WINDOW
)

if trial_firing_rates.shape != (n_trials, n_units):
    raise ValueError(
        "Unexpected firing rate matrix shape."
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
# STANDARDIZE NEURONAL FEATURES
# ============================================================

print("\n========== STANDARDIZING NEURONAL FEATURES ==========")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    trial_firing_rates
)

if not np.all(np.isfinite(X_scaled)):
    raise ValueError(
        "Non-finite values detected after standardization."
    )

print("Standardized matrix:", X_scaled.shape)

print(
    "Mean standardized feature value:",
    round(float(X_scaled.mean()), 8)
)

print(
    "Mean feature variance:",
    round(float(X_scaled.var(axis=0).mean()), 6)
)


# ============================================================
# PCA
# ============================================================

print("\n========== RUNNING PCA ==========")

pca = PCA(
    svd_solver="full"
)

X_pca = pca.fit_transform(
    X_scaled
)

explained_variance = pca.explained_variance_ratio_

cumulative_variance = np.cumsum(
    explained_variance
)

n_components_80 = int(
    np.searchsorted(
        cumulative_variance,
        0.80
    ) + 1
)

n_components_90 = int(
    np.searchsorted(
        cumulative_variance,
        0.90
    ) + 1
)

n_components_95 = int(
    np.searchsorted(
        cumulative_variance,
        0.95
    ) + 1
)

print("PCA completed.")

print("PCA score matrix:", X_pca.shape)

print(
    "Variance explained by PC1:",
    round(float(explained_variance[0] * 100), 4),
    "%"
)

print(
    "Variance explained by PC2:",
    round(float(explained_variance[1] * 100), 4),
    "%"
)

print(
    "Cumulative variance PC1-PC2:",
    round(float(cumulative_variance[1] * 100), 4),
    "%"
)

print(
    "Components for 80% variance:",
    n_components_80
)

print(
    "Components for 90% variance:",
    n_components_90
)

print(
    "Components for 95% variance:",
    n_components_95
)


# ============================================================
# SAVE EXPLAINED VARIANCE
# ============================================================

print("\n========== SAVING EXPLAINED VARIANCE ==========")

variance_df = pd.DataFrame({

    "component": np.arange(
        1,
        len(explained_variance) + 1
    ),

    "explained_variance_ratio": explained_variance,

    "explained_variance_percent": (
        explained_variance * 100
    ),

    "cumulative_variance_ratio": cumulative_variance,

    "cumulative_variance_percent": (
        cumulative_variance * 100
    )

})

variance_df.to_csv(
    OUTPUT_VARIANCE_PATH,
    index=False
)

print(
    "Explained variance saved:",
    OUTPUT_VARIANCE_PATH
)


# ============================================================
# SAVE TRIAL PCA SCORES
# ============================================================

print("\n========== SAVING PCA SCORES ==========")

scores_df = pd.DataFrame({

    "trial_index": np.arange(n_trials),

    "orientation": labels,

    "PC1": X_pca[:, 0],

    "PC2": X_pca[:, 1],

    "PC3": X_pca[:, 2]

})

scores_df.to_csv(
    OUTPUT_SCORES_PATH,
    index=False
)

print(
    "Trial PCA scores saved:",
    OUTPUT_SCORES_PATH
)


# ============================================================
# SAVE NEURON LOADINGS
# ============================================================

print("\n========== SAVING PCA LOADINGS ==========")

# Components contain the coefficients describing
# each neuron's contribution to each principal component.

loadings = pca.components_.T

loadings_df = pd.DataFrame({

    "unit_id": unit_ids,

    "PC1_loading": loadings[:, 0],

    "PC2_loading": loadings[:, 1],

    "PC3_loading": loadings[:, 2],

    "PC1_absolute_loading": np.abs(loadings[:, 0]),

    "PC2_absolute_loading": np.abs(loadings[:, 1]),

    "PC3_absolute_loading": np.abs(loadings[:, 2])

})

loadings_df.to_csv(
    OUTPUT_LOADINGS_PATH,
    index=False
)

print(
    "Neuron loadings saved:",
    OUTPUT_LOADINGS_PATH
)


# ============================================================
# PCA SUMMARY
# ============================================================

print("\n========== PCA SUMMARY ==========")

summary_df = pd.DataFrame({

    "metric": [

        "number_of_trials",

        "number_of_neurons",

        "number_of_components",

        "PC1_explained_variance_percent",

        "PC2_explained_variance_percent",

        "PC1_PC2_cumulative_variance_percent",

        "components_for_80_percent",

        "components_for_90_percent",

        "components_for_95_percent"

    ],

    "value": [

        n_trials,

        n_units,

        len(explained_variance),

        explained_variance[0] * 100,

        explained_variance[1] * 100,

        cumulative_variance[1] * 100,

        n_components_80,

        n_components_90,

        n_components_95

    ]

})

summary_df.to_csv(
    OUTPUT_SUMMARY_PATH,
    index=False
)

print(
    summary_df.to_string(index=False)
)


# ============================================================
# FIGURE 1: EXPLAINED VARIANCE
# ============================================================

print("\n========== GENERATING EXPLAINED VARIANCE FIGURE ==========")

sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(
    figsize=(10, 6)
)

n_display = min(
    30,
    len(explained_variance)
)

components = np.arange(
    1,
    n_display + 1
)

ax.bar(
    components,
    explained_variance[:n_display] * 100,
    alpha=0.75,
    label="Individual variance"
)

ax.plot(
    components,
    cumulative_variance[:n_display] * 100,
    marker="o",
    linewidth=2,
    label="Cumulative variance"
)

ax.axhline(
    80,
    linestyle="--",
    linewidth=1,
    label="80% threshold"
)

ax.axhline(
    90,
    linestyle=":",
    linewidth=1,
    label="90% threshold"
)

ax.set_title(
    "PCA Explained Variance"
)

ax.set_xlabel(
    "Principal component"
)

ax.set_ylabel(
    "Explained variance (%)"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_VARIANCE_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Explained variance figure saved:",
    FIGURE_VARIANCE_PATH
)


# ============================================================
# FIGURE 2: POPULATION PROJECTION PC1 VS PC2
# ============================================================

print("\n========== GENERATING PCA POPULATION PROJECTION ==========")

fig, ax = plt.subplots(
    figsize=(10, 8)
)

for orientation in ORIENTATIONS:

    mask = labels == orientation

    ax.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        alpha=0.35,
        s=15,
        label=f"{orientation:.0f}°"
    )

ax.set_title(
    "Neural Population Activity in PCA Space"
)

ax.set_xlabel(
    f"PC1 ({explained_variance[0] * 100:.2f}% variance)"
)

ax.set_ylabel(
    f"PC2 ({explained_variance[1] * 100:.2f}% variance)"
)

ax.legend(
    title="Gabor orientation"
)

fig.tight_layout()

fig.savefig(
    FIGURE_SCATTER_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "PCA population projection saved:",
    FIGURE_SCATTER_PATH
)


# ============================================================
# FIGURE 3: NEURON LOADINGS
# ============================================================

print("\n========== GENERATING PCA LOADING FIGURE ==========")

fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(15, 5)
)

loading_columns = [
    "PC1_loading",
    "PC2_loading",
    "PC3_loading"
]

for ax, column in zip(
    axes,
    loading_columns
):

    sns.histplot(
        loadings_df[column],
        bins=30,
        kde=True,
        ax=ax
    )

    ax.set_title(
        column.replace("_", " ")
    )

    ax.set_xlabel(
        "Loading value"
    )

    ax.set_ylabel(
        "Number of neurons"
    )

fig.suptitle(
    "Distribution of Neuronal PCA Loadings",
    fontsize=14
)

fig.tight_layout()

FIGURE_LOADINGS_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

fig.savefig(
    FIGURE_LOADINGS_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "PCA loading figure saved:",
    FIGURE_LOADINGS_PATH
)


# ============================================================
# TOP NEURONS BY ABSOLUTE LOADING
# ============================================================

print("\n========== TOP NEURONS BY PCA CONTRIBUTION ==========")

for component in ["PC1", "PC2", "PC3"]:

    column = f"{component}_absolute_loading"

    top_neurons = loadings_df.nlargest(
        10,
        column
    )[
        ["unit_id", f"{component}_loading", column]
    ]

    print(f"\nTop 10 neurons for {component}:")

    print(
        top_neurons.round(5).to_string(index=False)
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Number of neurons:", n_units)

print("Number of trials:", n_trials)

print("Number of PCA components:", len(explained_variance))

print(
    "PC1 variance:",
    round(float(explained_variance[0] * 100), 4),
    "%"
)

print(
    "PC2 variance:",
    round(float(explained_variance[1] * 100), 4),
    "%"
)

print(
    "PC1 + PC2 variance:",
    round(float(cumulative_variance[1] * 100), 4),
    "%"
)

print("Components for 80%:", n_components_80)

print("Components for 90%:", n_components_90)

print("Components for 95%:", n_components_95)

print("\nSaved files:")

print(OUTPUT_VARIANCE_PATH)

print(OUTPUT_SCORES_PATH)

print(OUTPUT_LOADINGS_PATH)

print(OUTPUT_SUMMARY_PATH)

print(FIGURE_VARIANCE_PATH)

print(FIGURE_SCATTER_PATH)

print(FIGURE_LOADINGS_PATH)

print("\nNo units or trials were removed.")

print("\n========== PCA ANALYSIS COMPLETE ==========")
