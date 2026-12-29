
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import norm
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")
FIGURES_DIR = RESULTS_DIR / "figures"

SPIKE_DATA_PATH = RESULTS_DIR / "spike_counts_gabor.npz"
SPLIT_PATH = RESULTS_DIR / "train_test_split_indices.npz"

MODEL_PATH = MODELS_DIR / "svm.joblib"

N_PERMUTATIONS = 500
RANDOM_STATE = 42

RESPONSE_WINDOW = 0.200
CHANCE_LEVEL = 1.0 / 3.0
CONFIDENCE_LEVEL = 0.95

OUTPUT_NULL_DISTRIBUTION = (
    RESULTS_DIR / "permutation_test_null_distribution.csv"
)

OUTPUT_SUMMARY = (
    RESULTS_DIR / "statistical_validation_summary.csv"
)

OUTPUT_CONFIG = (
    RESULTS_DIR / "statistical_validation_config.csv"
)

OUTPUT_FIGURE = (
    FIGURES_DIR / "permutation_test_distribution.png"
)


# ============================================================
# LOAD DATA
# ============================================================

print("\n========== LOADING DATA ==========")

for path in [
    SPIKE_DATA_PATH,
    SPLIT_PATH,
    MODEL_PATH
]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

data = np.load(SPIKE_DATA_PATH)

spike_counts = data["spike_counts"]
unit_ids = data["unit_ids"]
labels = data["labels"].astype(float)

split_data = np.load(SPLIT_PATH)

train_indices = split_data["train_indices"]
test_indices = split_data["test_indices"]

print("Spike count matrix:", spike_counts.shape)
print("Number of neurons:", len(unit_ids))
print("Number of trials:", len(labels))

print("Training samples:", len(train_indices))
print("Test samples:", len(test_indices))

print("Number of permutations:", N_PERMUTATIONS)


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
        "Number of neurons does not match unit IDs."
    )

if np.any(spike_counts < 0):
    raise ValueError(
        "Negative spike counts detected."
    )

expected_classes = np.array([0.0, 45.0, 90.0])

if not np.array_equal(
    np.unique(labels),
    expected_classes
):
    raise ValueError(
        "Unexpected orientation classes."
    )

all_indices = np.concatenate([
    train_indices,
    test_indices
])

if len(np.unique(all_indices)) != n_trials:
    raise ValueError(
        "Training and test indices overlap or contain duplicates."
    )

if not np.array_equal(
    np.sort(all_indices),
    np.arange(n_trials)
):
    raise ValueError(
        "Train-test indices do not cover all trials."
    )

print("Data validation successful.")


# ============================================================
# BUILD FEATURE MATRIX
# ============================================================

print("\n========== BUILDING FEATURE MATRIX ==========")

# One observation = one Gabor presentation.
# One feature = firing rate of one neuron.

X = (
    spike_counts.sum(axis=2) / RESPONSE_WINDOW
)

if X.shape != (n_trials, n_units):
    raise ValueError(
        "Unexpected feature matrix shape."
    )

if not np.all(np.isfinite(X)):
    raise ValueError(
        "Non-finite values detected in feature matrix."
    )

X_train = X[train_indices]
X_test = X[test_indices]

y_train = labels[train_indices]
y_test = labels[test_indices]

print("Training feature matrix:", X_train.shape)
print("Test feature matrix:", X_test.shape)

print("\nTraining class distribution:")

for orientation in expected_classes:
    print(
        f"{orientation:.0f}°:",
        int(np.sum(y_train == orientation))
    )

print("\nTest class distribution:")

for orientation in expected_classes:
    print(
        f"{orientation:.0f}°:",
        int(np.sum(y_test == orientation))
    )


# ============================================================
# LOAD ORIGINAL SVM
# ============================================================

print("\n========== LOADING TRAINED SVM ==========")

original_model = joblib.load(MODEL_PATH)

print("SVM loaded:", MODEL_PATH)


# ============================================================
# OBSERVED MODEL PERFORMANCE
# ============================================================

print("\n========== OBSERVED MODEL PERFORMANCE ==========")

observed_predictions = original_model.predict(X_test)

observed_accuracy = accuracy_score(
    y_test,
    observed_predictions
)

observed_balanced_accuracy = balanced_accuracy_score(
    y_test,
    observed_predictions
)

print(
    f"Observed accuracy: {observed_accuracy:.4f}"
)

print(
    "Observed balanced accuracy:",
    f"{observed_balanced_accuracy:.4f}"
)

print(
    "Chance-level accuracy:",
    f"{CHANCE_LEVEL:.4f}"
)


# ============================================================
# WILSON CONFIDENCE INTERVAL
# ============================================================

print("\n========== WILSON CONFIDENCE INTERVAL ==========")


def wilson_confidence_interval(
    successes,
    total,
    confidence_level=0.95
):

    if total <= 0:
        raise ValueError(
            "Total number of observations must be positive."
        )

    z = norm.ppf(
        1 - (1 - confidence_level) / 2
    )

    proportion = successes / total

    denominator = 1 + z**2 / total

    center = (
        proportion + z**2 / (2 * total)
    ) / denominator

    margin = (
        z
        * np.sqrt(
            proportion * (1 - proportion) / total
            + z**2 / (4 * total**2)
        )
        / denominator
    )

    lower = max(0.0, center - margin)

    upper = min(1.0, center + margin)

    return lower, upper


correct_predictions = int(
    np.sum(observed_predictions == y_test)
)

ci_lower, ci_upper = wilson_confidence_interval(
    successes=correct_predictions,
    total=len(y_test),
    confidence_level=CONFIDENCE_LEVEL
)

print("Correct predictions:", correct_predictions)

print("Total test samples:", len(y_test))

print(
    f"{CONFIDENCE_LEVEL * 100:.0f}% Wilson CI: "
    f"[{ci_lower:.4f}, {ci_upper:.4f}]"
)


# ============================================================
# PERMUTATION TEST
# ============================================================

print("\n========== PERMUTATION TEST ==========")

print("Permutation strategy: shuffle training labels")

print("Test labels remain unchanged.")

print("SVM parameters are preserved.")

print("Model preprocessing is refitted within each permutation.")

rng = np.random.default_rng(RANDOM_STATE)

permutation_accuracies = np.empty(
    N_PERMUTATIONS,
    dtype=float
)

for permutation_idx in range(N_PERMUTATIONS):

    # Shuffle training labels while preserving
    # their original class frequencies.

    permuted_y_train = rng.permutation(y_train)

    # Clone the original trained estimator.
    # This preserves its model configuration
    # without carrying over fitted parameters.

    permuted_model = clone(original_model)

    # Train using permuted labels.

    permuted_model.fit(
        X_train,
        permuted_y_train
    )

    # Evaluate against the original test labels.

    permuted_predictions = permuted_model.predict(
        X_test
    )

    permutation_accuracy = accuracy_score(
        y_test,
        permuted_predictions
    )

    permutation_accuracies[permutation_idx] = (
        permutation_accuracy
    )

    completed = permutation_idx + 1

    if completed % 25 == 0 or completed == N_PERMUTATIONS:

        print(
            f"Completed {completed}/{N_PERMUTATIONS} "
            f"permutations"
        )


# ============================================================
# PERMUTATION NULL DISTRIBUTION
# ============================================================

print("\n========== PERMUTATION NULL DISTRIBUTION ==========")

null_mean = float(
    np.mean(permutation_accuracies)
)

null_std = float(
    np.std(permutation_accuracies, ddof=1)
)

null_median = float(
    np.median(permutation_accuracies)
)

null_95_percentile = float(
    np.percentile(permutation_accuracies, 95)
)

null_99_percentile = float(
    np.percentile(permutation_accuracies, 99)
)

print("Null mean:", round(null_mean, 4))

print("Null standard deviation:", round(null_std, 4))

print("Null median:", round(null_median, 4))

print(
    "Null 95th percentile:",
    round(null_95_percentile, 4)
)

print(
    "Null 99th percentile:",
    round(null_99_percentile, 4)
)


# ============================================================
# EMPIRICAL P-VALUE
# ============================================================

print("\n========== EMPIRICAL P-VALUE ==========")

extreme_count = int(
    np.sum(
        permutation_accuracies >= observed_accuracy
    )
)

p_value = (
    extreme_count + 1
) / (
    N_PERMUTATIONS + 1
)

print("Permutations >= observed accuracy:", extreme_count)

print("Number of permutations:", N_PERMUTATIONS)

print("Empirical p-value:", round(p_value, 6))

if p_value < 0.05:

    significance = "statistically significant"

else:

    significance = "not statistically significant"

print("Result:", significance)

ALPHA = 0.05


# ============================================================
# SAVE NULL DISTRIBUTION
# ============================================================

print("\n========== SAVING NULL DISTRIBUTION ==========")

null_df = pd.DataFrame({

    "permutation": np.arange(
        1,
        N_PERMUTATIONS + 1
    ),

    "accuracy": permutation_accuracies

})

null_df.to_csv(
    OUTPUT_NULL_DISTRIBUTION,
    index=False
)

print(
    "Saved:",
    OUTPUT_NULL_DISTRIBUTION
)


# ============================================================
# SAVE STATISTICAL SUMMARY
# ============================================================

print("\n========== SAVING STATISTICAL SUMMARY ==========")

summary_df = pd.DataFrame([{

    "model": "SVM",

    "observed_accuracy": observed_accuracy,

    "observed_balanced_accuracy": observed_balanced_accuracy,

    "chance_level": CHANCE_LEVEL,

    "correct_predictions": correct_predictions,

    "test_samples": len(y_test),

    "confidence_level": CONFIDENCE_LEVEL,

    "wilson_ci_lower": ci_lower,

    "wilson_ci_upper": ci_upper,

    "permutation_count": N_PERMUTATIONS,

    "permutation_null_mean": null_mean,

    "permutation_null_std": null_std,

    "permutation_null_median": null_median,

    "permutation_null_95th_percentile": null_95_percentile,

    "permutation_null_99th_percentile": null_99_percentile,

    "extreme_permutations": extreme_count,

    "empirical_p_value": p_value,

    "significance_level": ALPHA,

    "statistically_significant": p_value < ALPHA

}])

summary_df.to_csv(
    OUTPUT_SUMMARY,
    index=False
)

print(
    summary_df.round(6).to_string(index=False)
)

print(
    "Saved:",
    OUTPUT_SUMMARY
)


# ============================================================
# SAVE CONFIGURATION
# ============================================================

print("\n========== SAVING CONFIGURATION ==========")

config_df = pd.DataFrame({

    "parameter": [

        "model",

        "permutation_method",

        "number_of_permutations",

        "random_state",

        "training_samples",

        "test_samples",

        "number_of_neurons",

        "number_of_classes",

        "chance_level",

        "confidence_interval",

        "confidence_interval_method",

        "significance_threshold",

        "test_labels_permuted",

        "training_labels_permuted"

    ],

    "value": [

        "Support Vector Machine",

        "Training-label permutation test",

        N_PERMUTATIONS,

        RANDOM_STATE,

        len(y_train),

        len(y_test),

        n_units,

        len(expected_classes),

        CHANCE_LEVEL,

        CONFIDENCE_LEVEL,

        "Wilson score interval",

        ALPHA,

        False,

        True

    ]

})

config_df.to_csv(
    OUTPUT_CONFIG,
    index=False
)

print("Saved:", OUTPUT_CONFIG)


# ============================================================
# PERMUTATION DISTRIBUTION FIGURE
# ============================================================

print("\n========== GENERATING PERMUTATION FIGURE ==========")

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.hist(
    permutation_accuracies,
    bins=25,
    edgecolor="black",
    alpha=0.75
)

ax.axvline(
    observed_accuracy,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Observed accuracy = {observed_accuracy:.3f}"
)

ax.axvline(
    CHANCE_LEVEL,
    color="green",
    linestyle=":",
    linewidth=2,
    label=f"Chance level = {CHANCE_LEVEL:.3f}"
)

ax.axvline(
    null_95_percentile,
    color="orange",
    linestyle="-.",
    linewidth=1.5,
    label=f"Null 95th percentile = {null_95_percentile:.3f}"
)

ax.set_xlabel("Accuracy")

ax.set_ylabel("Number of permutations")

ax.set_title(
    "Permutation Test – SVM Gabor Orientation Decoding"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.3
)

fig.tight_layout()

fig.savefig(
    OUTPUT_FIGURE,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Figure saved:", OUTPUT_FIGURE)


# ============================================================
# FINAL INTERPRETATION
# ============================================================

print("\n========== FINAL STATISTICAL INTERPRETATION ==========")

print(
    f"Observed SVM accuracy: {observed_accuracy:.4f}"
)

print(
    f"95% Wilson CI: [{ci_lower:.4f}, {ci_upper:.4f}]"
)

print(
    f"Permutation null mean: {null_mean:.4f}"
)

print(
    f"Permutation null 95th percentile: "
    f"{null_95_percentile:.4f}"
)

print(
    f"Empirical p-value: {p_value:.6f}"
)

if p_value < ALPHA:

    print(
        "Conclusion: observed accuracy exceeds the "
        "permutation null distribution at alpha = 0.05."
    )

else:

    print(
        "Conclusion: the permutation test did not "
        "demonstrate statistical significance at alpha = 0.05."
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Model: SVM")

print("Training samples:", len(y_train))

print("Test samples:", len(y_test))

print("Neurons:", n_units)

print("Permutations:", N_PERMUTATIONS)

print("Observed accuracy:", round(observed_accuracy, 4))

print("Chance level:", round(CHANCE_LEVEL, 4))

print("Empirical p-value:", round(p_value, 6))

print("Statistically significant:", p_value < ALPHA)

print("\nSaved files:")

print(OUTPUT_NULL_DISTRIBUTION)

print(OUTPUT_SUMMARY)

print(OUTPUT_CONFIG)

print(OUTPUT_FIGURE)

print("\nOriginal test labels were not permuted.")

print("No additional analysis modules were created.")

print("\n========== STATISTICAL VALIDATION COMPLETE ==========")
