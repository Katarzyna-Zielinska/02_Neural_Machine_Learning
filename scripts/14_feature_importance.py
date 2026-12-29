
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")
FIGURES_DIR = RESULTS_DIR / "figures"

SPIKE_DATA_PATH = RESULTS_DIR / "spike_counts_gabor.npz"
SPLIT_PATH = RESULTS_DIR / "train_test_split_indices.npz"

MODEL_PATH = MODELS_DIR / "svm.joblib"

OUTPUT_IMPORTANCE = (
    RESULTS_DIR / "svm_permutation_importance.csv"
)

OUTPUT_FIGURE = (
    FIGURES_DIR / "svm_permutation_importance_top20.png"
)

RESPONSE_WINDOW = 0.200

N_REPEATS = 5
RANDOM_STATE = 42

TOP_N = 20

SCORING = "balanced_accuracy"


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

if not np.array_equal(
    np.unique(labels),
    np.array([0.0, 45.0, 90.0])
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
# BUILD TEST FEATURE MATRIX
# ============================================================

print("\n========== BUILDING TEST FEATURE MATRIX ==========")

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

X_test = X[test_indices]
y_test = labels[test_indices]

print("Test feature matrix:", X_test.shape)
print("Test target vector:", y_test.shape)


# ============================================================
# LOAD TRAINED SVM
# ============================================================

print("\n========== LOADING TRAINED SVM ==========")

model = joblib.load(MODEL_PATH)

print("SVM loaded:", MODEL_PATH)

print("Model was not retrained.")


# ============================================================
# BASELINE MODEL PERFORMANCE
# ============================================================

print("\n========== BASELINE MODEL PERFORMANCE ==========")

baseline_predictions = model.predict(X_test)

baseline_score = balanced_accuracy_score(
    y_test,
    baseline_predictions
)

print(
    f"Baseline balanced accuracy: {baseline_score:.4f}"
)


# ============================================================
# PERMUTATION FEATURE IMPORTANCE
# ============================================================

print("\n========== PERMUTATION FEATURE IMPORTANCE ==========")

print("Scoring:", SCORING)

print("Number of permutations per neuron:", N_REPEATS)

print("Number of neurons:", n_units)

print(
    "Total permutations:",
    n_units * N_REPEATS
)

print("\nCalculating permutation importance...")

importance_result = permutation_importance(
    estimator=model,
    X=X_test,
    y=y_test,
    scoring=SCORING,
    n_repeats=N_REPEATS,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

print("Permutation importance calculation complete.")


# ============================================================
# BUILD IMPORTANCE TABLE
# ============================================================

print("\n========== BUILDING IMPORTANCE TABLE ==========")

importance_df = pd.DataFrame({

    "unit_id": unit_ids,

    "importance_mean": importance_result.importances_mean,

    "importance_std": importance_result.importances_std

})

importance_df = importance_df.sort_values(
    by="importance_mean",
    ascending=False
).reset_index(drop=True)

importance_df.insert(
    0,
    "rank",
    np.arange(1, len(importance_df) + 1)
)

importance_df["importance_mean"] = (
    importance_df["importance_mean"].astype(float)
)

importance_df["importance_std"] = (
    importance_df["importance_std"].astype(float)
)

print(
    importance_df.head(TOP_N).round(6).to_string(index=False)
)


# ============================================================
# SAVE IMPORTANCE RESULTS
# ============================================================

print("\n========== SAVING IMPORTANCE RESULTS ==========")

importance_df.to_csv(
    OUTPUT_IMPORTANCE,
    index=False
)

print("Saved:", OUTPUT_IMPORTANCE)


# ============================================================
# GENERATE TOP 20 FIGURE
# ============================================================

print("\n========== GENERATING FEATURE IMPORTANCE FIGURE ==========")

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

top_features = importance_df.head(TOP_N).copy()

# Reverse order for horizontal bar chart.

top_features = top_features.iloc[::-1]

fig, ax = plt.subplots(
    figsize=(10, 8)
)

ax.barh(
    top_features["unit_id"].astype(str),
    top_features["importance_mean"],
    xerr=top_features["importance_std"],
    capsize=3
)

ax.axvline(
    x=0,
    linestyle="--",
    linewidth=1
)

ax.set_xlabel(
    "Decrease in balanced accuracy after permutation"
)

ax.set_ylabel(
    "Neuron unit ID"
)

ax.set_title(
    "SVM Permutation Feature Importance – Top 20 Neurons"
)

ax.grid(
    axis="x",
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
# IMPORTANCE SUMMARY
# ============================================================

print("\n========== IMPORTANCE SUMMARY ==========")

positive_count = int(
    np.sum(importance_df["importance_mean"] > 0)
)

zero_or_negative_count = int(
    np.sum(importance_df["importance_mean"] <= 0)
)

print("Total neurons evaluated:", n_units)

print("Neurons with positive mean importance:", positive_count)

print(
    "Neurons with zero or negative mean importance:",
    zero_or_negative_count
)

print("\nTop 10 neurons:")

print(
    importance_df.head(10).round(6).to_string(index=False)
)

print("\nHighest mean importance:")

print(
    float(importance_df["importance_mean"].max())
)

print("\nLowest mean importance:")

print(
    float(importance_df["importance_mean"].min())
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Model: SVM")

print("Number of neurons:", n_units)

print("Test samples:", len(y_test))

print("Baseline balanced accuracy:", round(baseline_score, 4))

print("Permutations per neuron:", N_REPEATS)

print("Scoring:", SCORING)

print("\nSaved files:")

print(OUTPUT_IMPORTANCE)

print(OUTPUT_FIGURE)

print("\nNo model was retrained.")

print("\nNo neurons or trials were removed.")

print("\n========== FEATURE IMPORTANCE COMPLETE ==========")
