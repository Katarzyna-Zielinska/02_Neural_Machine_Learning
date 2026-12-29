
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")
FIGURES_DIR = RESULTS_DIR / "figures"

SPIKE_DATA_PATH = RESULTS_DIR / "spike_counts_gabor.npz"
SPLIT_PATH = RESULTS_DIR / "train_test_split_indices.npz"

MODEL_PATHS = {
    "Logistic Regression": (
        MODELS_DIR / "logistic_regression.joblib"
    ),
    "Random Forest": (
        MODELS_DIR / "random_forest.joblib"
    ),
    "SVM": (
        MODELS_DIR / "svm.joblib"
    )
}

OUTPUT_METRICS = (
    RESULTS_DIR / "model_evaluation_metrics.csv"
)

OUTPUT_REPORT = (
    RESULTS_DIR / "model_classification_report.csv"
)

OUTPUT_PREDICTIONS = (
    RESULTS_DIR / "model_evaluation_predictions.csv"
)

OUTPUT_CONFUSION_MATRIX = (
    FIGURES_DIR / "model_confusion_matrices.png"
)

RESPONSE_WINDOW = 0.200

CLASS_LABELS = [0.0, 45.0, 90.0]

CLASS_NAMES = [
    "0°",
    "45°",
    "90°"
]


# ============================================================
# LOAD DATA
# ============================================================

print("\n========== LOADING DATA ==========")

for path in [
    SPIKE_DATA_PATH,
    SPLIT_PATH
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
print("Number of units:", len(unit_ids))
print("Number of trials:", len(labels))
print("Training samples:", len(train_indices))
print("Test samples:", len(test_indices))


# ============================================================
# VALIDATE DATA AND SPLIT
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

if np.any(spike_counts < 0):
    raise ValueError(
        "Negative spike counts detected."
    )

if not np.array_equal(
    np.unique(labels),
    np.array(CLASS_LABELS)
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

if len(test_indices) == 0:
    raise ValueError(
        "Test set is empty."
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

# Only the reserved test indices are selected here.

X_test = X[test_indices]
y_test = labels[test_indices]

print("Test feature matrix:", X_test.shape)
print("Test target vector:", y_test.shape)

print("\nTest class distribution:")

for orientation in CLASS_LABELS:
    count = int(
        np.sum(y_test == orientation)
    )

    print(
        f"{orientation:.0f}°: {count}"
    )


# ============================================================
# LOAD TRAINED MODELS
# ============================================================

print("\n========== LOADING TRAINED MODELS ==========")

models = {}

for model_name, model_path in MODEL_PATHS.items():

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    models[model_name] = joblib.load(model_path)

    print(
        f"{model_name}: loaded from {model_path}"
    )


# ============================================================
# MODEL EVALUATION
# ============================================================

print("\n========== MODEL EVALUATION ==========")

metrics_rows = []
report_rows = []
prediction_rows = []
confusion_matrices = {}

for model_name, model in models.items():

    print(f"\n--- {model_name} ---")

    # Predict using the previously trained model.
    # No fitting or retraining is performed.

    y_pred = model.predict(X_test)

    if len(y_pred) != len(y_test):
        raise ValueError(
            f"Prediction count mismatch for {model_name}."
        )

    # --------------------------------------------------------
    # GLOBAL METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        y_pred
    )

    precision_macro = precision_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    metrics_rows.append({

        "model": model_name,

        "accuracy": accuracy,

        "balanced_accuracy": balanced_accuracy,

        "precision_macro": precision_macro,

        "recall_macro": recall_macro,

        "f1_macro": f1_macro,

        "test_samples": len(y_test)

    })

    print(f"Accuracy: {accuracy:.4f}")

    print(
        f"Balanced accuracy: {balanced_accuracy:.4f}"
    )

    print(
        f"Precision macro: {precision_macro:.4f}"
    )

    print(
        f"Recall macro: {recall_macro:.4f}"
    )

    print(
        f"F1 macro: {f1_macro:.4f}"
    )

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    for class_name, class_metrics in report.items():

        if not isinstance(class_metrics, dict):
            continue

        report_rows.append({

            "model": model_name,

            "class": class_name,

            "precision": class_metrics["precision"],

            "recall": class_metrics["recall"],

            "f1_score": class_metrics["f1-score"],

            "support": class_metrics["support"]

        })

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=CLASS_LABELS,
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=CLASS_LABELS
    )

    confusion_matrices[model_name] = cm

    print("Confusion matrix:")

    print(cm)

    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    for trial_index, true_label, predicted_label in zip(
        test_indices,
        y_test,
        y_pred
    ):

        prediction_rows.append({

            "model": model_name,

            "trial_index": int(trial_index),

            "true_orientation": float(true_label),

            "predicted_orientation": float(predicted_label),

            "correct": bool(
                true_label == predicted_label
            )

        })


# ============================================================
# SAVE GLOBAL METRICS
# ============================================================

print("\n========== SAVING MODEL METRICS ==========")

metrics_df = pd.DataFrame(metrics_rows)

metrics_df.to_csv(
    OUTPUT_METRICS,
    index=False
)

print(
    metrics_df.round(4).to_string(index=False)
)

print("Saved:", OUTPUT_METRICS)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

print("\n========== SAVING CLASSIFICATION REPORT ==========")

report_df = pd.DataFrame(report_rows)

report_df.to_csv(
    OUTPUT_REPORT,
    index=False
)

print("Saved:", OUTPUT_REPORT)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

print("\n========== SAVING PREDICTIONS ==========")

predictions_df = pd.DataFrame(prediction_rows)

predictions_df.to_csv(
    OUTPUT_PREDICTIONS,
    index=False
)

print("Saved:", OUTPUT_PREDICTIONS)


# ============================================================
# PLOT CONFUSION MATRICES
# ============================================================

print("\n========== GENERATING CONFUSION MATRICES ==========")

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 4.8)
)

for ax, (model_name, cm) in zip(
    axes,
    confusion_matrices.items()
):

    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    ax.set_title(model_name)

    ax.set_xlabel("Predicted orientation")

    ax.set_ylabel("True orientation")

    ax.set_xticks(
        np.arange(len(CLASS_NAMES))
    )

    ax.set_yticks(
        np.arange(len(CLASS_NAMES))
    )

    ax.set_xticklabels(CLASS_NAMES)

    ax.set_yticklabels(CLASS_NAMES)

    # Display numerical values in each cell.

    threshold = cm.max() / 2.0

    for i in range(cm.shape[0]):

        for j in range(cm.shape[1]):

            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > threshold
                    else "black"
                )
            )

    fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

fig.suptitle(
    "Confusion Matrices – Gabor Orientation Decoding",
    fontsize=13
)

fig.tight_layout()

fig.savefig(
    OUTPUT_CONFUSION_MATRIX,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Confusion matrices saved:",
    OUTPUT_CONFUSION_MATRIX
)


# ============================================================
# BEST MODEL
# ============================================================

print("\n========== BEST MODEL ON TEST SET ==========")

best_row = metrics_df.loc[
    metrics_df["accuracy"].idxmax()
]

print("Best model:", best_row["model"])

print(
    "Accuracy:",
    round(float(best_row["accuracy"]), 4)
)

print(
    "Balanced accuracy:",
    round(float(best_row["balanced_accuracy"]), 4)
)

print(
    "Macro F1:",
    round(float(best_row["f1_macro"]), 4)
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Number of test samples:", len(y_test))

print("Number of neurons:", n_units)

print("Number of models evaluated:", len(models))

print("\nTest set metrics:")

print(
    metrics_df.round(4).to_string(index=False)
)

print("\nSaved files:")

print(OUTPUT_METRICS)

print(OUTPUT_REPORT)

print(OUTPUT_PREDICTIONS)

print(OUTPUT_CONFUSION_MATRIX)

print("\nModels were loaded from disk.")

print("No model was retrained.")

print("The test set was used only for evaluation.")

print("\n========== MODEL EVALUATION COMPLETE ==========")
