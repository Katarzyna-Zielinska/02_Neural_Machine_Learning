
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")

SPIKE_DATA_PATH = RESULTS_DIR / "spike_counts_gabor.npz"
SPLIT_PATH = RESULTS_DIR / "train_test_split_indices.npz"

RANDOM_STATE = 42

BIN_WIDTH = 0.050

ORIENTATIONS = [0.0, 45.0, 90.0]

BIN_LABELS = [
    "0-50 ms",
    "50-100 ms",
    "100-150 ms",
    "150-200 ms"
]

OUTPUT_METRICS_PATH = (
    RESULTS_DIR / "temporal_decoding_metrics.csv"
)

OUTPUT_PREDICTIONS_PATH = (
    RESULTS_DIR / "temporal_decoding_predictions.csv"
)

OUTPUT_SUMMARY_PATH = (
    RESULTS_DIR / "temporal_decoding_summary.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("\n========== LOADING DATA ==========")

if not SPIKE_DATA_PATH.exists():
    raise FileNotFoundError(SPIKE_DATA_PATH)

if not SPLIT_PATH.exists():
    raise FileNotFoundError(SPLIT_PATH)

data = np.load(SPIKE_DATA_PATH)

spike_counts = data["spike_counts"]
unit_ids = data["unit_ids"]
labels = data["labels"]

split_data = np.load(SPLIT_PATH)

train_indices = split_data["train_indices"]
test_indices = split_data["test_indices"]

print("Spike count matrix:", spike_counts.shape)
print("Number of units:", len(unit_ids))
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
        "Number of units does not match unit IDs."
    )

if n_bins != len(BIN_LABELS):
    raise ValueError(
        "Unexpected number of time bins."
    )

if np.any(spike_counts < 0):
    raise ValueError(
        "Negative spike counts detected."
    )

if not np.array_equal(
    np.unique(labels),
    np.array(ORIENTATIONS)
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

if len(train_indices) == 0 or len(test_indices) == 0:
    raise ValueError(
        "Empty training or test set."
    )

y_train = labels[train_indices].astype(float)
y_test = labels[test_indices].astype(float)

if not np.array_equal(
    np.unique(y_train),
    np.array(ORIENTATIONS)
):
    raise ValueError(
        "Training set is missing an orientation class."
    )

if not np.array_equal(
    np.unique(y_test),
    np.array(ORIENTATIONS)
):
    raise ValueError(
        "Test set is missing an orientation class."
    )

print("Data validation successful.")
print("Number of time bins:", n_bins)
print("Number of orientations:", len(ORIENTATIONS))


# ============================================================
# DEFINE MODELS
# ============================================================

def create_models():

    return {

        "Logistic Regression": Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ]),

        "Random Forest": Pipeline([
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]),

        "SVM": Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ])

    }


# ============================================================
# TEMPORAL DECODING
# ============================================================

print("\n========== STARTING TEMPORAL DECODING ==========")

metric_rows = []
prediction_rows = []

for bin_idx, bin_label in enumerate(BIN_LABELS):

    print("\n============================================")
    print(f"TIME WINDOW: {bin_label}")
    print("============================================")

    # Extract the activity of all neurons
    # within the current 50 ms interval.

    X_bin = (
        spike_counts[:, :, bin_idx] / BIN_WIDTH
    )

    if X_bin.shape != (n_trials, n_units):
        raise ValueError(
            "Unexpected temporal feature matrix shape."
        )

    if not np.all(np.isfinite(X_bin)):
        raise ValueError(
            "Non-finite values in temporal feature matrix."
        )

    X_train = X_bin[train_indices]
    X_test = X_bin[test_indices]

    print("Training matrix:", X_train.shape)
    print("Test matrix:", X_test.shape)

    models = create_models()

    for model_name, model in models.items():

        print(f"\n--- {model_name} ---")

        # Fit only on the training data.

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        balanced_accuracy = balanced_accuracy_score(
            y_test,
            predictions
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro"
        )

        metric_rows.append({

            "time_window": bin_label,

            "bin_index": bin_idx + 1,

            "model": model_name,

            "accuracy": accuracy,

            "balanced_accuracy": balanced_accuracy,

            "macro_f1": macro_f1,

            "training_samples": len(train_indices),

            "test_samples": len(test_indices),

            "number_of_features": n_units

        })

        print(
            f"Accuracy: {accuracy:.4f}"
        )

        print(
            f"Balanced accuracy: {balanced_accuracy:.4f}"
        )

        print(
            f"Macro F1-score: {macro_f1:.4f}"
        )

        # Store individual predictions.

        for position, trial_index in enumerate(test_indices):

            prediction_rows.append({

                "time_window": bin_label,

                "bin_index": bin_idx + 1,

                "model": model_name,

                "trial_index": int(trial_index),

                "true_orientation": y_test[position],

                "predicted_orientation": predictions[position],

                "correct": bool(
                    y_test[position] == predictions[position]
                )

            })


# ============================================================
# SAVE TEMPORAL DECODING METRICS
# ============================================================

print("\n========== SAVING TEMPORAL METRICS ==========")

metrics_df = pd.DataFrame(metric_rows)

metrics_df.to_csv(
    OUTPUT_METRICS_PATH,
    index=False
)

print(
    metrics_df.round(4).to_string(index=False)
)

print(
    "Temporal metrics saved:",
    OUTPUT_METRICS_PATH
)


# ============================================================
# SAVE TEMPORAL PREDICTIONS
# ============================================================

print("\n========== SAVING TEMPORAL PREDICTIONS ==========")

predictions_df = pd.DataFrame(
    prediction_rows
)

predictions_df.to_csv(
    OUTPUT_PREDICTIONS_PATH,
    index=False
)

print(
    "Temporal predictions saved:",
    OUTPUT_PREDICTIONS_PATH
)

print(
    "Number of prediction records:",
    len(predictions_df)
)


# ============================================================
# TEMPORAL DECODING SUMMARY
# ============================================================

print("\n========== TEMPORAL DECODING SUMMARY ==========")

summary_df = (
    metrics_df
    .groupby("time_window", sort=False)
    .agg(
        mean_accuracy=("accuracy", "mean"),
        best_accuracy=("accuracy", "max"),
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
        mean_macro_f1=("macro_f1", "mean")
    )
    .reset_index()
)

print(
    summary_df.round(4).to_string(index=False)
)

summary_df.to_csv(
    OUTPUT_SUMMARY_PATH,
    index=False
)

print(
    "Temporal summary saved:",
    OUTPUT_SUMMARY_PATH
)


# ============================================================
# BEST MODEL PER TIME WINDOW
# ============================================================

print("\n========== BEST MODEL PER TIME WINDOW ==========")

for bin_label in BIN_LABELS:

    subset = metrics_df[
        metrics_df["time_window"] == bin_label
    ]

    best_row = subset.loc[
        subset["accuracy"].idxmax()
    ]

    print(
        f"{bin_label}: "
        f"{best_row['model']} "
        f"(Accuracy={best_row['accuracy']:.4f})"
    )


# ============================================================
# BEST TEMPORAL RESULT
# ============================================================

print("\n========== BEST TEMPORAL RESULT ==========")

best_row = metrics_df.loc[
    metrics_df["accuracy"].idxmax()
]

print("Best time window:", best_row["time_window"])
print("Best model:", best_row["model"])

print(
    "Best accuracy:",
    round(float(best_row["accuracy"]), 4)
)

print(
    "Best balanced accuracy:",
    round(float(best_row["balanced_accuracy"]), 4)
)

print(
    "Best macro F1:",
    round(float(best_row["macro_f1"]), 4)
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Number of neurons:", n_units)
print("Number of trials:", n_trials)

print("Training samples:", len(train_indices))
print("Test samples:", len(test_indices))

print("Number of time windows:", len(BIN_LABELS))
print("Number of models:", len(create_models()))

print(
    "Total classification runs:",
    len(metrics_df)
)

print("\nSaved files:")

print(OUTPUT_METRICS_PATH)
print(OUTPUT_PREDICTIONS_PATH)
print(OUTPUT_SUMMARY_PATH)

print("\nAll models used the same train-test split.")

print("\nNo neurons or trials were removed.")

print("\n========== TEMPORAL DECODING COMPLETE ==========")
