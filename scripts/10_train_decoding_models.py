
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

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

MODELS_DIR.mkdir(parents=True, exist_ok=True)

SPIKE_DATA_PATH = RESULTS_DIR / "spike_counts_gabor.npz"
METADATA_PATH = RESULTS_DIR / "gabor_trial_metadata.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20

RESPONSE_WINDOW = 0.200

OUTPUT_SPLIT_PATH = (
    RESULTS_DIR / "train_test_split_indices.npz"
)

OUTPUT_METRICS_PATH = (
    RESULTS_DIR / "initial_model_metrics.csv"
)

OUTPUT_PREDICTIONS_PATH = (
    RESULTS_DIR / "initial_model_predictions.csv"
)

OUTPUT_MODEL_CONFIG_PATH = (
    RESULTS_DIR / "model_training_summary.csv"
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
    np.array([0.0, 45.0, 90.0])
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
# BUILD FEATURE MATRIX
# ============================================================

print("\n========== BUILDING FEATURE MATRIX ==========")

# One observation = one Gabor presentation.
# One feature = firing rate of one neuron.
#
# Spike counts are summed across the four 50 ms bins
# and converted into firing rate over 200 ms.

X = (
    spike_counts.sum(axis=2) / RESPONSE_WINDOW
)

y = labels.astype(float)

if X.shape != (n_trials, n_units):
    raise ValueError(
        "Unexpected feature matrix shape."
    )

if not np.all(np.isfinite(X)):
    raise ValueError(
        "Non-finite values detected in feature matrix."
    )

print("Feature matrix:", X.shape)
print("Target vector:", y.shape)

print("\nClass distribution:")

for orientation in np.unique(y):

    count = int(np.sum(y == orientation))

    print(
        f"{orientation:.0f}°: {count} trials"
    )


# ============================================================
# STRATIFIED TRAIN-TEST SPLIT
# ============================================================

print("\n========== CREATING TRAIN-TEST SPLIT ==========")

all_indices = np.arange(n_trials)

train_indices, test_indices = train_test_split(
    all_indices,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

print("Training observations:", len(train_indices))
print("Test observations:", len(test_indices))

print(
    "Training matrix:",
    X_train.shape
)

print(
    "Test matrix:",
    X_test.shape
)

print("\nTraining class distribution:")

for orientation in np.unique(y):

    count = int(np.sum(y_train == orientation))

    print(
        f"{orientation:.0f}°: {count}"
    )

print("\nTest class distribution:")

for orientation in np.unique(y):

    count = int(np.sum(y_test == orientation))

    print(
        f"{orientation:.0f}°: {count}"
    )


# ============================================================
# SAVE TRAIN-TEST INDICES
# ============================================================

print("\n========== SAVING DATA SPLIT ==========")

np.savez_compressed(
    OUTPUT_SPLIT_PATH,
    train_indices=train_indices,
    test_indices=test_indices,
    random_state=np.array(RANDOM_STATE),
    test_size=np.array(TEST_SIZE),
    unit_ids=unit_ids
)

print(
    "Train-test indices saved:",
    OUTPUT_SPLIT_PATH
)


# ============================================================
# DEFINE CLASSIFICATION MODELS
# ============================================================

print("\n========== DEFINING CLASSIFICATION MODELS ==========")

models = {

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

for model_name in models:

    print("-", model_name)


# ============================================================
# TRAIN MODELS AND GENERATE TEST PREDICTIONS
# ============================================================

print("\n========== TRAINING CLASSIFICATION MODELS ==========")

metric_rows = []
prediction_rows = []

for model_name, model in models.items():

    print(f"\n--- {model_name} ---")

    # Fit preprocessing and classifier exclusively
    # on the training data.

    model.fit(
        X_train,
        y_train
    )

    # Predict labels for the held-out test data.

    predictions = model.predict(
        X_test
    )

    # Preliminary test metrics.
    # Detailed evaluation is reserved for script 13.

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

        "model": model_name,

        "accuracy": accuracy,

        "balanced_accuracy": balanced_accuracy,

        "macro_f1": macro_f1,

        "training_samples": len(y_train),

        "test_samples": len(y_test),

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

    # Save individual predictions.

    for position, trial_index in enumerate(test_indices):

        prediction_rows.append({

            "model": model_name,

            "trial_index": int(trial_index),

            "true_orientation": y_test[position],

            "predicted_orientation": predictions[position],

            "correct": bool(
                y_test[position] == predictions[position]
            )

        })

    # Save trained pipeline.

    model_filename = (
        model_name.lower()
        .replace(" ", "_")
        + ".joblib"
    )

    model_path = MODELS_DIR / model_filename

    joblib.dump(
        model,
        model_path
    )

    print(
        "Saved model:",
        model_path
    )


# ============================================================
# SAVE INITIAL MODEL METRICS
# ============================================================

print("\n========== SAVING INITIAL MODEL METRICS ==========")

metrics_df = pd.DataFrame(metric_rows)

metrics_df.to_csv(
    OUTPUT_METRICS_PATH,
    index=False
)

print(
    metrics_df.round(4).to_string(index=False)
)

print(
    "Initial metrics saved:",
    OUTPUT_METRICS_PATH
)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

print("\n========== SAVING TEST PREDICTIONS ==========")

predictions_df = pd.DataFrame(
    prediction_rows
)

predictions_df.to_csv(
    OUTPUT_PREDICTIONS_PATH,
    index=False
)

print(
    "Test predictions saved:",
    OUTPUT_PREDICTIONS_PATH
)

print(
    "Number of prediction records:",
    len(predictions_df)
)


# ============================================================
# SAVE TRAINING SUMMARY
# ============================================================

print("\n========== SAVING TRAINING SUMMARY ==========")

summary_df = pd.DataFrame({

    "parameter": [

        "number_of_trials",

        "number_of_neurons",

        "number_of_classes",

        "response_window_seconds",

        "test_size",

        "random_state",

        "training_samples",

        "test_samples",

        "split_method"

    ],

    "value": [

        n_trials,

        n_units,

        len(np.unique(y)),

        RESPONSE_WINDOW,

        TEST_SIZE,

        RANDOM_STATE,

        len(train_indices),

        len(test_indices),

        "stratified random split"

    ]

})

summary_df.to_csv(
    OUTPUT_MODEL_CONFIG_PATH,
    index=False
)

print(
    summary_df.to_string(index=False)
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Number of neurons:", n_units)

print("Number of trials:", n_trials)

print("Number of training samples:", len(train_indices))

print("Number of test samples:", len(test_indices))

print("Number of models trained:", len(models))

print("\nInitial model performance:")

print(
    metrics_df.round(4).to_string(index=False)
)

print("\nSaved models:")

for model_name in models:

    model_filename = (
        model_name.lower()
        .replace(" ", "_")
        + ".joblib"
    )

    print(MODELS_DIR / model_filename)

print("\nSaved files:")

print(OUTPUT_SPLIT_PATH)

print(OUTPUT_METRICS_PATH)

print(OUTPUT_PREDICTIONS_PATH)

print(OUTPUT_MODEL_CONFIG_PATH)

print("\nNo neurons or trials were removed.")

print("\n========== MODEL TRAINING COMPLETE ==========")
