
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")

SPIKE_DATA_PATH = RESULTS_DIR / "spike_counts_gabor.npz"
SPLIT_PATH = RESULTS_DIR / "train_test_split_indices.npz"

N_SPLITS = 5
RANDOM_STATE = 42

RESPONSE_WINDOW = 0.200

OUTPUT_FOLDS_PATH = (
    RESULTS_DIR / "cross_validation_fold_results.csv"
)

OUTPUT_SUMMARY_PATH = (
    RESULTS_DIR / "cross_validation_summary.csv"
)

OUTPUT_CONFIG_PATH = (
    RESULTS_DIR / "cross_validation_config.csv"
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

if np.any(spike_counts < 0):
    raise ValueError(
        "Negative spike counts detected."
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

if len(train_indices) == 0 or len(test_indices) == 0:
    raise ValueError(
        "Empty training or test set."
    )

# Ensure that the training and test sets contain all classes.

y_train = labels[train_indices].astype(float)

y_test = labels[test_indices].astype(float)

expected_classes = np.array([0.0, 45.0, 90.0])

if not np.array_equal(
    np.unique(y_train),
    expected_classes
):
    raise ValueError(
        "Training set is missing an orientation class."
    )

if not np.array_equal(
    np.unique(y_test),
    expected_classes
):
    raise ValueError(
        "Test set is missing an orientation class."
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

# Cross-validation uses only the original training set.

X_train = X[train_indices]

print("Training feature matrix:", X_train.shape)

print("Training target vector:", y_train.shape)


# ============================================================
# DEFINE CLASSIFICATION MODELS
# ============================================================

print("\n========== DEFINING CLASSIFICATION MODELS ==========")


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


models = create_models()

for model_name in models:
    print("-", model_name)


# ============================================================
# STRATIFIED CROSS-VALIDATION
# ============================================================

print("\n========== CONFIGURING CROSS-VALIDATION ==========")

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

print("Cross-validation strategy: StratifiedKFold")

print("Number of folds:", N_SPLITS)

print("Random state:", RANDOM_STATE)

print("\nFold class distributions:")

fold_splits = list(
    cv.split(X_train, y_train)
)

for fold_idx, (fold_train_idx, fold_valid_idx) in enumerate(
    fold_splits,
    start=1
):

    fold_train_labels = y_train[fold_train_idx]

    fold_valid_labels = y_train[fold_valid_idx]

    print(f"\nFold {fold_idx}")

    print(
        "Training samples:",
        len(fold_train_idx)
    )

    print(
        "Validation samples:",
        len(fold_valid_idx)
    )

    for orientation in expected_classes:

        train_count = int(
            np.sum(fold_train_labels == orientation)
        )

        valid_count = int(
            np.sum(fold_valid_labels == orientation)
        )

        print(
            f"{orientation:.0f}°: "
            f"train={train_count}, "
            f"validation={valid_count}"
        )


# ============================================================
# RUN CROSS-VALIDATION
# ============================================================

print("\n========== RUNNING CROSS-VALIDATION ==========")

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "macro_f1": "f1_macro"
}

fold_rows = []
summary_rows = []

for model_name, model in models.items():

    print(f"\n--- {model_name} ---")

    cv_results = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=fold_splits,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
        error_score="raise"
    )

    for fold_idx in range(N_SPLITS):

        accuracy = cv_results[
            "test_accuracy"
        ][fold_idx]

        balanced_accuracy = cv_results[
            "test_balanced_accuracy"
        ][fold_idx]

        macro_f1 = cv_results[
            "test_macro_f1"
        ][fold_idx]

        fold_rows.append({

            "model": model_name,

            "fold": fold_idx + 1,

            "accuracy": accuracy,

            "balanced_accuracy": balanced_accuracy,

            "macro_f1": macro_f1

        })

        print(
            f"Fold {fold_idx + 1}: "
            f"Accuracy={accuracy:.4f}, "
            f"Balanced accuracy={balanced_accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}"
        )

    # Mean and standard deviation across folds.

    accuracy_mean = np.mean(
        cv_results["test_accuracy"]
    )

    accuracy_std = np.std(
        cv_results["test_accuracy"],
        ddof=1
    )

    balanced_mean = np.mean(
        cv_results["test_balanced_accuracy"]
    )

    balanced_std = np.std(
        cv_results["test_balanced_accuracy"],
        ddof=1
    )

    f1_mean = np.mean(
        cv_results["test_macro_f1"]
    )

    f1_std = np.std(
        cv_results["test_macro_f1"],
        ddof=1
    )

    summary_rows.append({

        "model": model_name,

        "accuracy_mean": accuracy_mean,

        "accuracy_std": accuracy_std,

        "balanced_accuracy_mean": balanced_mean,

        "balanced_accuracy_std": balanced_std,

        "macro_f1_mean": f1_mean,

        "macro_f1_std": f1_std,

        "number_of_folds": N_SPLITS

    })

    print("\nCross-validation summary:")

    print(
        f"Accuracy: {accuracy_mean:.4f} "
        f"+/- {accuracy_std:.4f}"
    )

    print(
        f"Balanced accuracy: {balanced_mean:.4f} "
        f"+/- {balanced_std:.4f}"
    )

    print(
        f"Macro F1: {f1_mean:.4f} "
        f"+/- {f1_std:.4f}"
    )


# ============================================================
# SAVE FOLD RESULTS
# ============================================================

print("\n========== SAVING FOLD RESULTS ==========")

fold_results_df = pd.DataFrame(fold_rows)

fold_results_df.to_csv(
    OUTPUT_FOLDS_PATH,
    index=False
)

print(
    fold_results_df.round(4).to_string(index=False)
)

print(
    "Fold results saved:",
    OUTPUT_FOLDS_PATH
)


# ============================================================
# SAVE CROSS-VALIDATION SUMMARY
# ============================================================

print("\n========== SAVING CROSS-VALIDATION SUMMARY ==========")

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_SUMMARY_PATH,
    index=False
)

print(
    summary_df.round(4).to_string(index=False)
)

print(
    "Cross-validation summary saved:",
    OUTPUT_SUMMARY_PATH
)


# ============================================================
# SAVE CONFIGURATION
# ============================================================

print("\n========== SAVING CONFIGURATION ==========")

config_df = pd.DataFrame({

    "parameter": [

        "cross_validation_method",

        "number_of_folds",

        "random_state",

        "training_samples",

        "reserved_test_samples",

        "number_of_neurons",

        "number_of_classes",

        "response_window_seconds",

        "preprocessing"

    ],

    "value": [

        "StratifiedKFold",

        N_SPLITS,

        RANDOM_STATE,

        len(train_indices),

        len(test_indices),

        n_units,

        len(expected_classes),

        RESPONSE_WINDOW,

        "Pipeline; fitted separately within each fold"

    ]

})

config_df.to_csv(
    OUTPUT_CONFIG_PATH,
    index=False
)

print(
    config_df.to_string(index=False)
)


# ============================================================
# BEST MODEL BY CROSS-VALIDATION
# ============================================================

print("\n========== BEST MODEL BY CROSS-VALIDATION ==========")

best_row = summary_df.loc[
    summary_df["accuracy_mean"].idxmax()
]

print("Best model:", best_row["model"])

print(
    "Mean accuracy:",
    round(float(best_row["accuracy_mean"]), 4)
)

print(
    "Accuracy standard deviation:",
    round(float(best_row["accuracy_std"]), 4)
)

print(
    "Mean balanced accuracy:",
    round(float(best_row["balanced_accuracy_mean"]), 4)
)

print(
    "Mean macro F1:",
    round(float(best_row["macro_f1_mean"]), 4)
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Number of neurons:", n_units)

print("Number of training samples:", len(train_indices))

print("Reserved test samples:", len(test_indices))

print("Number of folds:", N_SPLITS)

print("Number of models:", len(models))

print(
    "Total cross-validation runs:",
    len(models) * N_SPLITS
)

print("\nCross-validation results:")

print(
    summary_df.round(4).to_string(index=False)
)

print("\nSaved files:")

print(OUTPUT_FOLDS_PATH)

print(OUTPUT_SUMMARY_PATH)

print(OUTPUT_CONFIG_PATH)

print("\nThe original test set was not used.")

print("\nNo neurons or trials were removed.")

print("\n========== CROSS-VALIDATION COMPLETE ==========")
