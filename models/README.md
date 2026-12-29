# Trained Machine Learning Models

This directory contains the three fitted classifiers used in **P2 --
Neural Machine Learning: Decoding Visual Stimuli from Neural Activity**.

The models were trained to predict Gabor stimulus orientation (0°, 45°,
or 90°) from population neuronal spike-count features extracted from the
Allen Brain Observatory -- Visual Coding Neuropixels session
`757216464`.

## Model files

  File                           Classifier                              Approximate size
  ------------------------------ ------------------------------------- ------------------
  `logistic_regression.joblib`   Logistic Regression                                47 KB
  `random_forest.joblib`         Random Forest                                      30 MB
  `svm.joblib`                   Support Vector Machine (RBF kernel)                22 MB

The models were fitted using 2,916 training trials and evaluated on a
held-out test set of 729 trials. The input representation contained 959
neuronal features per trial.

## Test-set performance

  Model                     Accuracy   Balanced accuracy   Macro F1-score
  --------------------- ------------ ------------------- ----------------
  Logistic Regression         48.42%              48.42%           0.4835
  Random Forest               51.71%              51.71%           0.5169
  SVM                     **52.13%**          **52.13%**       **0.5219**

SVM achieved the highest accuracy among the three evaluated classifiers.
The performance differences were not established as statistically
significant differences between models.

## Loading a model

The models were serialized using Joblib. From the project root, load a
model as follows:

``` python
import joblib

model = joblib.load("models/svm.joblib")
```

For prediction, provide a two-dimensional feature matrix with the same
feature definition, preprocessing, and neuronal-unit ordering used
during training:

``` python
predictions = model.predict(X)
```

`X` must have one row per trial and 959 columns corresponding to the
neuronal features in the training representation. For Logistic
Regression and SVM, the saved estimator includes the fitted
preprocessing pipeline.

The unit ordering used by the training workflow is recorded in:

`results/train_test_split_indices.npz`

Use the saved unit IDs and the same ordering when constructing new
feature matrices. A matrix with the correct number of columns but a
different neuron order is not a valid input.

## Reproducibility and compatibility

The project environment is specified in the root-level
`environment.yml`. The models were created in the `neuro_ml` Conda
environment using Python 3.11 and scikit-learn 1.6.1.

To recreate the environment from the project root:

``` bash
conda env create -f environment.yml
conda activate neuro_ml
```

Joblib files are serialized Python objects. Loading files from an
untrusted source can execute arbitrary code. Only load model files from
a trusted source, and use compatible library versions.

## Important notes

-   These are fitted model artifacts; they do not contain the raw
    electrophysiological recording.
-   The source NWB data and the feature-generation workflow are
    maintained separately from this directory.
-   The classifiers predict the three Gabor orientation classes used in
    this project. Their performance should not be assumed to generalize
    to other sessions, animals, or stimulus types without additional
    validation.
