# Neural Machine Learning: Decoding Visual Stimuli from Neural Activity

```{=html}
<p align="center">
```
`<img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white" alt="Python 3.11">`{=html}
`<img src="https://img.shields.io/badge/AllenSDK-2.16.2-orange" alt="AllenSDK">`{=html}
`<img src="https://img.shields.io/badge/scikit--learn-1.6.1-f7931e?logo=scikitlearn&logoColor=white" alt="scikit-learn">`{=html}
`<img src="https://img.shields.io/badge/NumPy-1.23.5-013243?logo=numpy&logoColor=white" alt="NumPy">`{=html}
`<img src="https://img.shields.io/badge/pandas-1.5.3-150458?logo=pandas&logoColor=white" alt="pandas">`{=html}
`<img src="https://img.shields.io/badge/PyNWB-2.8.3-4c8c4a" alt="PyNWB">`{=html}
`<img src="https://img.shields.io/badge/Domain-Neuroinformatics-purple" alt="Neuroinformatics">`{=html}
`<img src="https://img.shields.io/badge/Status-Completed-success" alt="Project completed">`{=html}
```{=html}
</p>
```
## Project Overview

This project investigates whether visual stimulus orientation can be
decoded from population neuronal activity using classical machine
learning algorithms.

The analysis is based on electrophysiological recordings from the
**Allen Brain Observatory -- Visual Coding Neuropixels** dataset.

The primary objective is to characterize neuronal responses to visual
stimuli and evaluate the predictive performance of different machine
learning models.

**Research question:** Can the orientation of a visual stimulus be
predicted from population neuronal activity?

## Dataset

  Parameter                 Description
  ------------------------- ------------------------------------------------------
  Data source               Allen Brain Observatory -- Visual Coding Neuropixels
  Session ID                `757216464`
  Session type              `brain_observatory_1.1`
  Neuronal units            959
  Recording probes          6
  Recording channels        2,225
  Gabor presentations       3,645
  Stimulus classes          0°, 45°, 90°
  Presentations per class   1,215

The classification task uses three Gabor stimulus orientations. Spatial
frequency (0.08), temporal frequency (4.0) and contrast (0.8) were held
constant across the selected presentations.

Neural responses were represented using spike counts calculated within a
200 ms post-stimulus window, divided into four 50 ms intervals.

Raw NWB recordings are not included in this repository because of their
large file size. They are available through the Allen Brain Observatory.

## Methods and Workflow

The project consists of 15 Python scripts organized into the following
analytical stages:

  Stage   Analysis
  ------- ------------------------------------
  01      NWB session inspection
  02      Spike data extraction
  03      Neuronal unit quality control
  04      Spike train construction
  05      Firing rate analysis
  06      Peristimulus time histogram (PSTH)
  07      Neural response selectivity
  08      Population activity analysis
  09      Principal Component Analysis (PCA)
  10      Training decoding models
  11      Temporal decoding
  12      Cross-validation
  13      Model evaluation
  14      Permutation feature importance
  15      Statistical validation

### Neural Activity Analysis

The electrophysiological data were processed to characterize neuronal
firing patterns, temporal response dynamics and population-level
activity.

The analysis included:

-   Spike time extraction and validation.
-   Spike count calculation in four consecutive 50 ms bins.
-   Baseline and evoked firing rate estimation.
-   PSTH analysis.
-   Orientation selectivity assessment using the Kruskal--Wallis test
    and Benjamini--Hochberg FDR correction.
-   Population response pattern analysis.
-   Noise correlation analysis.
-   PCA-based dimensionality reduction.

### Machine Learning

Three supervised classification algorithms were implemented:

-   Logistic Regression
-   Random Forest
-   Support Vector Machine (SVM) with an RBF kernel

The input matrix consisted of 3,645 trials and 959 neuronal features.

A stratified train/test split was applied:

  Subset           Number of trials
  -------------- ------------------
  Training set                2,916
  Test set                      729
  Total                       3,645

Feature standardization was applied within the Logistic Regression and
SVM pipelines.

### Model Validation

Model performance was evaluated using:

-   Accuracy
-   Balanced accuracy
-   Macro F1-score
-   Precision and recall
-   Confusion matrices
-   Stratified five-fold cross-validation
-   Temporal decoding
-   Permutation feature importance
-   Permutation testing

## Results

### Model Performance

SVM achieved the highest classification accuracy on the held-out test
set.

  Model                     Accuracy   Balanced accuracy     Macro F1
  --------------------- ------------ ------------------- ------------
  Logistic Regression         48.42%              48.42%       0.4835
  Random Forest               51.71%              51.71%       0.5169
  **SVM**                 **52.13%**          **52.13%**   **0.5219**

The differences between the models are relatively small. SVM was the
best-performing classifier in this comparison, but statistical
superiority over the alternative models was not established.

### Temporal Decoding

The highest temporal decoding performance was observed in the 100--150
ms post-stimulus interval.

Random Forest and SVM both achieved approximately 52.81% accuracy in
this interval.

The maximum mean population firing rate occurred earlier, in the 50--100
ms interval.

This distinction demonstrates that maximum neuronal firing rate and
maximum stimulus discriminability do not necessarily coincide.

### Neuronal Response Selectivity

A total of 68 out of 959 neuronal units (7.09%) showed statistically
significant orientation-related differences after Benjamini--Hochberg
FDR correction.

### Statistical Validation

The SVM model was evaluated using a permutation test with 500
permutations.

  Parameter                                 Result
  -------------------------------- ---------------
  Observed accuracy                         52.13%
  Chance level                              33.33%
  Correct predictions                    380 / 729
  Permutation null mean                     33.22%
  Empirical p-value                       0.001996
  95% Wilson confidence interval     48.50--55.73%

The permutation test indicates that the observed classification
performance exceeded the specified label-permutation null distribution.

Statistical significance does not imply high predictive accuracy or
establish that SVM is statistically superior to the other classifiers.

## Key Visualizations

The following figures present the main findings of the project. All
image paths are relative to the repository root.

### 1. Baseline vs. Evoked Firing Rate

Comparison of baseline neuronal activity and stimulus-evoked firing
rates.

![Baseline vs Evoked Firing
Rate](figures/baseline_vs_evoked_firing_rate.png)

### 2. Population PSTH

Temporal evolution of population firing rate following stimulus onset.

![Population PSTH](figures/psth_population.png)

### 3. Neural Response Selectivity

Distribution of neuronal orientation selectivity indices.

![Neural Response
Selectivity](figures/neural_selectivity_distribution.png)

### 4. Population Orientation Tuning

Comparison of neuronal population responses across the three stimulus
orientations.

![Population Orientation
Tuning](figures/population_orientation_tuning.png)

### 5. Population Response Heatmap

Visualization of population-level neuronal response patterns.

![Population Response Heatmap](figures/population_response_heatmap.png)

### 6. PCA Explained Variance

Proportion of population activity variance explained by successive
principal components.

![PCA Explained Variance](figures/pca_explained_variance.png)

### 7. PCA Population Projection

Projection of neuronal population activity onto the first two principal
components.

![PCA Population Projection](figures/pca_population_projection.png)

### 8. Model Confusion Matrices

Comparison of classification outcomes across Logistic Regression, Random
Forest and SVM.

![Model Confusion Matrices](figures/model_confusion_matrices.png)

### 9. SVM Permutation Feature Importance

Identification of neuronal features contributing to SVM predictive
performance.

![SVM Permutation
Importance](figures/svm_permutation_importance_top20.png)

### 10. Permutation Test Distribution

Comparison of observed SVM accuracy with the permutation-based null
distribution.

![Permutation Test
Distribution](figures/permutation_test_distribution.png)

## Repository Structure

``` text
P2_Neural_Machine_Learning/
├── README.md
├── environment.yml
├── data/
├── models/
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   └── svm.joblib
├── figures/
│   ├── baseline_vs_evoked_firing_rate.png
│   ├── psth_population.png
│   ├── neural_selectivity_distribution.png
│   ├── population_orientation_tuning.png
│   ├── population_response_heatmap.png
│   ├── pca_explained_variance.png
│   ├── pca_population_projection.png
│   ├── model_confusion_matrices.png
│   ├── svm_permutation_importance_top20.png
│   └── permutation_test_distribution.png
├── results/
└── scripts/
    ├── 01_inspect_nwb.py
    ├── 02_extract_spike_data.py
    ├── 03_unit_quality_control.py
    ├── 04_build_spike_trains.py
    ├── 05_firing_rate_analysis.py
    ├── 06_psth_analysis.py
    ├── 07_neural_response_selectivity.py
    ├── 08_population_activity.py
    ├── 09_pca_analysis.py
    ├── 10_train_decoding_models.py
    ├── 11_temporal_decoding.py
    ├── 12_cross_validation.py
    ├── 13_model_evaluation.py
    ├── 14_feature_importance.py
    └── 15_statistical_validation.py
```

## Technologies

  Category                          Tools
  --------------------------------- ---------------------
  Programming language              Python 3.11
  Electrophysiology data access     AllenSDK
  Neurophysiological data formats   NWB, PyNWB, h5py
  Numerical computing               NumPy, SciPy
  Data processing                   pandas
  Machine learning                  scikit-learn
  Data visualization                Matplotlib, Seaborn
  Environment management            Conda
  Development environment           Linux / WSL

## Reproducibility

The computational environment is documented in `environment.yml`.

To recreate the Conda environment:

``` bash
conda env create -f environment.yml
conda activate neuro_ml
```

The numbered scripts reproduce the analytical workflow. Trained
classifiers are provided as serialized Joblib files and can be loaded
for further inference without repeating model training.

The `results/` directory contains numerical outputs, while `figures/`
contains the selected visualizations.

Raw NWB recordings are not distributed within this repository. Users
must obtain the corresponding session data from the Allen Brain
Observatory.

## Limitations

-   The analysis is based on a single electrophysiological recording
    session.
-   The classification task is restricted to three Gabor stimulus
    orientations.
-   The main decoding representation aggregates spike counts over a 200
    ms response window.
-   Classification performance is moderate despite being statistically
    above the permutation-based null expectation.
-   Permutation feature importance does not establish causal neuronal
    contributions.
-   The results should not be generalized to all visual stimuli or
    neuronal populations without additional validation.

## Conclusion

This project demonstrates that visual stimulus orientation can be
decoded from population neuronal activity using classical machine
learning algorithms.

Among the evaluated classifiers, SVM achieved the highest test accuracy
(52.13%). Temporal decoding revealed that the 100--150 ms interval
provided the most informative representation among the examined time
windows.

The results support the presence of orientation-related information in
population neural activity while highlighting the limitations of
single-session decoding and moderate predictive performance.

------------------------------------------------------------------------

**Project:** Neural Machine Learning -- Neuroinformatics Portfolio\
**Data source:** Allen Brain Observatory -- Visual Coding Neuropixels\
**Primary task:** Multiclass decoding of visual stimulus orientation
