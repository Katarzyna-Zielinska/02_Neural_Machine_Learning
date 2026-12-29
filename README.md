# Neural Machine Learning: Decoding Visual Stimuli from Neural Activity

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Data](https://img.shields.io/badge/Data-Allen%20Brain%20Observatory-4B8BBE)
![Analysis](https://img.shields.io/badge/Focus-Neural%20Activity%20%7C%20Machine%20Learning%20%7C%20Decoding-6A5ACD)
![Status](https://img.shields.io/badge/Project-Research%20Portfolio-2E8B57)

A reproducible neuroinformatics and machine learning workflow for
decoding visual stimulus orientation from population neuronal activity
recorded with Neuropixels probes. The project combines
electrophysiological data inspection, spike-train construction, neuronal
response characterization, population-level analysis, dimensionality
reduction, supervised classification, temporal decoding, and statistical
validation.

The workflow progresses from inspection of an Allen Brain Observatory
recording through spike-based feature extraction and neural response
analysis to model training, evaluation, and permutation-based
statistical validation. Three classical machine learning algorithms are
compared using a held-out test set and stratified cross-validation.

> **Scope:** this project analyses one Allen Brain Observatory session
> (session ID `757216464`), containing 959 neuronal units and 3,645
> Gabor stimulus presentations across three orientation classes. It is a
> single-session decoding study; results should not be interpreted as
> evidence of generalization across animals, sessions, or visual
> stimulus types.

## Contents

-   [Project objectives](#project-objectives)
-   [Dataset and recording](#dataset-and-recording)
-   [Analysis workflow](#analysis-workflow)
-   [Selected results and figures](#selected-results-and-figures)
-   [Methods and validation](#methods-and-validation)
-   [Repository structure](#repository-structure)
-   [Environment and execution](#environment-and-execution)
-   [Limitations](#limitations)
-   [Reproducibility](#reproducibility)
-   [References](#references)

## Project objectives

The project addresses four broad analytical questions:

1.  **Neuronal response characterization:** What are the firing-rate
    properties, temporal response dynamics, and orientation-related
    response differences of the recorded neuronal population?
2.  **Population representation:** How are responses to different visual
    orientations represented across the recorded neuronal population?
3.  **Stimulus decoding:** Can the orientation of a Gabor stimulus be
    predicted from population spike activity, and how do classical
    machine learning models compare?
4.  **Temporal and statistical evaluation:** At which post-stimulus
    interval is orientation most decodable, and does model performance
    exceed a permutation-based null expectation?

The practical objectives are to:

-   inspect the NWB session and its neuronal, probe, channel, and
    stimulus metadata;
-   extract and validate spike times for the recorded units;
-   characterize neuronal unit quality without applying undocumented
    exclusion thresholds;
-   construct trial-aligned spike-count features in consecutive 50 ms
    bins;
-   estimate baseline and stimulus-evoked firing rates;
-   characterize temporal response dynamics using peristimulus time
    histograms (PSTHs);
-   assess orientation-related neuronal response selectivity;
-   examine population response patterns and noise correlations;
-   explore population activity using principal component analysis
    (PCA);
-   train and compare Logistic Regression, Random Forest, and Support
    Vector Machine (SVM) classifiers;
-   evaluate decoding performance across successive post-stimulus time
    windows;
-   assess model stability using stratified cross-validation;
-   estimate feature contributions using permutation importance;
-   validate SVM performance against a label-permutation null
    distribution.

## Dataset and recording

The analysis uses electrophysiological recordings from the **Allen Brain
Observatory -- Visual Coding Neuropixels** dataset.

  Property                                                                         Value
  ------------------------------- ------------------------------------------------------
  Data source                       Allen Brain Observatory -- Visual Coding Neuropixels
  Session ID                                                                 `757216464`
  Session type                                                   `brain_observatory_1.1`
  Number of neuronal units                                                           959
  Number of probes                                                                     6
  Number of channels                                                               2,225
  Gabor stimulus presentations                                                     3,645
  Number of orientation classes                                                        3
  Orientation classes                                                       0°, 45°, 90°
  Presentations per class                                                          1,215

The selected stimulus condition consists of Gabor presentations. Spatial
frequency (0.08), temporal frequency (4.0), and contrast (0.8) were held
constant across the selected trials, while orientation varied between
0°, 45°, and 90°. The three classes are balanced, with 1,215
presentations per class.

Neural responses were represented as spike counts in a 200 ms
post-stimulus response window. For temporal analyses, this interval was
divided into four consecutive 50 ms bins. The main decoding task used
the total spike count across the 200 ms response window, producing a
feature matrix with 3,645 trials and 959 neuronal features.

The source recording is stored in the NWB format. The raw NWB file and
local AllenSDK cache are not included in the public repository because
of their size. The source data can be accessed through the [Allen Brain
Observatory](https://observatory.brain-map.org/visualcoding) and the
[AllenSDK documentation](https://allensdk.readthedocs.io/).

## Analysis workflow

The scripts are organised as a 15-stage workflow. The stages cover data
inspection and feature construction, neuronal response analysis, and
machine learning-based decoding. The workflow retains exploratory
analyses and validation procedures that support interpretation of the
primary decoding results.

  -----------------------------------------------------------------------
  Stage                   Scope                   Main methods
  ----------------------- ----------------------- -----------------------
  1\. NWB inspection      Session, unit, probe,   AllenSDK session
                          channel, and stimulus   access, metadata
                          metadata                inspection

  2\. Spike extraction    Extraction and          Spike-time validation,
                          validation of neuronal  unit metadata
                          spike times             

  3\. Unit quality        Characterization of     Firing rate, SNR, ISI
  control                 recording-quality       violations, presence
                          metrics                 ratio, amplitude cutoff

  4\. Spike-train         Trial-aligned neural    Spike counting, 50 ms
  construction            feature construction    bins, 200 ms response
                                                  window

  5\. Firing-rate         Baseline and evoked     Exposure-adjusted
  analysis                neuronal activity       firing-rate estimates

  6\. PSTH analysis       Temporal response       Population and
                          dynamics                unit-level PSTHs

  7\. Response            Orientation-related     Selectivity index,
  selectivity             response differences    Kruskal--Wallis test,
                                                  BH/FDR correction

  8\. Population activity Population response     Response vectors,
                          patterns and            cosine similarity,
                          co-variation            noise correlation

  9\. Dimensionality      Exploratory             Standardization, PCA
  reduction               representation of       
                          population activity     

  10\. Model training     Supervised orientation  Logistic Regression,
                          decoding                Random Forest, RBF-SVM

  11\. Temporal decoding  Decoding across         Separate models for
                          post-stimulus intervals four 50 ms bins

  12\. Cross-validation   Model stability on      Stratified five-fold
                          training data           cross-validation

  13\. Model evaluation   Held-out test-set       Accuracy, balanced
                          performance             accuracy, precision,
                                                  recall, macro F1,
                                                  confusion matrices

  14\. Feature importance Contribution of         Permutation importance
                          individual neuronal     
                          features                

  15\. Statistical        Performance relative to Label-permutation test,
  validation              a null expectation      Wilson confidence
                                                  interval
  -----------------------------------------------------------------------

## Selected results and figures

The ten figures below provide a compact overview of the main analytical
stages and representative outputs. Additional diagnostic plots and
analysis outputs are retained in the repository under `figures/` and
`results/`.

The image links use paths relative to the repository root. The selected
figures are stored in the top-level `figures/` directory.

### 1. Neuronal response characterization

**Baseline vs. evoked firing rate**

![Baseline vs evoked firing
rate](figures/baseline_vs_evoked_firing_rate.png)

This figure compares baseline neuronal activity with stimulus-evoked
firing rates. It provides an overview of the population's activity level
before and after stimulus presentation. The estimates should be
interpreted in the context of the baseline exposure available for each
unit and the recording's invalid-time annotations.

### 2. Temporal response dynamics

**Population peristimulus time histogram**

![Population PSTH](figures/psth_population.png)

The population PSTH summarizes the temporal evolution of firing rate
after stimulus onset. The highest mean population firing rate was
observed in the 50--100 ms interval. This describes response magnitude
and does not necessarily identify the interval containing the most
information about stimulus orientation.

### 3. Orientation-related neuronal responses

**Neural response selectivity distribution**

![Neural response
selectivity](figures/neural_selectivity_distribution.png)

The distribution summarizes orientation selectivity across the recorded
units. In the unit-level analysis, 68 of 959 neurons (7.09%) showed
statistically significant orientation-related differences after
Benjamini--Hochberg false discovery rate correction. Statistical
selectivity at the unit level is distinct from a neuron's predictive
importance in a multivariate classifier.

### 4. Population orientation tuning

**Population orientation tuning**

![Population orientation
tuning](figures/population_orientation_tuning.png)

This figure compares population response profiles across the three Gabor
orientations. It provides a population-level view of
orientation-dependent activity and complements the unit-level
selectivity analysis.

### 5. Population response structure

**Population response heatmap**

![Population response heatmap](figures/population_response_heatmap.png)

The heatmap visualizes the structure of population responses across
neuronal units and stimulus orientations. It illustrates how
stimulus-related differences can be distributed across a population
rather than represented by a single unit.

### 6. Dimensionality reduction

**PCA explained variance**

![PCA explained variance](figures/pca_explained_variance.png)

The explained-variance profile shows how much population activity
variance is captured by successive principal components. The first two
components explained 7.48% of the total variance, indicating that the
population response structure is distributed across many dimensions. PCA
was used as an exploratory analysis and was not used as a preprocessing
step in the reported classifiers.

### 7. Population activity in PCA space

**PCA population projection**

![PCA population projection](figures/pca_population_projection.png)

The projection represents trial-level population activity in the space
of the first two principal components. It provides a low-dimensional
visualization of the data but should not be treated as a complete
representation of the information available in the original
959-dimensional feature space.

### 8. Supervised decoding performance

**Model confusion matrices**

![Model confusion matrices](figures/model_confusion_matrices.png)

The confusion matrices compare predictions from Logistic Regression,
Random Forest, and SVM on the held-out test set. SVM achieved the
highest test accuracy (52.13%), followed by Random Forest (51.71%) and
Logistic Regression (48.42%). The class-wise pattern shows that
classification performance differs across orientation classes.

### 9. Neuronal feature contribution

**SVM permutation feature importance**

![SVM permutation feature
importance](figures/svm_permutation_importance_top20.png)

Permutation importance estimates the reduction in model performance
after individual neuronal features are permuted. It identifies features
that contribute to predictive performance under the fitted model and
evaluation procedure. It does not demonstrate causal neuronal
contributions or imply that the most important features are necessarily
the most orientation-selective neurons.

### 10. Statistical validation

**Permutation test distribution**

![Permutation test
distribution](figures/permutation_test_distribution.png)

The null distribution shows SVM test accuracy after permuting training
labels and refitting the model. The observed accuracy was 52.13%,
compared with a permutation null mean of 33.22%. With 500 permutations,
the empirical p-value was 0.001996. This supports performance above the
specified permutation-based null expectation, but does not establish
statistical superiority over the other classifiers.

## Methods and validation

The pipeline includes methodological checks beyond the primary decoding
estimates:

-   **Unit quality:** firing rate, signal-to-noise ratio, inter-spike
    interval violations, presence ratio, and amplitude cutoff were
    examined. No arbitrary quality thresholds were applied to remove
    units.
-   **Invalid recording intervals:** invalid-time annotations were
    considered when calculating baseline exposure. The identified
    invalid interval affected probeB and did not overlap the selected
    Gabor presentations.
-   **Spike-count construction:** spike counts were calculated using
    defined time-bin boundaries in the post-stimulus response window.
    The main decoding representation aggregates counts over 200 ms;
    temporal decoding analyses the four 50 ms bins separately.
-   **Response selectivity:** Kruskal--Wallis tests were applied at the
    unit level, with Benjamini--Hochberg correction to control the false
    discovery rate.
-   **PCA:** PCA was performed as an exploratory analysis of
    standardized population activity. It was not used to fit the
    supervised models.
-   **Model evaluation:** a stratified train/test split was used, with
    2,916 training trials and 729 held-out test trials. Standardization
    for Logistic Regression and SVM was included within the model
    pipelines.
-   **Cross-validation:** stratified five-fold cross-validation was
    performed on the training subset. The held-out test set was not used
    for cross-validation.
-   **Feature importance:** permutation importance was calculated for
    SVM using the held-out test set and balanced accuracy.
-   **Statistical validation:** SVM performance was compared with a null
    distribution generated from 500 permutations of training labels. The
    empirical p-value used the finite-permutation correction.

The observed SVM accuracy was 0.5213, with a 95% Wilson confidence
interval of approximately 0.4850--0.5573. The permutation test evaluates
performance relative to the specified null procedure; it does not test
whether SVM is significantly better than Logistic Regression or Random
Forest.

## Repository structure

``` text
02_Neural_Machine_Learning/
│
├── data/
├── models/
├── figures/
├── results/
├── scripts/
├── README.md
└── environment.yml
```

-   `data/` --- source and locally stored data required for the project,
    including session metadata and the local AllenSDK data cache. Large
    raw NWB recordings and cache files are not included in the public
    repository.
-   `models/` --- trained machine learning classifiers serialized in
    Joblib format for reuse without retraining.
-   `figures/` --- selected visualizations generated during the analysis
    and embedded in this README.
-   `results/` --- generated numerical outputs, summary tables, model
    metrics, predictions, and intermediate analytical results.
-   `scripts/` --- Python scripts implementing the 15 stages of the
    analysis workflow, from NWB inspection and spike extraction to model
    training and statistical validation.
-   `README.md` --- project description, objectives, dataset
    information, methods, selected results, and reproducibility
    documentation.
-   `environment.yml` --- Conda environment specification, including the
    software dependencies used in the project.

The tree above reflects the intended public repository layout. It
intentionally lists only the top-level directories and files and does
not enumerate their internal contents.

## Environment and execution

The analysis was developed in **Python 3.11** in a Conda environment
named `neuro_ml`.

Create the environment:

``` bash
conda env create -f environment.yml
conda activate neuro_ml
```

Run the scripts from the project root so that relative paths resolve
consistently:

``` bash
python scripts/01_inspect_nwb.py
```

The scripts represent sequential stages and may depend on data or
outputs generated by earlier stages. The complete workflow should
therefore be run in numerical order, after the source session data have
been obtained and configured at the expected local paths.

The trained classifiers are stored in Joblib format in `models/`. They
can be loaded for further inference without repeating model training,
provided that the input features use the same units, ordering, and
preprocessing as during training.

## Limitations

1.  **Single recording session:** the analysis uses one Allen Brain
    Observatory session. The results cannot establish generalization
    across animals, sessions, or recording conditions.
2.  **Restricted stimulus space:** the decoding task includes only three
    Gabor orientations (0°, 45°, and 90°), with spatial frequency,
    temporal frequency, and contrast held constant.
3.  **Moderate predictive performance:** the best test accuracy was
    52.13% for a three-class task. Although this exceeded the
    permutation-based null expectation, substantial classification
    errors remained.
4.  **Population and unit quality:** all 959 units were retained without
    arbitrary quality-based exclusion thresholds. Lower-quality units
    may therefore contribute noise to the feature representation.
5.  **Temporal resolution:** the main decoding task aggregates spike
    counts over a 200 ms response window. Temporal decoding uses four 50
    ms bins and does not resolve dynamics at finer temporal scales.
6.  **PCA interpretation:** the first two principal components explain
    only a small fraction of total variance. The two-dimensional
    projection is therefore an incomplete representation of population
    activity.
7.  **Feature importance:** permutation importance is model- and
    dataset-dependent. It does not establish causal neuronal
    contributions or physiological selectivity.
8.  **Statistical scope:** the permutation test evaluates the observed
    SVM performance against the specified label-permutation null model.
    It does not demonstrate that SVM outperforms the other classifiers
    statistically.

## Reproducibility

For reproducibility, retain:

-   the Conda environment specification (`environment.yml`);
-   the numbered analysis scripts and their parameter settings;
-   the Allen Brain Observatory source dataset and session identifier
    (`757216464`);
-   the generated numerical outputs in `results/`;
-   the selected figures in `figures/`;
-   the trained model files in `models/`.

The raw NWB recording and local AllenSDK cache are not distributed in
this repository. Users must obtain the corresponding session data from
the Allen Brain Observatory and configure the local data paths before
executing the complete workflow.

Before publication, verify that all relative figure links in this README
resolve to files in the repository's top-level `figures/` directory and
that no large raw recordings, cache files, or temporary data are
committed.

## References

1.  **Allen Institute for Brain Science.** Allen Brain Observatory --
    Visual Coding. <https://observatory.brain-map.org/visualcoding>
2.  **Allen Institute for Brain Science.** AllenSDK documentation.
    <https://allensdk.readthedocs.io/>
3.  **Rübel, O. et al. (2022).** The Neurodata Without Borders ecosystem
    for neurophysiological data science. *eLife*, 11, e78362.
    <https://doi.org/10.7554/eLife.78362>
4.  **Pedregosa, F. et al. (2011).** Scikit-learn: Machine Learning in
    Python. *Journal of Machine Learning Research*, 12, 2825--2830.
    <https://jmlr.org/papers/v12/pedregosa11a.html>
5.  **Virtanen, P. et al. (2020).** SciPy 1.0: Fundamental Algorithms
    for Scientific Computing in Python. *Nature Methods*, 17, 261--272.
    <https://doi.org/10.1038/s41592-019-0686-2>
6.  **Harris, C. R. et al. (2020).** Array programming with NumPy.
    *Nature*, 585, 357--362. <https://doi.org/10.1038/s41586-020-2649-2>
7.  **McKinney, W. (2010).** Data Structures for Statistical Computing
    in Python. *Proceedings of the 9th Python in Science Conference*,
    56--61. <https://doi.org/10.25080/Majora-92bf1922-00a>

------------------------------------------------------------------------

**Project:** Neural Machine Learning -- Neuroinformatics Portfolio\
**Data source:** Allen Brain Observatory -- Visual Coding Neuropixels\
**Primary task:** Multiclass decoding of visual stimulus orientation
