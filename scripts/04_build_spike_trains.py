
from pathlib import Path

import numpy as np
import pandas as pd

from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
    EcephysProjectCache
)


# ============================================================
# CONFIGURATION
# ============================================================

SESSION_ID = 757216464

MANIFEST_PATH = Path("data/allen_cache/manifest.json")

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESPONSE_WINDOW = 0.200
BIN_WIDTH = 0.050

BIN_EDGES = np.arange(
    0.0,
    RESPONSE_WINDOW + BIN_WIDTH,
    BIN_WIDTH
)

N_BINS = len(BIN_EDGES) - 1


# ============================================================
# LOAD SESSION
# ============================================================

print("\n========== LOADING SESSION ==========")

cache = EcephysProjectCache.from_warehouse(
    manifest=str(MANIFEST_PATH),
    timeout=3600
)

session = cache.get_session_data(SESSION_ID)

print("Session:", SESSION_ID)


# ============================================================
# LOAD UNIT AND STIMULUS DATA
# ============================================================

print("\n========== LOADING SPIKE AND STIMULUS DATA ==========")

units = session.units.copy()
spike_times = session.spike_times
stimuli = session.stimulus_presentations

gabors = stimuli[
    stimuli["stimulus_name"] == "gabors"
].copy()

# Preserve original presentation IDs before resetting the index.
gabors = gabors.reset_index()

gabors = gabors.sort_values(
    "start_time"
).reset_index(drop=True)

unit_ids = units.index.to_numpy()

print("Number of units:", len(unit_ids))
print("Number of Gabor presentations:", len(gabors))


# ============================================================
# VALIDATE DATA
# ============================================================

print("\n========== VALIDATING DATA ==========")

required_columns = [
    "stimulus_presentation_id",
    "start_time",
    "stop_time",
    "orientation",
    "stimulus_condition_id"
]

missing_columns = [
    column for column in required_columns
    if column not in gabors.columns
]

if missing_columns:
    raise ValueError(
        f"Missing stimulus columns: {missing_columns}"
    )

if len(gabors) == 0:
    raise ValueError("No Gabor presentations found.")

if len(unit_ids) != len(spike_times):
    raise ValueError(
        "Mismatch between unit metadata and spike time data."
    )

missing_units = [
    unit_id for unit_id in unit_ids
    if unit_id not in spike_times
]

if missing_units:
    raise ValueError(
        f"Missing spike times for {len(missing_units)} units."
    )

if gabors["orientation"].isna().any():
    raise ValueError("Missing Gabor orientation values.")

if not np.isfinite(gabors["start_time"]).all():
    raise ValueError("Invalid stimulus start times.")

if not np.isfinite(gabors["stop_time"]).all():
    raise ValueError("Invalid stimulus stop times.")

durations = (
    gabors["stop_time"].to_numpy()
    - gabors["start_time"].to_numpy()
)

if np.any(durations < RESPONSE_WINDOW):
    raise ValueError(
        "At least one Gabor presentation is shorter "
        "than the selected 200 ms response window."
    )

print("All required data passed validation.")


# ============================================================
# CHECK INVALID TIME INTERVALS
# ============================================================

print("\n========== CHECKING INVALID TIME INTERVALS ==========")

invalid_times = session.invalid_times

invalid_overlap_count = 0

for _, interval in invalid_times.iterrows():

    overlap = (
        (gabors["start_time"] < interval["stop_time"])
        & (gabors["stop_time"] > interval["start_time"])
    )

    invalid_overlap_count += int(overlap.sum())

print("Invalid intervals:", len(invalid_times))
print(
    "Gabor presentations overlapping invalid intervals:",
    invalid_overlap_count
)

if invalid_overlap_count > 0:
    raise ValueError(
        "Gabor presentations overlap invalid recording intervals."
    )

print("No invalid interval overlaps detected.")


# ============================================================
# PREPARE SPIKE ARRAYS
# ============================================================

print("\n========== PREPARING SPIKE ARRAYS ==========")

spike_arrays = []

for unit_id in unit_ids:

    spikes = np.asarray(
        spike_times[unit_id],
        dtype=np.float64
    )

    spikes = spikes[np.isfinite(spikes)]

    if len(spikes) > 1 and np.any(np.diff(spikes) < 0):
        spikes = np.sort(spikes)

    spike_arrays.append(spikes)

print("Prepared spike arrays:", len(spike_arrays))


# ============================================================
# BUILD BINNED SPIKE COUNTS
# ============================================================

print("\n========== BUILDING BINNED SPIKE COUNTS ==========")

n_trials = len(gabors)
n_units = len(unit_ids)

spike_counts = np.zeros(
    (n_trials, n_units, N_BINS),
    dtype=np.int32
)

stimulus_starts = gabors["start_time"].to_numpy(
    dtype=np.float64
)

for trial_idx, stimulus_start in enumerate(stimulus_starts):

    edges = stimulus_start + BIN_EDGES

    for unit_idx, spikes in enumerate(spike_arrays):

        spike_positions = np.searchsorted(
            spikes,
            edges,
            side="left"
        )

        spike_counts[trial_idx, unit_idx, :] = np.diff(
            spike_positions
        )

    if (trial_idx + 1) % 500 == 0:
        print(
            f"Processed {trial_idx + 1}/{n_trials} presentations"
        )

print("Spike count matrix shape:", spike_counts.shape)


# ============================================================
# PREPARE TRIAL LABELS AND METADATA
# ============================================================

print("\n========== PREPARING TRIAL METADATA ==========")

orientations = gabors["orientation"].to_numpy(
    dtype=np.float64
)

labels = orientations.copy()

trial_metadata = pd.DataFrame({
    "stimulus_presentation_id":
        gabors["stimulus_presentation_id"].to_numpy(),

    "start_time": stimulus_starts,

    "stop_time": gabors["stop_time"].to_numpy(),

    "orientation": orientations,

    "stimulus_condition_id":
        gabors["stimulus_condition_id"].to_numpy()
})

print("\nOrientation distribution:")

print(
    trial_metadata["orientation"]
    .value_counts()
    .sort_index()
)


# ============================================================
# SAVE DATA
# ============================================================

print("\n========== SAVING DATA ==========")

npz_path = RESULTS_DIR / "spike_counts_gabor.npz"

np.savez_compressed(
    npz_path,
    spike_counts=spike_counts,
    labels=labels,
    unit_ids=unit_ids,
    bin_edges=BIN_EDGES,
    orientations=orientations
)

metadata_path = RESULTS_DIR / "gabor_trial_metadata.csv"

trial_metadata.to_csv(
    metadata_path,
    index=False
)

print("Spike counts saved to:", npz_path)
print("Trial metadata saved to:", metadata_path)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Session ID:", SESSION_ID)
print("Number of trials:", n_trials)
print("Number of units:", n_units)
print("Number of time bins:", N_BINS)

print("Response window:", RESPONSE_WINDOW, "seconds")
print("Bin width:", BIN_WIDTH, "seconds")

print("Matrix shape:", spike_counts.shape)

print(
    "Total detected spikes in response windows:",
    int(spike_counts.sum())
)

print("\nMean spike count per trial:")

print(
    float(
        spike_counts.sum(axis=(1, 2)).mean()
    )
)

print("\nMean spike count per neuron:")

print(
    float(
        spike_counts.sum(axis=(0, 2)).mean()
    )
)

print("\nNo units or trials were removed.")

print("\n========== SPIKE TRAIN CONSTRUCTION COMPLETE ==========")
