
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
    EcephysProjectCache
)


# ============================================================
# CONFIGURATION
# ============================================================

SESSION_ID = 757216464

MANIFEST_PATH = Path("data/allen_cache/manifest.json")

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SPIKE_DATA_PATH = RESULTS_DIR / "spike_counts_gabor.npz"
METADATA_PATH = RESULTS_DIR / "gabor_trial_metadata.csv"

BIN_WIDTH = 0.050

ORIENTATIONS = [0.0, 45.0, 90.0]


# ============================================================
# LOAD PREPARED DATA
# ============================================================

print("\n========== LOADING PREPARED DATA ==========")

if not SPIKE_DATA_PATH.exists():
    raise FileNotFoundError(SPIKE_DATA_PATH)

if not METADATA_PATH.exists():
    raise FileNotFoundError(METADATA_PATH)

data = np.load(SPIKE_DATA_PATH)

spike_counts = data["spike_counts"]
unit_ids = data["unit_ids"]
labels = data["labels"]
bin_edges = data["bin_edges"]

trial_metadata = pd.read_csv(METADATA_PATH)

print("Spike count matrix:", spike_counts.shape)
print("Number of units:", len(unit_ids))
print("Number of trials:", len(labels))
print("Number of time bins:", spike_counts.shape[2])


# ============================================================
# VALIDATE PREPARED DATA
# ============================================================

print("\n========== VALIDATING PREPARED DATA ==========")

if spike_counts.ndim != 3:
    raise ValueError(
        "Spike count matrix must have three dimensions."
    )

if spike_counts.shape[0] != len(trial_metadata):
    raise ValueError(
        "Mismatch between spike counts and trial metadata."
    )

if spike_counts.shape[0] != len(labels):
    raise ValueError(
        "Mismatch between spike counts and labels."
    )

if spike_counts.shape[1] != len(unit_ids):
    raise ValueError(
        "Mismatch between units and spike count matrix."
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
    np.array(ORIENTATIONS)
):
    raise ValueError(
        "Unexpected orientation classes."
    )

if not np.issubdtype(spike_counts.dtype, np.integer):
    raise ValueError(
        "Spike counts must contain integer values."
    )

n_trials, n_units, n_bins = spike_counts.shape

response_window = float(bin_edges[-1] - bin_edges[0])

bin_widths = np.diff(bin_edges)

if not np.allclose(bin_widths, BIN_WIDTH):
    raise ValueError(
        "Unexpected time-bin widths."
    )

print("Data validation successful.")


# ============================================================
# LOAD ALLEN SESSION
# ============================================================

print("\n========== LOADING ALLEN SESSION ==========")

cache = EcephysProjectCache.from_warehouse(
    manifest=str(MANIFEST_PATH),
    timeout=3600
)

session = cache.get_session_data(SESSION_ID)

units = session.units.loc[unit_ids].copy()

if not np.array_equal(
    units.index.to_numpy(),
    unit_ids
):
    raise ValueError(
        "Unit IDs do not match prepared spike count data."
    )

print("Session:", SESSION_ID)
print("Units:", len(units))


# ============================================================
# LOAD SPONTANEOUS INTERVALS
# ============================================================

print("\n========== LOADING SPONTANEOUS ACTIVITY ==========")

stimuli = session.stimulus_presentations

spontaneous = stimuli[
    stimuli["stimulus_name"] == "spontaneous"
].copy()

if spontaneous.empty:
    raise ValueError(
        "No spontaneous intervals found."
    )

spontaneous_intervals = spontaneous[
    ["start_time", "stop_time"]
].to_numpy(dtype=np.float64)

invalid_times = session.invalid_times

print(
    "Number of spontaneous intervals:",
    len(spontaneous_intervals)
)

print(
    "Number of invalid recording intervals:",
    len(invalid_times)
)


# ============================================================
# MAP INVALID INTERVALS TO PROBES
# ============================================================

print("\n========== MAPPING INVALID INTERVALS ==========")

invalid_by_probe = {}

for _, interval in invalid_times.iterrows():

    tags = interval["tags"]

    if not isinstance(
        tags,
        (list, tuple, np.ndarray)
    ):
        continue

    for tag in tags:

        try:
            probe_id = int(tag)
        except (ValueError, TypeError):
            continue

        invalid_by_probe.setdefault(
            probe_id,
            []
        ).append(
            (
                float(interval["start_time"]),
                float(interval["stop_time"])
            )
        )

print("Affected probes:")

for probe_id, intervals in invalid_by_probe.items():

    print(
        f"Probe {probe_id}: {len(intervals)} invalid interval(s)"
    )


# ============================================================
# SUBTRACT INVALID INTERVALS
# ============================================================

def subtract_invalid_intervals(
    start,
    stop,
    invalid_intervals
):
    """
    Subtract invalid recording intervals from a valid
    spontaneous interval.

    Returns a list of non-overlapping valid time segments.
    """

    segments = [(start, stop)]

    for invalid_start, invalid_stop in invalid_intervals:

        updated_segments = []

        for segment_start, segment_stop in segments:

            if (
                invalid_stop <= segment_start
                or invalid_start >= segment_stop
            ):
                updated_segments.append(
                    (segment_start, segment_stop)
                )

                continue

            if invalid_start > segment_start:

                updated_segments.append(
                    (segment_start, invalid_start)
                )

            if invalid_stop < segment_stop:

                updated_segments.append(
                    (invalid_stop, segment_stop)
                )

        segments = updated_segments

    return [
        (segment_start, segment_stop)
        for segment_start, segment_stop in segments
        if segment_stop > segment_start
    ]


# ============================================================
# CALCULATE VALID BASELINE EXPOSURE PER UNIT
# ============================================================

print("\n========== CALCULATING BASELINE EXPOSURE ==========")

baseline_exposure = np.zeros(
    n_units,
    dtype=np.float64
)

for unit_idx, unit_id in enumerate(unit_ids):

    probe_id = int(
        units.loc[unit_id, "probe_id"]
    )

    probe_invalid_intervals = invalid_by_probe.get(
        probe_id,
        []
    )

    for start, stop in spontaneous_intervals:

        valid_segments = subtract_invalid_intervals(
            float(start),
            float(stop),
            probe_invalid_intervals
        )

        baseline_exposure[unit_idx] += sum(
            segment_stop - segment_start
            for segment_start, segment_stop in valid_segments
        )

if np.any(baseline_exposure <= 0):
    raise ValueError(
        "At least one unit has no valid baseline exposure."
    )

print(
    "Minimum baseline exposure:",
    round(float(baseline_exposure.min()), 3),
    "s"
)

print(
    "Maximum baseline exposure:",
    round(float(baseline_exposure.max()), 3),
    "s"
)

print(
    "Mean baseline exposure:",
    round(float(baseline_exposure.mean()), 3),
    "s"
)


# ============================================================
# CALCULATE BASELINE FIRING RATE
# ============================================================

print("\n========== CALCULATING BASELINE FIRING RATE ==========")

spike_times = session.spike_times

baseline_spike_counts = np.zeros(
    n_units,
    dtype=np.int64
)

for unit_idx, unit_id in enumerate(unit_ids):

    spikes = np.asarray(
        spike_times[unit_id],
        dtype=np.float64
    )

    probe_id = int(
        units.loc[unit_id, "probe_id"]
    )

    probe_invalid_intervals = invalid_by_probe.get(
        probe_id,
        []
    )

    total_count = 0

    for start, stop in spontaneous_intervals:

        valid_segments = subtract_invalid_intervals(
            float(start),
            float(stop),
            probe_invalid_intervals
        )

        for segment_start, segment_stop in valid_segments:

            left = np.searchsorted(
                spikes,
                segment_start,
                side="left"
            )

            right = np.searchsorted(
                spikes,
                segment_stop,
                side="left"
            )

            total_count += right - left

    baseline_spike_counts[unit_idx] = total_count

baseline_firing_rate = (
    baseline_spike_counts / baseline_exposure
)

print("Baseline firing rate calculated.")

print(
    "Mean baseline firing rate:",
    round(float(baseline_firing_rate.mean()), 4),
    "Hz"
)


# ============================================================
# CALCULATE EVOKED FIRING RATE
# ============================================================

print("\n========== CALCULATING EVOKED FIRING RATE ==========")

# Average firing rate across all Gabor presentations.
# Shape: units x bins

mean_counts_per_bin = spike_counts.mean(axis=0)

mean_firing_rate_per_bin = (
    mean_counts_per_bin / BIN_WIDTH
)

# Mean firing rate across the full response window.
# Shape: units

evoked_firing_rate = (
    spike_counts.sum(axis=(0, 2))
    / (n_trials * response_window)
)

# Mean firing rate for each unit and orientation.

orientation_firing_rates = {}

for orientation in ORIENTATIONS:

    mask = labels == orientation

    orientation_counts = spike_counts[mask]

    orientation_firing_rates[orientation] = (
        orientation_counts.sum(axis=(0, 2))
        / (mask.sum() * response_window)
    )

print("Evoked firing rate calculated.")


# ============================================================
# CREATE UNIT-LEVEL SUMMARY
# ============================================================

print("\n========== CREATING UNIT SUMMARY ==========")

unit_summary = pd.DataFrame({

    "unit_id": unit_ids,

    "probe_id": units["probe_id"].to_numpy(),

    "baseline_spike_count": baseline_spike_counts,

    "baseline_exposure": baseline_exposure,

    "baseline_firing_rate": baseline_firing_rate,

    "evoked_spike_count": spike_counts.sum(axis=(0, 2)),

    "evoked_firing_rate": evoked_firing_rate

})

for orientation in ORIENTATIONS:

    column_name = (
        f"firing_rate_orientation_{int(orientation)}"
    )

    unit_summary[column_name] = (
        orientation_firing_rates[orientation]
    )

unit_summary["evoked_minus_baseline"] = (
    unit_summary["evoked_firing_rate"]
    - unit_summary["baseline_firing_rate"]
)

unit_summary["evoked_to_baseline_ratio"] = (
    unit_summary["evoked_firing_rate"]
    / unit_summary["baseline_firing_rate"].replace(0, np.nan)
)

unit_summary.to_csv(
    RESULTS_DIR / "firing_rate_by_unit.csv",
    index=False
)

print("Unit summary saved.")


# ============================================================
# CREATE TIME-BIN SUMMARY
# ============================================================

print("\n========== CREATING TIME-BIN SUMMARY ==========")

bin_summary_rows = []

for bin_idx in range(n_bins):

    bin_start = bin_edges[bin_idx]
    bin_stop = bin_edges[bin_idx + 1]

    for orientation in ORIENTATIONS:

        mask = labels == orientation

        rates = (
            spike_counts[mask, :, bin_idx].mean(axis=0)
            / BIN_WIDTH
        )

        bin_summary_rows.append({

            "orientation": orientation,

            "bin_index": bin_idx + 1,

            "bin_start": bin_start,

            "bin_stop": bin_stop,

            "mean_population_firing_rate": rates.mean(),

            "median_population_firing_rate": np.median(rates),

            "std_population_firing_rate": rates.std()

        })

bin_summary = pd.DataFrame(
    bin_summary_rows
)

bin_summary.to_csv(
    RESULTS_DIR / "firing_rate_by_time_bin.csv",
    index=False
)

print("Time-bin summary saved.")


# ============================================================
# POPULATION SUMMARY
# ============================================================

print("\n========== POPULATION SUMMARY ==========")

population_rows = []

for orientation in ORIENTATIONS:

    rates = orientation_firing_rates[orientation]

    population_rows.append({

        "orientation": orientation,

        "number_of_trials": int(
            np.sum(labels == orientation)
        ),

        "mean_firing_rate": rates.mean(),

        "median_firing_rate": np.median(rates),

        "std_firing_rate": rates.std()

    })

population_summary = pd.DataFrame(
    population_rows
)

print(
    population_summary.round(4).to_string(index=False)
)

population_summary.to_csv(
    RESULTS_DIR / "firing_rate_by_orientation.csv",
    index=False
)


# ============================================================
# FIGURE 1: BASELINE VS EVOKED FIRING RATE
# ============================================================

print("\n========== GENERATING FIGURES ==========")

sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(
    figsize=(8, 7)
)

sns.scatterplot(
    data=unit_summary,
    x="baseline_firing_rate",
    y="evoked_firing_rate",
    alpha=0.55,
    s=25,
    ax=ax
)

max_rate = max(
    unit_summary["baseline_firing_rate"].max(),
    unit_summary["evoked_firing_rate"].max()
)

ax.plot(
    [0, max_rate],
    [0, max_rate],
    linestyle="--",
    linewidth=1.5,
    label="Equal firing rate"
)

ax.set_title(
    "Baseline vs Evoked Firing Rate"
)

ax.set_xlabel(
    "Baseline firing rate (Hz)"
)

ax.set_ylabel(
    "Evoked firing rate (Hz)"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "baseline_vs_evoked_firing_rate.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 2: FIRING RATE BY ORIENTATION
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)

sns.barplot(
    data=population_summary,
    x="orientation",
    y="mean_firing_rate",
    ax=ax
)

ax.set_title(
    "Mean Population Firing Rate by Orientation"
)

ax.set_xlabel(
    "Gabor orientation (degrees)"
)

ax.set_ylabel(
    "Mean firing rate (Hz)"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "firing_rate_by_orientation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 3: TEMPORAL FIRING RATE
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)

sns.lineplot(
    data=bin_summary,
    x="bin_start",
    y="mean_population_firing_rate",
    hue="orientation",
    marker="o",
    ax=ax
)

ax.set_title(
    "Population Firing Rate Across Time Bins"
)

ax.set_xlabel(
    "Time after stimulus onset (s)"
)

ax.set_ylabel(
    "Mean firing rate (Hz)"
)

ax.legend(
    title="Orientation"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "firing_rate_temporal_profile.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Session ID:", SESSION_ID)

print("Number of units:", n_units)

print("Number of Gabor trials:", n_trials)

print("Number of time bins:", n_bins)

print(
    "Response window:",
    round(response_window, 3),
    "s"
)

print(
    "Mean baseline exposure:",
    round(float(baseline_exposure.mean()), 3),
    "s"
)

print(
    "Mean baseline firing rate:",
    round(float(baseline_firing_rate.mean()), 4),
    "Hz"
)

print(
    "Mean evoked firing rate:",
    round(float(evoked_firing_rate.mean()), 4),
    "Hz"
)

print("\nMean firing rate by orientation:")

print(
    population_summary[
        ["orientation", "mean_firing_rate"]
    ].round(4).to_string(index=False)
)

print("\nSaved tables:")

print("results/firing_rate_by_unit.csv")

print("results/firing_rate_by_time_bin.csv")

print("results/firing_rate_by_orientation.csv")

print("\nSaved figures:")

print("results/figures/baseline_vs_evoked_firing_rate.png")

print("results/figures/firing_rate_by_orientation.png")

print("results/figures/firing_rate_temporal_profile.png")

print("\nNo units or trials were removed.")

print("\n========== FIRING RATE ANALYSIS COMPLETE ==========")
