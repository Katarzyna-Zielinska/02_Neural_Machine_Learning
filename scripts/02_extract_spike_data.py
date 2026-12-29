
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

OUTPUT_SPIKES = (
    RESULTS_DIR / "spike_times_extracted.npz"
)

OUTPUT_UNITS = (
    RESULTS_DIR / "extracted_unit_metadata.csv"
)

OUTPUT_SUMMARY = (
    RESULTS_DIR / "spike_times_extraction_summary.csv"
)


# ============================================================
# LOAD ALLEN SESSION
# ============================================================

print("\n========== LOADING ALLEN SESSION ==========")

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(MANIFEST_PATH)

cache = EcephysProjectCache.from_warehouse(
    manifest=str(MANIFEST_PATH),
    timeout=3600
)

session = cache.get_session_data(SESSION_ID)

print("Session loaded:", SESSION_ID)


# ============================================================
# EXTRACT UNIT METADATA AND SPIKE TIMES
# ============================================================

print("\n========== EXTRACTING SPIKE DATA ==========")

units = session.units.copy()

spike_times_dict = session.spike_times

unit_ids = units.index.to_numpy()

if len(unit_ids) == 0:
    raise ValueError(
        "No neuronal units found."
    )

if units.index.has_duplicates:
    raise ValueError(
        "Duplicate unit IDs detected."
    )

if len(unit_ids) != len(spike_times_dict):
    raise ValueError(
        "Mismatch between unit metadata and spike time dictionary."
    )

missing_units = [
    unit_id
    for unit_id in unit_ids
    if unit_id not in spike_times_dict
]

if missing_units:
    raise ValueError(
        f"Missing spike times for {len(missing_units)} units."
    )

print("Number of units:", len(unit_ids))


# ============================================================
# VALIDATE SPIKE TIMES
# ============================================================

print("\n========== VALIDATING SPIKE TIMES ==========")

spike_arrays = []

offsets = [0]

spike_counts_per_unit = []

for index, unit_id in enumerate(unit_ids):

    times = np.asarray(
        spike_times_dict[unit_id],
        dtype=np.float64
    )

    if times.ndim != 1:
        raise ValueError(
            f"Spike times for unit {unit_id} are not one-dimensional."
        )

    if not np.all(np.isfinite(times)):
        raise ValueError(
            f"Non-finite spike times detected for unit {unit_id}."
        )

    if np.any(times < 0):
        raise ValueError(
            f"Negative spike times detected for unit {unit_id}."
        )

    if np.any(np.diff(times) < 0):
        raise ValueError(
            f"Spike times are not sorted for unit {unit_id}."
        )

    spike_arrays.append(times)

    spike_counts_per_unit.append(len(times))

    offsets.append(
        offsets[-1] + len(times)
    )

    if (index + 1) % 100 == 0:

        print(
            f"Validated {index + 1}/{len(unit_ids)} units"
        )


# ============================================================
# COMBINE SPIKE TIMES
# ============================================================

print("\n========== COMBINING SPIKE TIMES ==========")

if len(spike_arrays) == 0:
    raise ValueError(
        "No spike time arrays available."
    )

all_spike_times = np.concatenate(
    spike_arrays
).astype(np.float64, copy=False)

offsets = np.asarray(
    offsets,
    dtype=np.int64
)

spike_counts_per_unit = np.asarray(
    spike_counts_per_unit,
    dtype=np.int64
)

if offsets[-1] != len(all_spike_times):
    raise ValueError(
        "Spike time offsets do not match combined array."
    )

if len(offsets) != len(unit_ids) + 1:
    raise ValueError(
        "Unexpected offsets array length."
    )

print("Combined spike times:", len(all_spike_times))

print("Number of units:", len(unit_ids))

print("Offsets:", offsets.shape)


# ============================================================
# SAVE EXTRACTED SPIKE DATA
# ============================================================

print("\n========== SAVING SPIKE DATA ==========")

np.savez_compressed(
    OUTPUT_SPIKES,

    unit_ids=unit_ids,

    spike_times=all_spike_times,

    offsets=offsets

)

print("Spike data saved:", OUTPUT_SPIKES)


# ============================================================
# SAVE UNIT METADATA
# ============================================================

print("\n========== SAVING UNIT METADATA ==========")

unit_metadata = units.copy()

unit_metadata.insert(
    0,
    "unit_id",
    unit_ids
)

unit_metadata.to_csv(
    OUTPUT_UNITS,
    index=False
)

print("Unit metadata saved:", OUTPUT_UNITS)


# ============================================================
# EXTRACTION SUMMARY
# ============================================================

print("\n========== EXTRACTION SUMMARY ==========")

summary_df = pd.DataFrame({

    "parameter": [

        "session_id",

        "number_of_units",

        "total_spike_count",

        "mean_spikes_per_unit",

        "median_spikes_per_unit",

        "minimum_spikes_per_unit",

        "maximum_spikes_per_unit"

    ],

    "value": [

        SESSION_ID,

        len(unit_ids),

        len(all_spike_times),

        float(np.mean(spike_counts_per_unit)),

        float(np.median(spike_counts_per_unit)),

        int(np.min(spike_counts_per_unit)),

        int(np.max(spike_counts_per_unit))

    ]

})

summary_df.to_csv(
    OUTPUT_SUMMARY,
    index=False
)

print(
    summary_df.to_string(index=False)
)

print("Summary saved:", OUTPUT_SUMMARY)


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n========== FINAL VALIDATION ==========")

saved_data = np.load(
    OUTPUT_SPIKES,
    allow_pickle=False
)

saved_unit_ids = saved_data["unit_ids"]

saved_spike_times = saved_data["spike_times"]

saved_offsets = saved_data["offsets"]

if not np.array_equal(
    saved_unit_ids,
    unit_ids
):
    raise ValueError(
        "Saved unit IDs do not match original unit IDs."
    )

if len(saved_spike_times) != len(all_spike_times):
    raise ValueError(
        "Saved spike time count does not match original count."
    )

if not np.array_equal(
    saved_offsets,
    offsets
):
    raise ValueError(
        "Saved offsets do not match original offsets."
    )

print("Saved data successfully validated.")

print("Number of units:", len(saved_unit_ids))

print("Total spike times:", len(saved_spike_times))

print("\nSaved files:")

print(OUTPUT_SPIKES)

print(OUTPUT_UNITS)

print(OUTPUT_SUMMARY)

print("\n========== SPIKE DATA EXTRACTION COMPLETE ==========")
