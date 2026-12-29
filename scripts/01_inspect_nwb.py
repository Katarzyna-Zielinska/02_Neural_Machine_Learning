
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

OUTPUT_SESSION = (
    RESULTS_DIR / "session_inspection_summary.csv"
)

OUTPUT_STIMULI = (
    RESULTS_DIR / "stimulus_inventory.csv"
)

OUTPUT_INVALID = (
    RESULTS_DIR / "invalid_time_intervals.csv"
)


# ============================================================
# LOAD ALLEN BRAIN OBSERVATORY SESSION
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
# LOAD SESSION TABLES
# ============================================================

print("\n========== LOADING SESSION TABLES ==========")

units = session.units.copy()
probes = session.probes.copy()
channels = session.channels.copy()
stimuli = session.stimulus_presentations.copy()
invalid_times = session.invalid_times.copy()

print("Units:", len(units))
print("Probes:", len(probes))
print("Channels:", len(channels))
print("Stimulus presentations:", len(stimuli))
print("Invalid time intervals:", len(invalid_times))


# ============================================================
# SESSION METADATA
# ============================================================

print("\n========== SESSION METADATA ==========")

sessions_table = cache.get_session_table()

if SESSION_ID not in sessions_table.index:
    raise ValueError(
        f"Session {SESSION_ID} not found in session table."
    )

session_metadata = sessions_table.loc[SESSION_ID]

metadata_fields = [
    "session_type",
    "specimen_id",
    "age_in_days",
    "sex",
    "genotype"
]

summary_rows = []

for field in metadata_fields:

    value = (
        session_metadata[field]
        if field in session_metadata.index
        else None
    )

    summary_rows.append({

        "parameter": field,

        "value": value

    })

    print(f"{field}: {value}")


# ============================================================
# SESSION STRUCTURE SUMMARY
# ============================================================

print("\n========== SESSION STRUCTURE ==========")

summary_rows.extend([

    {
        "parameter": "session_id",
        "value": SESSION_ID
    },

    {
        "parameter": "number_of_units",
        "value": len(units)
    },

    {
        "parameter": "number_of_probes",
        "value": len(probes)
    },

    {
        "parameter": "number_of_channels",
        "value": len(channels)
    },

    {
        "parameter": "number_of_stimulus_presentations",
        "value": len(stimuli)
    },

    {
        "parameter": "number_of_invalid_intervals",
        "value": len(invalid_times)
    }

])

session_summary = pd.DataFrame(summary_rows)

session_summary.to_csv(
    OUTPUT_SESSION,
    index=False
)

print("Session summary saved:", OUTPUT_SESSION)


# ============================================================
# UNIT METADATA
# ============================================================

print("\n========== UNIT METADATA ==========")

if units.index.has_duplicates:
    raise ValueError(
        "Duplicate neuronal unit IDs detected."
    )

unit_ids = units.index.to_numpy()

if len(unit_ids) == 0:
    raise ValueError(
        "No neuronal units found."
    )

print("Number of unique units:", len(unit_ids))

if "ecephys_structure_acronym" in units.columns:

    print("\nUnits by brain structure:")

    print(
        units["ecephys_structure_acronym"]
        .value_counts(dropna=False)
        .to_string()
    )

if "probe_id" in units.columns:

    print("\nUnits by probe:")

    print(
        units["probe_id"]
        .value_counts(dropna=False)
        .to_string()
    )


# ============================================================
# PROBE AND CHANNEL METADATA
# ============================================================

print("\n========== PROBE AND CHANNEL INFORMATION ==========")

if "description" in probes.columns:

    print("Probe descriptions:")

    print(
        probes["description"]
        .value_counts(dropna=False)
        .to_string()
    )

if "ecephys_structure_acronym" in channels.columns:

    print("\nChannel brain structures:")

    print(
        channels["ecephys_structure_acronym"]
        .value_counts(dropna=False)
        .head(20)
        .to_string()
    )


# ============================================================
# STIMULUS INVENTORY
# ============================================================

print("\n========== STIMULUS INVENTORY ==========")

if "stimulus_name" not in stimuli.columns:
    raise ValueError(
        "Missing stimulus_name column."
    )

stimulus_inventory = (
    stimuli.groupby(
        "stimulus_name",
        dropna=False
    )
    .size()
    .reset_index(name="presentation_count")
    .sort_values(
        "presentation_count",
        ascending=False
    )
)

stimulus_inventory.to_csv(
    OUTPUT_STIMULI,
    index=False
)

print(
    stimulus_inventory.to_string(index=False)
)

print("Stimulus inventory saved:", OUTPUT_STIMULI)


# ============================================================
# GABOR STIMULUS INSPECTION
# ============================================================

print("\n========== GABOR STIMULUS INSPECTION ==========")

gabors = stimuli[
    stimuli["stimulus_name"] == "gabors"
].copy()

if len(gabors) == 0:
    raise ValueError(
        "No Gabor presentations found."
    )

print("Gabor presentations:", len(gabors))

for column in [
    "orientation",
    "spatial_frequency",
    "temporal_frequency",
    "contrast"
]:

    if column in gabors.columns:

        print(f"\n{column}:")

        print(
            gabors[column]
            .value_counts(dropna=False)
            .sort_index()
            .to_string()
        )


# ============================================================
# INVALID TIME INTERVALS
# ============================================================

print("\n========== INVALID TIME INTERVALS ==========")

if len(invalid_times) > 0:

    print(
        invalid_times.to_string(index=False)
    )

    invalid_output = invalid_times.copy()

    if "tags" in invalid_output.columns:

        invalid_output["tags"] = (
            invalid_output["tags"].astype(str)
        )

else:

    invalid_output = pd.DataFrame(
        columns=[
            "start_time",
            "stop_time",
            "tags"
        ]
    )

invalid_output.to_csv(
    OUTPUT_INVALID,
    index=False
)

print("Invalid intervals saved:", OUTPUT_INVALID)


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n========== FINAL VALIDATION ==========")

if len(units) != 959:
    print(
        "WARNING: Unit count differs from the previously "
        "documented value of 959."
    )

if len(gabors) != 3645:
    print(
        "WARNING: Gabor presentation count differs from "
        "the previously documented value of 3645."
    )

print("Session ID:", SESSION_ID)

print("Number of units:", len(units))

print("Number of probes:", len(probes))

print("Number of channels:", len(channels))

print("Number of Gabor presentations:", len(gabors))

print("\nSaved files:")

print(OUTPUT_SESSION)

print(OUTPUT_STIMULI)

print(OUTPUT_INVALID)

print("\n========== SESSION INSPECTION COMPLETE ==========")
