
"""NeuroSelect EEG inspection pipeline.

Phase 2: connect to real EDF EEG datasets and inspect them reliably.

This module discovers EDF files, loads recording metadata, inspects EEG
channels, checks montage compatibility, and optionally plots short EEG
segments. It does not train models or fabricate data.

CHB-MIT recordings use bipolar derivations. These must not be confused
with individual monopolar 10-20 electrode labels.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import mne
import numpy as np

from config import PROCESSED_DATA_DIR, PLOTS_DIR, RAW_DATA_DIR

logger = logging.getLogger(__name__)

EDF_SUFFIXES = (".edf", ".edf.gz")

# The 22 planned CHB-MIT bipolar derivations.
# T8-P8-0 / T8-P8-1 are treated as variants of the same derivation.
PLANNED_BIPOLAR_DERIVATIONS = (
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FZ-CZ",
    "CZ-PZ",
    "P7-T7",
    "T7-FT9",
    "FT9-FT10",
    "FT10-T8",
)

# Individual 10-20 labels are retained for identifying monopolar channels.
# They are NOT equivalent to the bipolar derivations above.
PLANNED_REFERENCE_CHANNELS = (
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ", "FPZ",
    "A1", "A2",
)


def discover_edf_files(root: str | Path | None = None) -> list[Path]:
    """Recursively discover EDF and EDF.GZ files."""
    if root is None:
        root = RAW_DATA_DIR

    root = Path(root)

    if not root.is_dir():
        logger.warning("Data root does not exist: %s", root)
        return []

    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.name.lower().endswith(EDF_SUFFIXES)
    )


def load_edf(path: str | Path, preload: bool = False):
    """Load an EDF file using MNE. Metadata-only loading is the default."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"EDF file not found: {path}")

    logger.info("Loading EDF (preload=%s): %s", preload, path.name)

    return mne.io.read_raw_edf(
        path,
        preload=preload,
        verbose="ERROR",
    )


def _format_timedelta(seconds: float) -> str:
    seconds = float(seconds)

    if seconds < 60:
        return f"{seconds:.2f} seconds"

    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60

    return (
        f"{minutes} min {remainder:.1f} s "
        f"({seconds:.2f} s total)"
    )


def get_channel_names(raw) -> list[str]:
    """Return original channel names without modifying them."""
    return list(raw.ch_names)


def get_eeg_channel_names(raw) -> list[str]:
    """Return names of channels identified by MNE as EEG."""
    types = raw.get_channel_types()

    return [
        name
        for name, channel_type in zip(raw.ch_names, types)
        if channel_type.lower() == "eeg"
    ]


def get_sampling_frequency(raw) -> float:
    """Return the recording sampling frequency in Hz."""
    return float(raw.info["sfreq"])


def get_duration(raw) -> float:
    """Return recording duration in seconds."""
    sfreq = get_sampling_frequency(raw)

    if sfreq <= 0:
        return 0.0

    return float(raw.n_times) / sfreq


def get_number_of_channels(raw) -> int:
    return len(raw.ch_names)


def get_annotations(raw, max_items: int = 50) -> list[dict]:
    """Return a limited summary of EDF annotations."""
    if max_items < 0:
        raise ValueError("max_items cannot be negative.")

    annotations = raw.annotations
    output = []

    for index in range(min(len(annotations), max_items)):
        output.append({
            "onset": float(annotations.onset[index]),
            "duration": float(annotations.duration[index]),
            "description": str(annotations.description[index]),
            "channels": list(annotations.ch_names[index]),
        })

    return output


def get_measurement_date(raw):
    """Return measurement date without timezone information, if available."""
    date = raw.info.get("meas_date")

    if date is None:
        return None

    try:
        return date.replace(tzinfo=None)
    except (AttributeError, TypeError):
        return date


def get_channel_types(raw) -> dict[str, str]:
    """Return channel-name to channel-type mapping."""
    return {
        name: str(channel_type)
        for name, channel_type in zip(
            raw.ch_names,
            raw.get_channel_types(),
        )
    }


def inspect_raw(raw) -> None:
    """Print useful recording metadata."""
    print(f"  Number of channels          : {get_number_of_channels(raw)}")
    print(f"  Channel names               : {', '.join(get_channel_names(raw))}")
    print(f"  Sampling frequency          : {get_sampling_frequency(raw):g} Hz")
    print(f"  Recording duration          : {_format_timedelta(get_duration(raw))}")
    print(f"  Number of samples           : {raw.n_times}")

    types = get_channel_types(raw)

    print(
        f"  Channel types               : "
        f"{', '.join(sorted(set(types.values())))}"
    )

    date = get_measurement_date(raw)

    print(
        f"  Measurement date            : "
        f"{date.isoformat() if date else 'Not available'}"
    )

    annotation_count = len(raw.annotations)
    print(f"  Annotations                 : {annotation_count} total")


def _normalize_channel_label(label: str) -> str:
    """Normalize a channel label for monopolar-name comparison."""
    name = str(label).strip().upper()

    for suffix in (
        "-AVREF", "_AVREF",
        "-REF", "_REF",
        "-AV", "_AV",
    ):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break

    return re.sub(r"[-_\s]", "", name)


def get_standardized_channel_names(raw) -> dict[str, str]:
    """Map original names to normalized identifiers."""
    return {
        name: _normalize_channel_label(name)
        for name in get_channel_names(raw)
    }


def build_channel_mapping(raw) -> dict[str, str]:
    """Compatibility alias for standardized channel mapping."""
    return get_standardized_channel_names(raw)


def identify_standard_eeg_channels(raw) -> dict[str, str]:
    """Identify channels matching individual 10-20 electrode labels.

    Bipolar derivations such as FP1-F7 are deliberately not returned here.
    """
    valid = {
        _normalize_channel_label(name)
        for name in PLANNED_REFERENCE_CHANNELS
    }

    mapping = {}

    for original, normalized in get_standardized_channel_names(raw).items():
        if normalized in valid:
            mapping[original] = normalized

    return mapping


def _normalize_bipolar_derivation(label: str) -> str:
    """Normalize bipolar derivations while preserving electrode boundaries.

    Examples:
        FP1-F7   -> FP1-F7
        T8-P8-0  -> T8-P8
        T8-P8-1  -> T8-P8
    """
    parts = [
        part.strip().upper()
        for part in str(label).split("-")
        if part.strip()
    ]

    # Remove only the final EDF channel variant suffix.
    if len(parts) >= 3 and parts[-1] in {"0", "1"}:
        parts = parts[:-1]

    return "-".join(parts)


def get_bipolar_derivation_mapping(raw) -> dict[str, str]:
    """Map original EEG channel names to normalized bipolar derivations."""
    return {
        name: _normalize_bipolar_derivation(name)
        for name in get_eeg_channel_names(raw)
    }


def find_duplicate_derivation_groups(raw) -> dict[str, list[str]]:
    """Find channel names that represent the same normalized derivation.

    This identifies possible duplicate variants by naming convention.
    It does not claim that their complete EEG signals are identical.
    """
    groups: dict[str, list[str]] = {}

    for original, normalized in get_bipolar_derivation_mapping(raw).items():
        groups.setdefault(normalized, []).append(original)

    return {
        derivation: names
        for derivation, names in groups.items()
        if len(names) > 1
    }


def get_unique_bipolar_derivations(raw) -> list[str]:
    """Return unique normalized bipolar derivation names."""
    return sorted(set(get_bipolar_derivation_mapping(raw).values()))


def check_compatibility(raw) -> dict:
    """Check whether an EDF supports the planned channel comparison.

    Compatibility requires:
    - At least four unique EEG derivations.
    - A positive, finite sampling frequency.
    - A positive recording duration.

    Full 22-derivation compatibility is reported separately.
    """
    eeg_channels = get_eeg_channel_names(raw)
    unique_derivations = get_unique_bipolar_derivations(raw)
    duplicate_groups = find_duplicate_derivation_groups(raw)

    sfreq = get_sampling_frequency(raw)
    reasons: list[str] = []

    compatible = True

    if not eeg_channels:
        compatible = False
        reasons.append("No EEG channels detected.")

    if len(unique_derivations) < 4:
        compatible = False
        reasons.append(
            f"Only {len(unique_derivations)} unique EEG derivations found; "
            "at least 4 are required."
        )

    if not np.isfinite(sfreq) or sfreq <= 0:
        compatible = False
        duration = 0.0
        reasons.append("Invalid or unusable sampling frequency.")
    else:
        duration = get_duration(raw)

        if not np.isfinite(duration) or duration <= 0:
            compatible = False
            reasons.append("Recording duration is zero or invalid.")

    planned = {
        _normalize_bipolar_derivation(name)
        for name in PLANNED_BIPOLAR_DERIVATIONS
    }

    available = set(unique_derivations)
    matched = sorted(planned & available)
    missing = sorted(planned - available)

    full_22_compatible = len(matched) == len(planned)

    if duplicate_groups:
        reasons.append(
            "Possible duplicate derivation variants detected: "
            + ", ".join(
                f"{key} ({', '.join(value)})"
                for key, value in duplicate_groups.items()
            )
        )

    if compatible:
        reasons.append(
            f"{len(eeg_channels)} EEG channel(s), "
            f"{len(unique_derivations)} unique derivation(s), "
            f"{sfreq:g} Hz."
        )

    return {
        "eeg_channels": len(eeg_channels),
        "unique_eeg_derivations": len(unique_derivations),
        "sampling_frequency": sfreq,
        "duration": duration,
        "compatible": compatible,
        "full_22_compatible": full_22_compatible,
        "matched_planned_derivations": matched,
        "missing_planned_derivations": missing,
        "duplicate_derivation_groups": duplicate_groups,
        "reasons": reasons,
    }


def print_compatibility(compat: dict, n_edf: int = 0) -> None:
    """Print a dataset compatibility report."""
    print()
    print("DATASET COMPATIBILITY")
    print("-" * 24)
    print(f"EDF files found: {n_edf}")
    print(f"EEG channels: {compat['eeg_channels']}")
    print(f"Unique EEG derivations: {compat['unique_eeg_derivations']}")
    print(f"Sampling frequency: {compat['sampling_frequency']:g} Hz")
    print(f"Duration: {compat['duration']:.2f} seconds")

    print(
        "22-derivation compatibility: "
        f"{'YES' if compat['full_22_compatible'] else 'NO'}"
    )

    print(
        "4-or-more derivations available: "
        f"{'YES' if compat['compatible'] else 'NO'}"
    )

    for reason in compat["reasons"]:
        print(f"Reason: {reason}")


def print_dataset_summary(
    edf_files: list[Path],
    max_files: int = 5,
) -> None:
    """Print a concise summary of discovered EDF files."""
    if max_files < 0:
        raise ValueError("max_files cannot be negative.")

    print(f"EDF files found: {len(edf_files)}")

    for path in edf_files[:max_files]:
        print(f"  - {path.name}")

    if len(edf_files) > max_files:
        print(f"  ... and {len(edf_files) - max_files} more")


def plot_eeg_segment(
    raw,
    duration: float = 10.0,
    channels: list[str] | None = None,
    save_path: str | Path | None = None,
):
    """Plot a short EEG segment, loading only requested channels and samples."""
    duration = float(duration)

    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be a finite positive number.")

    sfreq = get_sampling_frequency(raw)
    recording_duration = get_duration(raw)

    if sfreq <= 0 or recording_duration <= 0:
        print("  No usable EEG data available to plot.")
        return None

    start_sample = 0
    stop_sample = min(
        int(round(duration * sfreq)),
        raw.n_times,
    )

    if stop_sample <= start_sample:
        print("  No data available to plot.")
        return None

    if channels is None:
        selected_channels = get_eeg_channel_names(raw)[:8]
    else:
        if not channels:
            print("  No channels selected for plotting.")
            return None

        unknown = [
            name for name in channels
            if name not in raw.ch_names
        ]

        if unknown:
            raise ValueError(
                f"Unknown channel name(s): {', '.join(unknown)}"
            )

        selected_channels = channels[:8]

    if not selected_channels:
        print("  No EEG channels available to plot.")
        return None

    # Read only the selected channels and requested time segment.
    data = raw.get_data(
        picks=selected_channels,
        start=start_sample,
        stop=stop_sample,
    )

    times = np.arange(start_sample, stop_sample) / sfreq

    if data.size == 0:
        print("  No EEG samples available to plot.")
        return None

    import matplotlib

    if save_path is not None:
        matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    n_rows = len(selected_channels)

    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(10, 0.8 * n_rows + 1),
        sharex=True,
        squeeze=False,
    )

    axes = axes.ravel()

    for index, (ax, name) in enumerate(zip(axes, selected_channels)):
        ax.plot(times, data[index], linewidth=0.5)
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"EEG segment with shape {data.shape}")
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            save_path,
            dpi=120,
            bbox_inches="tight",
        )

        plt.close(fig)
        print(f"  Saved inspection plot: {save_path}")
        return save_path

    plt.show()
    plt.close(fig)
    return None
