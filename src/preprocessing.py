
"""NeuroSelect EEG preprocessing and segmentation.

Phase 3: prepare real EEG recordings for electrode selection and model
training. This module does not train models or generate synthetic data.

Typical workflow:
    select_channels -> crop -> filter -> normalize -> segment

For model evaluation, fit normalization statistics on training data only
and reuse those statistics for validation/test data.
"""

from __future__ import annotations

import logging
import re

import numpy as np

from eeg_pipeline import (
    get_channel_names,
    get_channel_types,
    get_sampling_frequency,
)

try:
    import mne
except ImportError:  # pragma: no cover
    mne = None

logger = logging.getLogger(__name__)

DEFAULT_LOW_FREQ = 0.5
DEFAULT_HIGH_FREQ = 40.0

# A 50 Hz notch is normally unnecessary after a 40 Hz low-pass.
# Set this explicitly to 50.0 or 60.0 only when appropriate.
DEFAULT_NOTCH_FREQ = None

DEFAULT_WINDOW_SECONDS = 10.0
DEFAULT_OVERLAP_SECONDS = 5.0
DEFAULT_NORMALIZATION = "zscore"

NZERO_EPS = 1e-12


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def validate_filter_params(
    sfreq: float,
    low_freq: float | None = DEFAULT_LOW_FREQ,
    high_freq: float | None = DEFAULT_HIGH_FREQ,
    notch_freq: float | None = DEFAULT_NOTCH_FREQ,
) -> list[str]:
    """Return configuration errors for a recording's sampling frequency."""
    problems: list[str] = []

    if not np.isfinite(sfreq) or sfreq <= 0:
        return [f"Invalid sampling frequency: {sfreq!r} Hz."]

    nyquist = sfreq / 2.0

    for label, value in (
        ("Low", low_freq),
        ("High", high_freq),
        ("Notch", notch_freq),
    ):
        if value is not None and (
            not np.isfinite(value) or value <= 0
        ):
            problems.append(f"{label} frequency must be positive and finite.")

    if low_freq is not None and high_freq is not None:
        if low_freq >= high_freq:
            problems.append(
                f"Low frequency ({low_freq}) must be below "
                f"high frequency ({high_freq})."
            )

    for label, value in (("Low", low_freq), ("High", high_freq)):
        if value is not None and value >= nyquist:
            problems.append(
                f"{label} frequency ({value} Hz) must be below "
                f"Nyquist ({nyquist:g} Hz)."
            )

    if notch_freq is not None and notch_freq >= nyquist:
        problems.append(
            f"Notch frequency ({notch_freq} Hz) must be below "
            f"Nyquist ({nyquist:g} Hz)."
        )

    return problems


def filter_eeg(
    raw,
    low_freq: float | None = DEFAULT_LOW_FREQ,
    high_freq: float | None = DEFAULT_HIGH_FREQ,
    notch_freq: float | None = DEFAULT_NOTCH_FREQ,
    picks: list[str] | None = None,
    copy: bool = True,
):
    """Band-pass and optionally notch-filter selected EEG channels.

    Returns a filtered Raw object. By default, the input is not modified.

    Note: MNE may load data into memory when filtering a non-preloaded Raw
    object. For long recordings, crop the recording before filtering.
    """
    if mne is None:
        raise RuntimeError("MNE is not installed; cannot filter EEG.")

    sfreq = float(get_sampling_frequency(raw))
    problems = validate_filter_params(
        sfreq, low_freq, high_freq, notch_freq
    )
    if problems:
        raise ValueError(
            "Invalid filter configuration:\n- " + "\n- ".join(problems)
        )

    if raw.n_times < 1:
        raise ValueError("Cannot filter an empty recording.")

    working = raw.copy() if copy else raw

    eeg_names = get_eeg_channel_names(working)

    if picks is None:
        selected = eeg_names
    else:
        requested = set(picks)
        unknown = requested.difference(working.ch_names)
        if unknown:
            raise ValueError(
                f"Requested channels not found: {sorted(unknown)}"
            )

        non_eeg = requested.difference(eeg_names)
        if non_eeg:
            raise ValueError(
                f"Requested channels are not EEG channels: {sorted(non_eeg)}"
            )

        # Preserve the recording's channel order.
        selected = [name for name in working.ch_names if name in requested]

    if not selected:
        raise ValueError("No EEG channels were selected for filtering.")

    working.filter(
        l_freq=low_freq,
        h_freq=high_freq,
        picks=selected,
        method="fir",
        verbose="ERROR",
    )

    if notch_freq is not None:
        # A notch outside the retained passband has no useful effect.
        if (
            high_freq is not None
            and notch_freq >= high_freq
        ):
            logger.info(
                "Skipping %s Hz notch: it is outside the %s Hz "
                "low-pass passband.",
                notch_freq,
                high_freq,
            )
        else:
            working.notch_filter(
                freqs=[notch_freq],
                picks=selected,
                method="fir",
                verbose="ERROR",
            )

    return working


# ---------------------------------------------------------------------------
# Channel handling
# ---------------------------------------------------------------------------

def get_channels_by_type(raw) -> dict[str, list[str]]:
    """Group channel names by their MNE channel type."""
    names = get_channel_names(raw)
    types = get_channel_types(raw)

    grouped: dict[str, list[str]] = {}
    for name in names:
        channel_type = types.get(name, "misc")
        grouped.setdefault(channel_type, []).append(name)

    return grouped


def get_eeg_channel_names(raw) -> list[str]:
    """Return channel names identified by MNE as EEG."""
    return get_channels_by_type(raw).get("eeg", [])


def _channel_key(name: str) -> str:
    """Normalize case and whitespace without removing bipolar separators."""
    return re.sub(r"\s+", "", str(name)).upper()


def match_channel_requests(
    raw,
    requested: list[str],
) -> tuple[list[str], list[str]]:
    """Match exact channel derivation names, ignoring case and whitespace.

    Bipolar derivations such as FP1-F7 are treated as complete channels.
    They are never treated as equivalent to individual electrodes such as
    FP1 or F7.
    """
    available_names = get_channel_names(raw)

    lookup: dict[str, str] = {}
    for original in available_names:
        key = _channel_key(original)
        if key in lookup:
            raise ValueError(
                "Channel names become ambiguous after normalization: "
                f"{lookup[key]!r} and {original!r}."
            )
        lookup[key] = original

    matched: list[str] = []
    missing: list[str] = []
    seen: set[str] = set()

    for request in requested:
        original = lookup.get(_channel_key(request))

        if original is None:
            missing.append(request)
        elif original not in seen:
            matched.append(original)
            seen.add(original)

    return matched, missing


def select_channels(
    raw,
    requested: list[str] | None = None,
    ignore_non_eeg: bool = True,
):
    """Return (selected_raw, ignored_names, missing_channels).

    If requested is None, all EEG channels are selected.

    If requested is supplied, exact channel derivation names are matched.
    Unmatched names are reported and never synthesized.

    ignore_non_eeg is retained for API compatibility. Non-EEG channels are
    always excluded from the returned selection.
    """
    all_names = get_channel_names(raw)
    eeg_names = get_eeg_channel_names(raw)

    if requested is None:
        available = eeg_names
        missing: list[str] = []
    else:
        matched, missing = match_channel_requests(raw, requested)
        available = [name for name in matched if name in eeg_names]

        # A matching channel that is not EEG is not silently selected.
        non_eeg_matches = [name for name in matched if name not in eeg_names]
        missing.extend(non_eeg_matches)

    ignored = [name for name in all_names if name not in available]

    if not available:
        return None, ignored, missing

    selected = raw.copy()
    selected.pick(available)

    return selected, ignored, missing


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def compute_normalization_stats(
    data: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate per-channel mean and standard deviation.

    Expected input shape: (channels, samples).
    """
    data = np.asarray(data, dtype=np.float64)

    if data.ndim != 2:
        raise ValueError(
            f"Expected 2-D data (channels, samples), got {data.shape}."
        )
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("Cannot calculate statistics on empty data.")
    if not np.all(np.isfinite(data)):
        raise ValueError("Input data contains NaN or infinite values.")

    mean = data.mean(axis=1)
    std = data.std(axis=1)

    return mean, std


def apply_normalization(
    data: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    eps: float = NZERO_EPS,
) -> np.ndarray:
    """Apply previously calculated per-channel z-score statistics."""
    data = np.asarray(data, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)

    if data.ndim != 2:
        raise ValueError("Data must have shape (channels, samples).")
    if mean.ndim != 1 or std.ndim != 1:
        raise ValueError("Mean and std must be one-dimensional arrays.")
    if mean.shape[0] != data.shape[0] or std.shape[0] != data.shape[0]:
        raise ValueError(
            "Mean/std channel count must match the data channel count."
        )
    if not np.all(np.isfinite(data)):
        raise ValueError("Input data contains NaN or infinite values.")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
        raise ValueError("Normalization statistics must be finite.")
    if np.any(std < 0):
        raise ValueError("Standard deviations cannot be negative.")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number.")

    zero_variance = std <= eps
    safe_std = np.where(zero_variance, 1.0, std)

    normalized = (data - mean[:, None]) / safe_std[:, None]

    if np.any(zero_variance):
        normalized[zero_variance, :] = 0.0
        logger.warning(
            "Zeroed %d channel(s) with near-zero standard deviation.",
            int(np.count_nonzero(zero_variance)),
        )

    return normalized


def normalize_channels(
    data: np.ndarray,
    method: str = DEFAULT_NORMALIZATION,
) -> np.ndarray:
    """Fit and apply normalization to the supplied data.

    Exploration convenience only. For model evaluation, calculate
    statistics on training data and reuse them on validation/test data.
    """
    if method != "zscore":
        raise ValueError(f"Unsupported normalization method: {method!r}")

    mean, std = compute_normalization_stats(data)
    return apply_normalization(data, mean, std)


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

def _samples_at(sfreq: float, seconds: float) -> int:
    """Convert seconds to the nearest whole sample."""
    return int(round(sfreq * seconds))


def segment_eeg(
    data: np.ndarray,
    window_size: float = DEFAULT_WINDOW_SECONDS,
    overlap: float = DEFAULT_OVERLAP_SECONDS,
    sfreq: float = 100.0,
) -> np.ndarray:
    """Create full sliding windows.

    Input shape: (channels, samples).
    Output shape: (segments, channels, window_samples).

    Incomplete trailing samples are discarded, never padded.
    """
    if not np.isfinite(window_size) or window_size <= 0:
        raise ValueError("window_size must be positive and finite.")
    if not np.isfinite(overlap) or overlap < 0:
        raise ValueError("overlap must be non-negative and finite.")
    if overlap >= window_size:
        raise ValueError("overlap must be smaller than window_size.")
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("sfreq must be positive and finite.")

    window_samples = _samples_at(sfreq, window_size)
    step_samples = _samples_at(sfreq, window_size - overlap)

    if window_samples < 1 or step_samples < 1:
        raise ValueError(
            "Window or step duration resolves to fewer than one sample."
        )

    data = np.asarray(data, dtype=np.float64)

    if data.ndim == 1:
        data = data[np.newaxis, :]
    elif data.ndim != 2:
        raise ValueError(
            f"Expected 1-D or 2-D EEG data, got shape {data.shape}."
        )

    n_channels, n_samples = data.shape

    if n_channels == 0:
        raise ValueError("No channels were supplied.")
    if n_samples < window_samples:
        raise ValueError(
            f"Recording has {n_samples} samples, but a full window "
            f"requires {window_samples} samples."
        )
    if not np.all(np.isfinite(data)):
        raise ValueError("EEG data contains NaN or infinite values.")

    starts = range(
        0,
        n_samples - window_samples + 1,
        step_samples,
    )

    segments = [
        data[:, start:start + window_samples]
        for start in starts
    ]

    return np.stack(segments, axis=0)


# ---------------------------------------------------------------------------
# EDF annotation handling
# ---------------------------------------------------------------------------

# Checked in this order; the first match wins. "non-seizure" and "interictal"
# contain "seiz" and "ictal", so they must be tested before the seizure
# patterns. Preictal/postictal text is neither class and stays "unknown".
DEFAULT_ANNOTATION_LABELS: dict[str, tuple[str, ...]] = {
    "unknown": (r"pre.?ictal", r"post.?ictal", r"abnormal"),
    "background": (
        r"background",
        r"non.?seiz",
        r"inter.?ictal",
        r"\bnormal\b",
    ),
    "seizure": (r"\bsz\d*\b", r"seiz", r"ictal"),
}


def label_event_regions(raw):
    """Classify EDF annotations conservatively.

    Returns:
        regions: dictionaries containing onset, duration, description, label
        unmapped_descriptions: descriptions not recognized by the patterns

    This function reads EDF annotations only. It does not parse CHB-MIT
    summary text files.
    """
    annotations = raw.annotations

    regions: list[dict] = []
    unmapped: set[str] = set()

    for index in range(len(annotations)):
        description = str(annotations.description[index])
        text = description.lower()

        label = next(
            (
                name
                for name, patterns in DEFAULT_ANNOTATION_LABELS.items()
                if any(re.search(pattern, text) for pattern in patterns)
            ),
            "unknown",
        )

        if label == "unknown":
            unmapped.add(description)

        regions.append(
            {
                "onset": float(annotations.onset[index]),
                "duration": float(annotations.duration[index]),
                "description": description,
                "label": label,
            }
        )

    return regions, sorted(unmapped)


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------

def crop_raw(
    raw,
    max_seconds: float | None = 60.0,
    max_samples: int | None = None,
):
    """Return a copy containing at most the requested initial samples.

    Use this before filtering when testing a long recording. If both limits
    are supplied, the smaller limit is used.
    """
    if raw.n_times < 1:
        raise ValueError("Cannot crop an empty recording.")

    sfreq = float(get_sampling_frequency(raw))

    if max_seconds is not None:
        if not np.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds must be positive and finite.")
        seconds_limit = _samples_at(sfreq, max_seconds)
    else:
        seconds_limit = raw.n_times

    if max_samples is not None:
        if isinstance(max_samples, bool) or int(max_samples) != max_samples:
            raise ValueError("max_samples must be a positive integer.")
        if max_samples <= 0:
            raise ValueError("max_samples must be positive.")
        sample_limit = int(max_samples)
    else:
        sample_limit = raw.n_times

    n_keep = min(raw.n_times, seconds_limit, sample_limit)

    if n_keep < 1:
        raise ValueError("Crop limits produced an empty recording.")

    return raw.copy().crop(
        tmin=0.0,
        tmax=(n_keep - 1) / sfreq,
        include_tmax=True,
    )
