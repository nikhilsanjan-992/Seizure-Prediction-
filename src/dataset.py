
"""NeuroSelect Phase 6: leakage-aware EEG dataset preparation.

- Splits EDF recordings before feature selection.
- Uses CHB-MIT summary seizure intervals.
- Uses the verified bipolar derivation names.
- Calculates channel importance from training recordings only.
- Calculates normalization statistics from training recordings only.
- Reads EDF data in chunks instead of loading complete recordings.
- Preserves seizure windows when applying dataset limits.

Important: unannotated periods are treated as background only because
USE_UNANNOTATED_AS_BACKGROUND is explicitly enabled. This is weak labeling,
not independently verified clinical normal EEG.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

try:
    from config import METRICS_DIR, RAW_DATA_DIR
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from config import METRICS_DIR, RAW_DATA_DIR

import eeg_pipeline as ep
import electrode_selection as es
import preprocessing as pp

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RANDOM_SEED = 42

LOW_FREQ = pp.DEFAULT_LOW_FREQ
HIGH_FREQ = pp.DEFAULT_HIGH_FREQ
NOTCH_FREQ = pp.DEFAULT_NOTCH_FREQ

WINDOW_SECONDS = pp.DEFAULT_WINDOW_SECONDS
OVERLAP_SECONDS = pp.DEFAULT_OVERLAP_SECONDS

CHUNK_SECONDS = 60.0
FILTER_CONTEXT_SECONDS = 2.0

MAX_WINDOWS_PER_FILE = 1000
MAX_WINDOWS_TRAIN = 2000
MAX_WINDOWS_VAL = 500
MAX_WINDOWS_TEST = 500

USE_UNANNOTATED_AS_BACKGROUND = True

DTYPE = np.float32
EPS = 1e-12

# Canonical bipolar derivations expected in the CHB06 montage.
EXPECTED_BIPOLAR_CHANNELS = [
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
]


# ---------------------------------------------------------------------------
# Discovery and splitting
# ---------------------------------------------------------------------------

def discover_dataset() -> list[Path]:
    """Discover EDF recordings."""
    return sorted(Path(p) for p in pp.discover_edf_files())


def split_recordings(
    edf_files,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
):
    """Split recordings before segmentation or feature selection.

    If multiple subjects exist, split by subject.
    Otherwise, split by recording and document the limitation.
    """
    files = sorted(Path(f) for f in edf_files)

    if not files:
        return [], [], [], "empty dataset"

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1.")

    if train_fraction + val_fraction >= 1:
        raise ValueError(
            "train_fraction + val_fraction must be less than 1."
        )

    if len(files) < 3:
        raise ValueError(
            "At least three recordings are required for train/val/test."
        )

    subject_ids = [es.infer_subject_id(f) for f in files]

    if all(s is not None for s in subject_ids):
        subjects = sorted(set(subject_ids))

        if len(subjects) >= 3:
            n_train = max(1, round(len(subjects) * train_fraction))
            n_val = max(1, round(len(subjects) * val_fraction))

            while n_train + n_val >= len(subjects):
                if n_train > 1:
                    n_train -= 1
                else:
                    n_val -= 1

            train_subjects = set(subjects[:n_train])
            val_subjects = set(
                subjects[n_train:n_train + n_val]
            )
            test_subjects = set(subjects) - train_subjects - val_subjects

            train = [
                f for f, s in zip(files, subject_ids)
                if s in train_subjects
            ]
            val = [
                f for f, s in zip(files, subject_ids)
                if s in val_subjects
            ]
            test = [
                f for f, s in zip(files, subject_ids)
                if s in test_subjects
            ]

            return train, val, test, "subject-level split"

    # One subject or incomplete subject identifiers:
    # deterministic recording-level split.
    n = len(files)
    n_train = max(1, int(round(n * train_fraction)))
    n_val = max(1, int(round(n * val_fraction)))

    if n_train + n_val >= n:
        n_train = n - 2
        n_val = 1

    logger.warning(
        "Recording-level split: subject-independent generalization "
        "cannot be established."
    )

    return (
        files[:n_train],
        files[n_train:n_train + n_val],
        files[n_train + n_val:],
        "recording-level split; one-subject generalization only",
    )


# ---------------------------------------------------------------------------
# Channel-name normalization
# ---------------------------------------------------------------------------

def _canonical_channel(name: str) -> str:
    """Normalize bipolar derivation names and duplicate suffixes."""
    value = re.sub(r"\s+", "", str(name)).upper()

    # CHB-MIT may contain duplicate variants such as T8-P8-0/-1.
    value = re.sub(r"-[01]$", "", value)

    return value


def _channel_map(raw) -> dict[str, str]:
    """Map canonical derivation names to actual EDF channel names."""
    mapping = {}

    for name in ep.get_eeg_channel_names(raw):
        canonical = _canonical_channel(name)

        if canonical not in mapping:
            mapping[canonical] = name

    return mapping


def common_channels_across(files) -> list[str]:
    """Find common canonical bipolar derivations across recordings."""
    common = None

    for path in files:
        raw = ep.load_edf(path, preload=False)

        try:
            names = set(_channel_map(raw))
        finally:
            raw.close()

        common = names if common is None else common.intersection(names)

    if not common:
        return []

    ordered = [
        name for name in EXPECTED_BIPOLAR_CHANNELS
        if name in common
    ]

    if len(ordered) != 22:
        logger.warning(
            "Found %d of the expected 22 bipolar derivations.",
            len(ordered),
        )

    return ordered


def filter_files_with_channels(files, channels):
    """Retain recordings containing every requested canonical derivation."""
    accepted = []
    dropped = []

    required = {_canonical_channel(c) for c in channels}

    for path in files:
        raw = ep.load_edf(path, preload=False)

        try:
            available = set(_channel_map(raw))
        finally:
            raw.close()

        if required.issubset(available):
            accepted.append(path)
        else:
            dropped.append(path)

    return accepted, dropped


def _actual_channel_names(raw, canonical_channels):
    mapping = _channel_map(raw)
    missing = [
        name for name in canonical_channels
        if name not in mapping
    ]

    if missing:
        raise ValueError(
            f"Missing bipolar derivations: {missing}"
        )

    return [mapping[name] for name in canonical_channels]


# ---------------------------------------------------------------------------
# EDF filtering and chunk reading
# ---------------------------------------------------------------------------

def _filter_data(data: np.ndarray, sfreq: float) -> np.ndarray:
    """Apply a Butterworth bandpass filter to a chunk."""
    data = np.asarray(data, dtype=np.float64)

    nyquist = sfreq / 2.0

    if HIGH_FREQ >= nyquist:
        raise ValueError(
            f"High cutoff {HIGH_FREQ} Hz must be below "
            f"Nyquist frequency {nyquist} Hz."
        )

    sos = butter(
        4,
        [LOW_FREQ, HIGH_FREQ],
        btype="bandpass",
        fs=sfreq,
        output="sos",
    )

    # Zero-phase filtering. The surrounding context reduces chunk-edge
    # artifacts, but it does not make chunk filtering mathematically
    # identical to filtering the entire recording in one operation.
    return sosfiltfilt(sos, data, axis=1)


def _read_filtered_range(
    raw,
    actual_channels,
    start: int,
    stop: int,
    sfreq: float,
):
    """Read a time range with surrounding context and filter it."""
    context = max(
        int(round(FILTER_CONTEXT_SECONDS * sfreq)),
        1,
    )

    read_start = max(0, start - context)
    read_stop = min(raw.n_times, stop + context)

    data = raw.get_data(
        picks=actual_channels,
        start=read_start,
        stop=read_stop,
    )

    filtered = _filter_data(data, sfreq)

    left = start - read_start
    right = left + (stop - start)

    return filtered[:, left:right]


def _iter_filtered_chunks(raw, actual_channels, sfreq):
    """Yield filtered chunks without loading the full recording."""
    chunk_samples = max(
        1,
        int(round(CHUNK_SECONDS * sfreq)),
    )

    for start in range(0, raw.n_times, chunk_samples):
        stop = min(raw.n_times, start + chunk_samples)

        yield start, _read_filtered_range(
            raw,
            actual_channels,
            start,
            stop,
            sfreq,
        )


# ---------------------------------------------------------------------------
# Normalization statistics
# ---------------------------------------------------------------------------

def compute_training_stats(files, channels):
    """Compute per-channel mean/std from training recordings only."""
    sums = np.zeros(len(channels), dtype=np.float64)
    sumsq = np.zeros(len(channels), dtype=np.float64)

    sample_count = 0
    files_used = 0
    reference_sfreq = None

    for path in files:
        raw = ep.load_edf(path, preload=False)

        try:
            actual = _actual_channel_names(raw, channels)
            sfreq = float(raw.info["sfreq"])

            if reference_sfreq is None:
                reference_sfreq = sfreq
            elif not np.isclose(reference_sfreq, sfreq):
                raise ValueError(
                    "Training recordings have different sampling rates."
                )

            for _, chunk in _iter_filtered_chunks(
                raw, actual, sfreq
            ):
                sums += chunk.sum(axis=1)
                sumsq += np.square(chunk).sum(axis=1)
                sample_count += chunk.shape[1]

            files_used += 1

        finally:
            raw.close()

    if sample_count == 0:
        raise ValueError(
            "No training samples available for normalization."
        )

    mean = sums / sample_count
    variance = np.maximum(
        sumsq / sample_count - np.square(mean),
        0.0,
    )
    std = np.sqrt(variance)

    std[std < EPS] = 1.0

    return mean, std, files_used


# ---------------------------------------------------------------------------
# Annotation-based labeling
# ---------------------------------------------------------------------------

def _get_intervals(raw, path):
    """Use EDF annotations and CHB-MIT summary intervals."""
    seizure, background, unknown, unmapped = (
        es._get_recording_intervals(
            raw,
            recording_path=path,
        )
    )

    return seizure, background, unknown, unmapped


# ---------------------------------------------------------------------------
# Feature selection from training recordings only
# ---------------------------------------------------------------------------

def calculate_training_channel_ranking(
    training_files,
    channels,
):
    """Calculate channel importance using training recordings only."""
    feature_parts = []
    label_parts = []

    for path in training_files:
        raw = ep.load_edf(path, preload=False)

        try:
            actual = _actual_channel_names(raw, channels)
            sfreq = float(raw.info["sfreq"])

            X, y, counts, issues = es.collect_labeled_windows(
                raw,
                common_channels=actual,
                sfreq=sfreq,
                window_size=WINDOW_SECONDS,
                overlap=OVERLAP_SECONDS,
                use_unannotated_as_background=(
                    USE_UNANNOTATED_AS_BACKGROUND
                ),
                recording_path=path,
            )

            if X is None or y is None:
                logger.warning(
                    "No selection windows from %s: %s",
                    path.name,
                    issues,
                )
                continue

            feature_parts.append(X)
            label_parts.append(y)

            logger.info(
                "Selection %s: seizure=%d background=%d",
                path.name,
                counts.get("seizure", 0),
                counts.get("background", 0),
            )

        finally:
            raw.close()

    if not feature_parts:
        raise ValueError(
            "No labeled training windows available for channel selection."
        )

    X = np.concatenate(feature_parts, axis=0)
    y = np.concatenate(label_parts, axis=0)

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Training recordings must contain both seizure and "
            "background windows for channel selection."
        )

    importance, score_info = es.compute_channel_importance(
        X,
        y,
        channels,
    )

    ranked = es.rank_channels(importance)

    if len(ranked) < 5:
        raise ValueError("At least five channels are required.")

    top5 = es.select_top_channels(ranked, 5)
    top4 = top5[:4]

    extra = {
        "random_seed": RANDOM_SEED,
        "selection_scope": "training recordings only",
        "training_recordings": len(training_files),
        "training_segments": int(len(y)),
        "seizure_windows": int((y == 1).sum()),
        "background_windows": int((y == 0).sum()),
        "training_recording_names": [
            Path(f).name for f in training_files
        ],
        "candidate_channels": list(channels),
        "split": "recording-level or subject-level; see experiment config",
        **score_info,
    }

    es.save_selection_results(
        ranked,
        top5,
        top4,
        es.METHOD_DESCRIPTION,
        extra=extra,
    )

    es.plot_channel_importance(ranked)

    return ranked, top5, top4


# ---------------------------------------------------------------------------
# Window collection
# ---------------------------------------------------------------------------

def _select_window_indices(labels, limit, rng):
    """Limit windows while preserving seizure windows where possible."""
    labels = np.asarray(labels, dtype=np.int64)

    if limit is None or len(labels) <= limit:
        return np.arange(len(labels))

    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)

    if len(positive) >= limit:
        selected = rng.choice(
            positive,
            size=limit,
            replace=False,
        )
    else:
        remaining = limit - len(positive)

        chosen_negative = rng.choice(
            negative,
            size=min(remaining, len(negative)),
            replace=False,
        )

        selected = np.concatenate([positive, chosen_negative])

    return np.sort(selected)


def collect_split(
    files,
    channels,
    mean,
    std,
    max_windows=None,
    split_name="split",
):
    """Build normalized windows in model orientation.

    Returns X with shape (samples, timesteps, channels).
    """
    if max_windows is None:
        max_windows = MAX_WINDOWS_TRAIN

    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)

    if mean.shape != (len(channels),):
        raise ValueError("Mean shape does not match channel count.")

    if std.shape != (len(channels),):
        raise ValueError("Standard deviation shape does not match channels.")

    if np.any(std <= 0) or not np.all(np.isfinite(std)):
        raise ValueError("Invalid normalization standard deviations.")

    rng = np.random.default_rng(RANDOM_SEED)

    X_parts = []
    y_parts = []

    counts = {
        "seizure": 0,
        "background": 0,
        "unlabeled": 0,
        "skipped_files": 0,
        "too_short": 0,
        "no_seizure_intervals": 0,
        "sfreqs": [],
        "recordings": [],
    }

    total_selected = 0

    for path in files:
        if max_windows is not None and total_selected >= max_windows:
            break

        raw = ep.load_edf(path, preload=False)

        try:
            actual = _actual_channel_names(raw, channels)
            sfreq = float(raw.info["sfreq"])

            if counts["sfreqs"] and not np.isclose(
                counts["sfreqs"][0], sfreq
            ):
                raise ValueError(
                    f"Mixed sampling rates in {split_name}: "
                    f"{counts['sfreqs'][0]} and {sfreq} Hz."
                )

            counts["sfreqs"].append(sfreq)

            seizure_iv, background_iv, unknown_iv, unmapped = (
                _get_intervals(raw, path)
            )

            if not seizure_iv and not USE_UNANNOTATED_AS_BACKGROUND:
                counts["no_seizure_intervals"] += 1
                continue

            window_samples = int(round(WINDOW_SECONDS * sfreq))
            step_samples = int(
                round((WINDOW_SECONDS - OVERLAP_SECONDS) * sfreq)
            )

            if raw.n_times < window_samples:
                counts["too_short"] += 1
                continue

            n_windows = (
                (raw.n_times - window_samples) // step_samples
            ) + 1

            file_X = []
            file_y = []

            # Read and process one window at a time.
            for index in range(n_windows):
                start = index * step_samples
                stop = start + window_samples

                onset = start / sfreq
                offset = stop / sfreq

                label = es.label_window(
                    onset,
                    offset,
                    seizure_iv,
                    background_iv,
                    unknown_iv,
                    USE_UNANNOTATED_AS_BACKGROUND,
                )

                if label is None:
                    counts["unlabeled"] += 1
                    continue

                window = _read_filtered_range(
                    raw,
                    actual,
                    start,
                    stop,
                    sfreq,
                )

                normalized = (
                    window - mean[:, np.newaxis]
                ) / std[:, np.newaxis]

                file_X.append(
                    normalized.T.astype(DTYPE, copy=False)
                )
                file_y.append(label)

            if not file_X:
                continue

            file_y_array = np.asarray(file_y, dtype=np.int64)

            remaining = (
                None if max_windows is None
                else max_windows - total_selected
            )

            file_limit = MAX_WINDOWS_PER_FILE

            if remaining is not None:
                file_limit = min(file_limit, remaining)

            chosen = _select_window_indices(
                file_y_array,
                file_limit,
                rng,
            )

            if len(chosen) == 0:
                continue

            selected_X = np.stack(
                [file_X[i] for i in chosen]
            ).astype(DTYPE, copy=False)

            selected_y = file_y_array[chosen]

            X_parts.append(selected_X)
            y_parts.append(selected_y)

            total_selected += len(selected_y)

            counts["seizure"] += int((selected_y == 1).sum())
            counts["background"] += int((selected_y == 0).sum())

            counts["recordings"].append({
                "file": path.name,
                "seizure_windows": int((selected_y == 1).sum()),
                "background_windows": int((selected_y == 0).sum()),
                "unmapped_annotations": unmapped,
            })

            del file_X, file_y, selected_X

        finally:
            raw.close()

    if not X_parts:
        return None, None, counts

    X = np.concatenate(X_parts, axis=0).astype(DTYPE, copy=False)
    y = np.concatenate(y_parts, axis=0)

    return X, y, counts


# ---------------------------------------------------------------------------
# Selected-channel loading
# ---------------------------------------------------------------------------

def load_selected_channels(path=None):
    """Load channel subsets only when their provenance is valid."""
    if path is None:
        path = METRICS_DIR / "selected_channels.json"

    path = Path(path)

    if not path.is_file():
        return None

    try:
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
    except (OSError, ValueError) as exc:
        logger.warning("Cannot load channel selection: %s", exc)
        return None

    top5 = payload.get("top_5")
    top4 = payload.get("top_4")
    scope = payload.get("selection_scope")

    if scope != "training recordings only":
        logger.warning(
            "Ignoring old channel selection: training-only provenance "
            "is not established."
        )
        return None

    if not isinstance(top5, list) or len(top5) != 5:
        return None

    if not isinstance(top4, list) or len(top4) != 4:
        return None

    top5 = [str(c) for c in top5]
    top4 = [str(c) for c in top4]

    if len(set(top5)) != 5 or len(set(top4)) != 4:
        return None

    if top4 != top5[:4]:
        logger.warning("top_4 must be the first four channels of top_5.")
        return None

    return {"top_5": top5, "top_4": top4}


# ---------------------------------------------------------------------------
# Model validation
# ---------------------------------------------------------------------------

def validate_model_inputs(
    X,
    y,
    num_channels: int,
    timesteps: int,
):
    """Validate model input dimensions and labels."""
    from model import validate_model_arrays

    validate_model_arrays(
        X,
        y,
        num_channels,
        timesteps,
    )

    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinite values.")

    if not np.isfinite(y).all():
        raise ValueError("y contains NaN or infinite values.")

    classes = np.unique(y)

    if not set(classes.tolist()).issubset({0, 1}):
        raise ValueError("Labels must be binary.")

    if len(classes) < 2:
        raise ValueError(
            "Both seizure and background classes are required."
        )


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

def build_experiment_config(
    dataset_files,
    split,
    montages,
    preprocessing,
    training,
    threshold=0.5,
    seed=RANDOM_SEED,
):
    """Build a reproducible experiment configuration."""
    return {
        "dataset": {
            "edf_files": [str(f) for f in dataset_files],
            "split_method": split.get("description"),
            "train_recordings": [
                str(f) for f in split.get("train", [])
            ],
            "val_recordings": [
                str(f) for f in split.get("val", [])
            ],
            "test_recordings": [
                str(f) for f in split.get("test", [])
            ],
        },
        "montages": montages,
        "preprocessing": preprocessing,
        "training": training,
        "classification_threshold": threshold,
        "random_seed": seed,
        "architecture": (
            "shared CNN-BiLSTM: Conv1D(32,k5)->BN->ReLU->MaxPool->"
            "Conv1D(64,k3)->BN->ReLU->BiLSTM(32)->Dropout->Dense(1,sigmoid)"
        ),
        "labeling": {
            "source": "CHB-MIT summary seizure intervals and EDF annotations",
            "unannotated_as_background": (
                USE_UNANNOTATED_AS_BACKGROUND
            ),
            "warning": (
                "Unannotated intervals used as background are weak labels, "
                "not independently verified normal EEG."
            ),
        },
        "generalization_limit": (
            "Recording-level evaluation within one subject; "
            "subject-independent generalization is not established."
        ),
    }


def save_experiment_config(payload, path=None):
    """Save experiment configuration."""
    if path is None:
        path = METRICS_DIR / "experiment_config.json"

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    return path
