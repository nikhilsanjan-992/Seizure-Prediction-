
"""NeuroSelect data-driven EEG channel selection.

Ranks channels using real, labeled training windows only.

Important:
- CHB-MIT seizure times are read from the recording's summary text file.
- EEG samples are read one window at a time.
- Unannotated data is not automatically background unless explicitly enabled.
- A recording-level split is used when only one subject is available.
- This performs seizure/background discrimination, not preictal forecasting.
"""

from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.feature_selection import f_classif

from preprocessing import (
    DEFAULT_OVERLAP_SECONDS,
    DEFAULT_WINDOW_SECONDS,
    get_eeg_channel_names,
)

from config import METRICS_DIR, PLOTS_DIR

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

MAX_TRAIN_WINDOWS_PER_FILE = 500
MIN_SEIZURE_WINDOWS = 10
MIN_BACKGROUND_WINDOWS = 10

SEIZURE_OVERLAP_FRACTION = 0.5

DEFAULT_USE_UNANNOTATED_AS_BACKGROUND = False

SEIZURE_LABEL_PATTERNS: tuple[str, ...] = (
    r"\bsz\d*\b",
    r"seiz",
    r"ictal",
)

BACKGROUND_LABEL_PATTERNS: tuple[str, ...] = (
    r"background",
    r"non.?seizure",
    r"interictal",
    r"normal",
)

EPS = 1e-12

METHOD_DESCRIPTION = (
    "Mean ANOVA F-statistic across per-channel time-domain and frequency-domain "
    "features, calculated using labeled training windows only. Scores are "
    "normalized by the maximum channel score."
)


# ---------------------------------------------------------------------------
# Channel handling
# ---------------------------------------------------------------------------

def get_available_eeg_channels(raw) -> list[str]:
    """Return EEG channels available in one recording."""
    return get_eeg_channel_names(raw)


def common_eeg_channels(raws) -> list[str]:
    """Return exact channel names present in every recording."""
    if not raws:
        return []

    common = list(get_eeg_channel_names(raws[0]))

    for raw in raws[1:]:
        available = set(get_eeg_channel_names(raw))
        common = [name for name in common if name in available]

    return common


# ---------------------------------------------------------------------------
# Per-channel features
# ---------------------------------------------------------------------------

FEATURE_NAMES = (
    "mean",
    "std",
    "variance",
    "rms",
    "line_length",
    "hjorth_mobility",
    "hjorth_complexity",
    "band_delta",
    "band_theta",
    "band_alpha",
    "band_beta",
)

BAND_EDGES = {
    "band_delta": (0.5, 4.0),
    "band_theta": (4.0, 8.0),
    "band_alpha": (8.0, 13.0),
    "band_beta": (13.0, 30.0),
}


def calculate_channel_features(
    data: np.ndarray,
    sfreq: float,
) -> tuple[list[str], np.ndarray]:
    """Calculate features for one window.

    Input: (channels, samples)
    Output: (channels, features)
    """
    data = np.asarray(data, dtype=np.float64)

    if data.ndim == 1:
        data = data[np.newaxis, :]

    if data.ndim != 2:
        raise ValueError("EEG window must be a 2-D array.")

    n_channels, n_samples = data.shape

    if n_channels == 0 or n_samples < 3:
        raise ValueError("EEG window is empty or too short.")

    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("Sampling frequency must be positive and finite.")

    if not np.all(np.isfinite(data)):
        raise ValueError("EEG window contains NaN or infinite values.")

    mean = data.mean(axis=1)
    std = data.std(axis=1)
    variance = std ** 2
    rms = np.sqrt(np.mean(data ** 2, axis=1))

    diff1 = np.diff(data, axis=1)
    diff2 = np.diff(diff1, axis=1)

    line_length = np.abs(diff1).sum(axis=1)

    first_derivative_std = diff1.std(axis=1)
    second_derivative_std = diff2.std(axis=1)

    mobility = first_derivative_std / (std + EPS)
    complexity = (
        second_derivative_std / (first_derivative_std + EPS)
    ) / (mobility + EPS)

    nyquist = sfreq / 2.0
    upper_limit = min(40.0, nyquist)

    band_features: list[np.ndarray] = []

    if n_samples >= 8 and upper_limit > 0.5:
        nperseg = min(256, n_samples)

        freqs, psd = welch(
            data,
            fs=sfreq,
            axis=1,
            nperseg=nperseg,
            noverlap=nperseg // 2,
        )

        total_mask = (
            (freqs >= 0.5)
            & (freqs <= upper_limit)
        )
        total_power = psd[:, total_mask].sum(axis=1) + EPS

        for feature_name in (
            "band_delta",
            "band_theta",
            "band_alpha",
            "band_beta",
        ):
            low, high = BAND_EDGES[feature_name]
            high = min(high, upper_limit)

            mask = (freqs >= low) & (freqs <= high)

            if np.any(mask):
                band_power = psd[:, mask].sum(axis=1)
            else:
                band_power = np.zeros(n_channels)

            band_features.append(band_power / total_power)
    else:
        band_features = [
            np.zeros(n_channels) for _ in range(4)
        ]

    features = np.column_stack(
        [
            mean,
            std,
            variance,
            rms,
            line_length,
            mobility,
            complexity,
            *band_features,
        ]
    )

    features = np.nan_to_num(
        features,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return list(FEATURE_NAMES), np.ascontiguousarray(features)


# ---------------------------------------------------------------------------
# CHB-MIT summary parsing
# ---------------------------------------------------------------------------

def parse_chbmit_summary(
    summary_path: str | Path,
    recording_name: str,
) -> list[tuple[float, float]]:
    """Read seizure intervals for one EDF from a CHB-MIT summary file."""
    summary_path = Path(summary_path)

    if not summary_path.is_file():
        raise FileNotFoundError(
            f"CHB-MIT summary file not found: {summary_path}"
        )

    text = summary_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    blocks = re.split(
        r"(?im)^\s*File Name:\s*",
        text,
    )

    target = Path(recording_name).name.lower()

    for block in blocks[1:]:
        lines = block.splitlines()

        if not lines:
            continue

        block_filename = lines[0].strip()

        if Path(block_filename).name.lower() != target:
            continue

        starts = re.findall(
            r"(?im)^\s*Seizure\s+\d+\s+Start\s+Time:\s*(\d+)\s*seconds",
            block,
        )
        ends = re.findall(
            r"(?im)^\s*Seizure\s+\d+\s+End\s+Time:\s*(\d+)\s*seconds",
            block,
        )

        if len(starts) != len(ends):
            raise ValueError(
                f"Unmatched seizure start/end entries for {target}."
            )

        intervals = []

        for start, end in zip(starts, ends):
            start_sec = float(start)
            end_sec = float(end)

            if end_sec <= start_sec:
                raise ValueError(
                    f"Invalid seizure interval in {target}: "
                    f"{start_sec}-{end_sec}."
                )

            intervals.append((start_sec, end_sec))

        return intervals

    raise ValueError(
        f"Recording {target} was not found in {summary_path.name}."
    )


def find_chbmit_summary(
    raw,
    recording_path: str | Path | None = None,
    summary_path: str | Path | None = None,
) -> tuple[Path, str] | None:
    """Locate the CHB-MIT summary beside the EDF recording."""
    if summary_path is not None:
        path = Path(summary_path)

        if recording_path is None:
            filenames = getattr(raw, "filenames", None)
            recording_path = filenames[0] if filenames else None

        recording_name = (
            Path(recording_path).name
            if recording_path is not None
            else ""
        )

        if not recording_name:
            raise ValueError(
                "recording_path is required when summary_path is supplied."
            )

        return path, recording_name

    if recording_path is None:
        filenames = getattr(raw, "filenames", None)
        if filenames:
            recording_path = filenames[0]

    if recording_path is None:
        return None

    recording_path = Path(recording_path)
    candidate = recording_path.parent / "chb06-summary.txt"

    if candidate.is_file():
        return candidate, recording_path.name

    subject_match = re.match(
        r"(chb\d+)",
        recording_path.stem,
        re.IGNORECASE,
    )

    if subject_match:
        candidate = (
            recording_path.parent
            / f"{subject_match.group(1)}-summary.txt"
        )

        if candidate.is_file():
            return candidate, recording_path.name

    return None


# ---------------------------------------------------------------------------
# Annotation and label handling
# ---------------------------------------------------------------------------

def _annotation_intervals(regions):
    seizure = [
        (r["onset"], r["onset"] + r["duration"])
        for r in regions
        if r["label"] == "seizure" and r["duration"] > 0
    ]

    background = [
        (r["onset"], r["onset"] + r["duration"])
        for r in regions
        if r["label"] == "background" and r["duration"] > 0
    ]

    unknown = [
        (r["onset"], r["onset"] + r["duration"])
        for r in regions
        if r["label"] == "unknown" and r["duration"] > 0
    ]

    return seizure, background, unknown


def _interval_overlap(onset, offset, intervals) -> float:
    """Return total overlap with intervals, capped at window duration."""
    overlap = sum(
        max(0.0, min(offset, end) - max(onset, start))
        for start, end in intervals
    )

    return min(offset - onset, overlap)


def label_window(
    onset: float,
    offset: float,
    seizure_intervals,
    background_intervals,
    unknown_intervals,
    use_unannotated_as_background: bool = False,
) -> int | None:
    """Return 1 for seizure, 0 for background, None for uncertain."""
    if not np.isfinite(onset) or not np.isfinite(offset):
        return None

    length = offset - onset

    if length <= 0:
        return None

    seizure_overlap = _interval_overlap(
        onset, offset, seizure_intervals
    )

    if seizure_overlap / length >= SEIZURE_OVERLAP_FRACTION:
        return 1

    # Do not label partially overlapping seizure windows as background.
    if seizure_overlap > 0:
        return None

    if _interval_overlap(onset, offset, unknown_intervals) > 0:
        return None

    for start, end in background_intervals:
        if onset >= start and offset <= end:
            return 0

    if use_unannotated_as_background:
        return 0

    return None


def _label_regions(raw):
    """Read EDF annotations using explicit conservative label patterns."""
    regions: list[dict] = []
    unmapped: set[str] = set()

    annotations = raw.annotations

    for index in range(len(annotations)):
        description = str(annotations.description[index])
        text = description.lower()

        is_seizure = any(
            re.search(pattern, text)
            for pattern in SEIZURE_LABEL_PATTERNS
        )

        is_background = any(
            re.search(pattern, text)
            for pattern in BACKGROUND_LABEL_PATTERNS
        )

        if is_seizure:
            label = "seizure"
        elif is_background:
            label = "background"
        else:
            label = "unknown"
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


def _get_recording_intervals(
    raw,
    recording_path=None,
    summary_path=None,
):
    """Combine EDF annotations and CHB-MIT sidecar seizure intervals."""
    regions, unmapped = _label_regions(raw)

    seizure, background, unknown = _annotation_intervals(regions)

    summary = find_chbmit_summary(
        raw,
        recording_path=recording_path,
        summary_path=summary_path,
    )

    if summary is not None:
        path, filename = summary
        sidecar_intervals = parse_chbmit_summary(path, filename)

        # CHB-MIT summary intervals are used when EDF seizure annotations
        # are not available.
        if not seizure:
            seizure.extend(sidecar_intervals)

    return seizure, background, unknown, unmapped


# ---------------------------------------------------------------------------
# Window collection
# ---------------------------------------------------------------------------

def collect_labeled_windows(
    raw,
    common_channels: list[str],
    sfreq: float,
    window_size: float = DEFAULT_WINDOW_SECONDS,
    overlap: float = DEFAULT_OVERLAP_SECONDS,
    use_unannotated_as_background: bool = (
        DEFAULT_USE_UNANNOTATED_AS_BACKGROUND
    ),
    recording_path: str | Path | None = None,
    summary_path: str | Path | None = None,
):
    """Extract labeled window features from one recording.

    Reads EEG one window at a time.

    A recording with no seizure intervals is allowed when
    use_unannotated_as_background=True. This supports CHB-MIT recordings
    such as chb06_02, which contain no seizure events.

    Returns:
        X: (windows, channels, features), or None
        y: (windows,), or None
        counts: class and exclusion counts
        issues: annotation and processing issues
    """
    if not common_channels:
        raise ValueError("common_channels cannot be empty.")

    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("sfreq must be positive and finite.")

    if not np.isfinite(window_size) or window_size <= 0:
        raise ValueError("window_size must be positive and finite.")

    if not np.isfinite(overlap) or overlap < 0 or overlap >= window_size:
        raise ValueError("overlap must be >= 0 and < window_size.")

    missing = [
        name for name in common_channels
        if name not in raw.ch_names
    ]

    if missing:
        raise ValueError(
            f"Recording is missing requested channels: {missing}"
        )

    raw_sfreq = float(raw.info["sfreq"])

    if not np.isclose(raw_sfreq, sfreq):
        raise ValueError(
            f"Provided sfreq ({sfreq}) does not match recording "
            f"sampling frequency ({raw_sfreq})."
        )

    window_samples = int(round(window_size * sfreq))
    step_samples = int(round((window_size - overlap) * sfreq))

    if window_samples < 1 or step_samples < 1:
        raise ValueError("Window or step resolves to fewer than one sample.")

    total_samples = int(raw.n_times)

    if total_samples < window_samples:
        return None, None, {}, {"too_short": 1}

    seizure_iv, background_iv, unknown_iv, unmapped = (
        _get_recording_intervals(
            raw,
            recording_path=recording_path,
            summary_path=summary_path,
        )
    )

    # Reject recordings without seizure intervals only when unannotated
    # background is disabled.
    if not seizure_iv and not use_unannotated_as_background:
        return None, None, {}, {
            "no_seizure_intervals": 1,
            "unmapped_annotations": unmapped,
            "note": "Unannotated background is disabled.",
        }

    if not background_iv and not use_unannotated_as_background:
        return None, None, {}, {
            "no_explicit_background_intervals": 1,
            "unmapped_annotations": unmapped,
            "note": "No explicit background annotations.",
        }

    n_windows = (
        (total_samples - window_samples) // step_samples
    ) + 1

    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []

    counts = {
        "seizure": 0,
        "background": 0,
        "unlabeled": 0,
        "excluded_by_class_cap": 0,
    }

    for index in range(n_windows):
        start = index * step_samples
        stop = start + window_samples

        onset = start / sfreq
        offset = stop / sfreq

        label = label_window(
            onset,
            offset,
            seizure_iv,
            background_iv,
            unknown_iv,
            use_unannotated_as_background,
        )

        if label is None:
            counts["unlabeled"] += 1
            continue

        class_name = "seizure" if label == 1 else "background"

        if counts[class_name] >= MAX_TRAIN_WINDOWS_PER_FILE:
            counts["excluded_by_class_cap"] += 1
            continue

        # Read only the requested EEG channels and time window.
        window = raw.get_data(
            picks=common_channels,
            start=start,
            stop=stop,
        )

        if window.shape[1] != window_samples:
            counts["unlabeled"] += 1
            continue

        _, features = calculate_channel_features(window, sfreq)

        X_rows.append(features)
        y_rows.append(label)
        counts[class_name] += 1

    if not X_rows:
        return None, None, counts, {
            "unmapped_annotations": unmapped,
            "seizure_intervals": seizure_iv,
            "background_intervals": background_iv,
        }

    X = np.stack(X_rows).astype(np.float64, copy=False)
    y = np.asarray(y_rows, dtype=np.int64)

    return X, y, counts, {
        "unmapped_annotations": unmapped,
        "seizure_intervals": seizure_iv,
        "background_intervals": background_iv,
        "unannotated_as_background": use_unannotated_as_background,
    }


# ---------------------------------------------------------------------------
# Importance and ranking
# ---------------------------------------------------------------------------

def compute_channel_importance(
    X: np.ndarray,
    y: np.ndarray,
    channel_names: list[str],
):
    """Calculate normalized mean ANOVA F-statistic per channel."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).ravel()

    if X.ndim != 3:
        raise ValueError(
            "X must have shape (windows, channels, features)."
        )

    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y contain different numbers of windows.")

    if X.shape[1] != len(channel_names):
        raise ValueError(
            "Channel-name count does not match X channel dimension."
        )

    if not np.all(np.isfinite(X)):
        raise ValueError("Feature matrix contains NaN or infinite values.")

    unique, counts = np.unique(y, return_counts=True)

    if set(unique.tolist()) != {0, 1}:
        raise ValueError(
            f"Both classes 0 and 1 are required; found {unique.tolist()}."
        )

    if int(counts.min()) < 2:
        raise ValueError(
            f"At least two windows per class are required; got {counts.tolist()}."
        )

    channel_scores = np.zeros(X.shape[1], dtype=np.float64)

    for channel_index in range(X.shape[1]):
        with np.errstate(all="ignore"):
            f_values, _ = f_classif(
                X[:, channel_index, :],
                y,
            )

        f_values = np.nan_to_num(
            f_values,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        channel_scores[channel_index] = float(f_values.mean())

    max_score = float(channel_scores.max())

    if max_score <= 0:
        return (
            {name: 0.0 for name in channel_names},
            {
                "max_channel_mean_f": 0.0,
                "degenerate": True,
            },
        )

    scores = {
        name: float(channel_scores[index] / max_score)
        for index, name in enumerate(channel_names)
    }

    return scores, {
        "max_channel_mean_f": max_score,
        "degenerate": False,
    }


def rank_channels(
    importance: dict[str, float],
) -> list[tuple[str, float]]:
    """Rank channels by descending score with deterministic tie-breaking."""
    return sorted(
        importance.items(),
        key=lambda item: (-item[1], item[0]),
    )


def select_top_channels(
    ranked: list[tuple[str, float]],
    k: int,
) -> list[str]:
    """Return the first k ranked channel names."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    return [name for name, _ in ranked[:k]]


# ---------------------------------------------------------------------------
# Subject / recording split
# ---------------------------------------------------------------------------

def infer_subject_id(path: str | Path) -> str | None:
    """Infer a subject identifier from common EEG filename conventions."""
    stem = Path(path).stem.lower()

    patterns = (
        r"chb(\d+)",
        r"sub[-_]?0*(\d+)",
        r"patient[-_ ]?0*(\d+)",
    )

    for pattern in patterns:
        match = re.search(pattern, stem)

        if match:
            return match.group(1).lstrip("0") or "0"

    return None


def subject_aware_train_split(
    edf_files,
    train_fraction: float = 0.8,
):
    """Return training files, holdout files and split description.

    Multiple subjects: split by subject.

    One subject only: split by recording, with an explicit warning that
    subject-independent generalization cannot be evaluated.
    """
    files = list(edf_files)

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    if len(files) < 2:
        raise ValueError(
            "At least two recordings are required for a holdout split."
        )

    subject_ids = [infer_subject_id(path) for path in files]

    if all(subject_id is not None for subject_id in subject_ids):
        unique_subjects = sorted(set(subject_ids))

        if len(unique_subjects) >= 2:
            n_train = int(round(len(unique_subjects) * train_fraction))
            n_train = min(max(n_train, 1), len(unique_subjects) - 1)

            train_subjects = set(unique_subjects[:n_train])

            train_files = [
                path for path, subject_id in zip(files, subject_ids)
                if subject_id in train_subjects
            ]

            holdout_files = [
                path for path, subject_id in zip(files, subject_ids)
                if subject_id not in train_subjects
            ]

            return (
                train_files,
                holdout_files,
                "subject-level split",
            )

    n_train = int(round(len(files) * train_fraction))
    n_train = min(max(n_train, 1), len(files) - 1)

    logger.warning(
        "Using recording-level split. Subject-independent "
        "generalization cannot be established."
    )

    return (
        files[:n_train],
        files[n_train:],
        (
            "recording-level split; subject-independent generalization "
            "cannot be established"
        ),
    )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_selection_results(
    ranked: list[tuple[str, float]],
    top5: list[str],
    top4: list[str],
    method: str,
    extra: dict | None = None,
    out_dir: str | Path = METRICS_DIR,
):
    """Save channel ranking and selected channel subsets."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "electrode_ranking.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["rank", "channel", "importance_score"])

        for index, (name, score) in enumerate(ranked, start=1):
            writer.writerow([index, name, f"{score:.8f}"])

    payload = {
        "top_5": top5,
        "top_4": top4,
        "method": method,
        "candidate_channels": [
            name for name, _ in ranked
        ],
    }

    if extra:
        payload.update(extra)

    json_path = out_dir / "selected_channels.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    return csv_path, json_path


def plot_channel_importance(
    ranked: list[tuple[str, float]],
    save_path: str | Path = PLOTS_DIR / "electrode_importance.png",
):
    """Save a horizontal channel-importance ranking plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not ranked:
        raise ValueError("Cannot plot an empty channel ranking.")

    names = [name for name, _ in reversed(ranked)]
    scores = [
        float(score) for _, score in reversed(ranked)
    ]

    fig, ax = plt.subplots(
        figsize=(7, 0.35 * len(names) + 2)
    )

    ax.barh(
        range(len(names)),
        scores,
        color="#4C72B0",
        edgecolor="none",
    )

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Normalized mean ANOVA F-statistic")
    ax.set_title("NeuroSelect channel importance")
    ax.set_xlim(0, 1.05)
    ax.grid(axis="x", alpha=0.3)

    for index, score in enumerate(scores):
        ax.text(
            min(score + 0.01, 1.01),
            index,
            f"{score:.3f}",
            va="center",
            fontsize=8,
        )

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return save_path
