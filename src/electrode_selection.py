
"""NeuroSelect data-driven EEG channel selection.

Ranks channels using real, labeled training windows only.

Important:
- CHB-MIT seizure times are read from the recording's summary text file.
- Windows come from dataset.collect_training_windows, so selection sees the
  same filtered, normalized training windows as the model.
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
    get_eeg_channel_names,
    label_event_regions,
)

from config import METRICS_DIR, PLOTS_DIR

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

SEIZURE_OVERLAP_FRACTION = 0.5

# P7-T7 is T7-P7 with reversed polarity (correlation -1.0 in CHB06), so the
# 22-derivation montage holds only 21 independent signals. A reduced montage
# must not spend two of its slots on the same signal.
POLARITY_DUPLICATES: dict[str, str] = {"P7-T7": "T7-P7", "T7-P7": "P7-T7"}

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
            r"(?im)^\s*Seizure(?:\s+\d+)?\s+Start\s+Time:\s*(\d+)\s*seconds",
            block,
        )
        ends = re.findall(
            r"(?im)^\s*Seizure(?:\s+\d+)?\s+End\s+Time:\s*(\d+)\s*seconds",
            block,
        )

        if len(starts) != len(ends):
            raise ValueError(
                f"Unmatched seizure start/end entries for {target}."
            )

        # A seizure that fails to parse would silently become background.
        declared = re.search(
            r"(?im)^\s*Number\s+of\s+Seizures\s+in\s+File:\s*(\d+)",
            block,
        )

        if declared and int(declared.group(1)) != len(starts):
            raise ValueError(
                f"{target} declares {declared.group(1)} seizure(s) but "
                f"{len(starts)} could be parsed."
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
    """Classify EDF annotations with the shared preprocessing rules."""
    return label_event_regions(raw)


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
    """Return the k best channels, skipping polarity-inverted duplicates."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    selected: list[str] = []

    for name, _ in ranked:
        if len(selected) == k:
            break
        if POLARITY_DUPLICATES.get(name) not in selected:
            selected.append(name)

    return selected


# ---------------------------------------------------------------------------
# Subject identifiers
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
