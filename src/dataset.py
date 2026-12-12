
"""NeuroSelect Phase 6: leakage-aware EEG dataset preparation.

Task: seizure DETECTION (is a seizure happening in this window?). Nothing here
labels preictal data, so nothing here supports early prediction.

- Splits EDF recordings before channel selection, normalization or windowing.
- Uses CHB-MIT summary seizure intervals and bipolar derivation names.
- Fits channel importance and normalization on training recordings only.
- Reads EDF data in chunks instead of loading complete recordings.

RecordingReader is the only place where EEG is filtered, ordered and
normalized. Training, evaluation and the FastAPI backend all use it.

Important: unannotated periods are treated as background because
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
    from config import EXPERIMENT_RESULTS_DIR, METRICS_DIR
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from config import EXPERIMENT_RESULTS_DIR, METRICS_DIR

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
FILTER_CONTEXT_SECONDS = 5.0

# Training only. Evaluation always scores every window of a held-out recording,
# because subsampling the background would distort precision and false alarms.
MAX_WINDOWS_PER_FILE = 1000
MAX_WINDOWS_TRAIN = 2000

# Training only: seizures last 12-20 s, so the 5 s evaluation grid yields just
# 2-4 windows each. Training windows over a seizure are taken every second.
# They are real, heavily overlapping samples - not additional seizures.
TRAIN_SEIZURE_STRIDE_SECONDS = 1.0

USE_UNANNOTATED_AS_BACKGROUND = True

DTYPE = np.float32

SELECTION_SCOPE = "training recordings only"
EPS = 1e-12

# Published in https://physionet.org/files/chbmit/1.0.0/SHA256SUMS.txt
# (checked 2026-12-12). Add entries when more recordings are downloaded.
PHYSIONET_SHA256 = {
    "chb06_01.edf":
        "ce4499133ba1353546591eb6f47909f04f1670d61bfee8bcd7de56b9f648b5da",
    "chb06_02.edf":
        "72bc993bbc64fd67908c23a2250f709ca4a108820096edc3f6329189ca0d7287",
    "chb06_04.edf":
        "ce36a3a504a72538df227d1467fec9c2c02a2076542370fa5d49c08ef9c74f95",
    "chb06_03.edf":
        "986c2acc933507158fd5eab25977b9327d0bf875db5d3c3f2cd4f8d8c0fcc5b9",
    "chb06_05.edf":
        "bda445c2df4e9afe978cb36a8d36d525888637b3377b77bc55bc7fc5cc0665f2",
    "chb06_06.edf":
        "316f4096a834196ab68f5047ad2025f405bfec797da8d5c367bc548eaf09bac1",
    "chb06_07.edf":
        "cc78e56110455a3f6f7d9287cd2b6b94a1a1345e77e01ccee0ef95d86eaced76",
    "chb06_09.edf":
        "23483bba15edf2092acd668ccbba0d2b2391eabe92ebdc3242e9acb76a7ac539",
    "chb06_10.edf":
        "643a86fca6f279eee246b65f3c598876ec0039266ba863c6378f9486dae4e4f9",
    "chb06_13.edf":
        "258b1705c59ca84cd14670fc85242e40785a7cc51782bbf8ec977388564f6070",
    "chb06_14.edf":
        "15a433a0bd551c373dda829f5d909e97f5239a2954121edca8b7ac62c795dd71",
    "chb06_15.edf":
        "aac54b447197564b3ef19c181eea2ff16cfe106da8a9aa28c5e0b8377a18c45c",
    "chb06_16.edf":
        "efb4b7a7ee9bea8b0eabb700510e7b2f30d2e7cf6f72130a9c0a6a36d6231805",
    "chb06_17.edf":
        "4882e56749d5d502545d2ef89cebcee259562f59e839507bfbaeecb8b3dbb775",
    "chb06_18.edf":
        "e13e90b40c8f5241e3ccd8ab365d6fd0c770c5082c75263b0d1fda41cfa2b5ac",
    "chb06_24.edf":
        "3859e143178cc51bdc636f81b8c25cda23eb763eadaa14ca9b1ff4cdb3e6b378",
}

# Recordings of the original experiment (results/chb06_detection). Listed
# explicitly so that adding EDF files to Data/Raw cannot change it.
ORIGINAL_RECORDINGS = ("chb06_01.edf", "chb06_02.edf", "chb06_04.edf")

# Split of the improved experiment (results/chb06_improved), fixed on
# 2026-12-12 before any of the added recordings had been opened.
#
# Development: every setting is chosen by leave-recordings-out validation over
# these folds. Each fold validates on one seizure recording plus seizure-free
# recordings and trains on all other development recordings.
DEVELOPMENT_FOLDS = {
    "val_chb06_01": ("chb06_01.edf", "chb06_02.edf", "chb06_07.edf"),
    "val_chb06_04": ("chb06_04.edf", "chb06_03.edf"),
    "val_chb06_09": ("chb06_09.edf", "chb06_05.edf"),
    "val_chb06_10": ("chb06_10.edf", "chb06_06.edf"),
}

# Final test: scored once, after every setting is fixed. Never used to train,
# normalize, select channels, pick a threshold or compare variants.
FINAL_TEST_RECORDINGS = (
    "chb06_13.edf", "chb06_14.edf", "chb06_15.edf", "chb06_16.edf",
    "chb06_17.edf", "chb06_18.edf", "chb06_24.edf",
)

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
    """Recordings of the original experiment that are present on disk."""
    return sorted(
        Path(p) for p in ep.discover_edf_files()
        if Path(p).name in ORIGINAL_RECORDINGS
    )


def development_folds() -> list[dict]:
    """Train/validation files of the improved experiment.

    Raises if a development recording is missing. Final test recordings are
    never returned here.
    """
    present = {Path(p).name: Path(p) for p in ep.discover_edf_files()}
    names = [n for fold in DEVELOPMENT_FOLDS.values() for n in fold]
    missing = [n for n in names if n not in present]

    if missing:
        raise FileNotFoundError(f"Missing development recordings: {missing}")

    return [
        {
            "name": fold,
            "train": [present[n] for n in sorted(names) if n not in held_out],
            "validation": [present[n] for n in held_out],
        }
        for fold, held_out in DEVELOPMENT_FOLDS.items()
    ]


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


def recording_seizures(path) -> list[tuple[float, float]]:
    """Return the annotated seizure intervals of one recording."""
    raw = ep.load_edf(path, preload=False)

    try:
        return _get_intervals(raw, path)[0]
    finally:
        raw.close()


def build_evaluation_folds(edf_files) -> list[dict]:
    """Leave-one-seizure-recording-out folds.

    Each fold holds out one seizure-containing recording and trains on the
    other seizure-containing recordings. Recordings without seizures are never
    trained on; they are scored only to measure false alarms.

    There is deliberately no validation split: with so few seizure recordings,
    a validation recording would either contain no seizure (as chb06_02 does
    not) or remove a seizure recording from training. Epochs and threshold
    must therefore be fixed in advance.

    Folds are ordered so that the first one tests on the latest recording.
    """
    files = sorted(Path(f) for f in edf_files)
    seizures = {f: recording_seizures(f) for f in files}
    with_seizures = [f for f in files if seizures[f]]
    background_only = [f for f in files if not seizures[f]]

    if len(with_seizures) < 2:
        raise ValueError(
            "At least two seizure-containing recordings are required to "
            f"train and test on different ones; found {len(with_seizures)}."
        )

    return [
        {
            "name": f"test_{held_out.stem}",
            "train": [f for f in with_seizures if f != held_out],
            "test": held_out,
            "background_test": list(background_only),
            "seizures": {f.name: seizures[f] for f in files},
        }
        for held_out in reversed(with_seizures)
    ]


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
# Window grid, labels and the shared preprocessing reader
# ---------------------------------------------------------------------------

def window_starts(n_times: int, sfreq: float, stride_seconds=None):
    """Start samples of every full window in a recording."""
    if stride_seconds is None:
        stride_seconds = WINDOW_SECONDS - OVERLAP_SECONDS

    window = int(round(WINDOW_SECONDS * sfreq))
    stride = int(round(stride_seconds * sfreq))

    return np.arange(0, n_times - window + 1, stride, dtype=np.int64)


def label_starts(starts, sfreq: float, intervals) -> np.ndarray:
    """Label windows: 1 seizure, 0 background, -1 excluded/uncertain."""
    seizure, background, unknown = intervals[:3]
    window = int(round(WINDOW_SECONDS * sfreq))

    labels = [
        es.label_window(
            start / sfreq,
            (start + window) / sfreq,
            seizure,
            background,
            unknown,
            USE_UNANNOTATED_AS_BACKGROUND,
        )
        for start in starts
    ]

    return np.array(
        [-1 if label is None else label for label in labels],
        dtype=np.int64,
    )


class RecordingReader:
    """Filtered, ordered and normalized windows of one open recording.

    The same chunk grid is used whichever windows are requested, so a window
    has identical samples in training, evaluation and the backend.
    """

    def __init__(self, raw, channels, mean, std):
        self.raw = raw
        self.actual = _actual_channel_names(raw, channels)
        self.sfreq = float(raw.info["sfreq"])
        self.window = int(round(WINDOW_SECONDS * self.sfreq))
        self._chunk_size = int(round(CHUNK_SECONDS * self.sfreq))
        self._chunk_start = None
        self._chunk = None

        mean = np.asarray(mean, dtype=np.float64)
        std = np.asarray(std, dtype=np.float64)

        if mean.shape != (len(channels),) or std.shape != mean.shape:
            raise ValueError("Mean/std shape does not match channel count.")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
            raise ValueError("Normalization statistics must be finite.")
        if np.any(std <= 0):
            raise ValueError("Standard deviations must be positive.")

        self._mean = mean[:, np.newaxis]
        self._std = std[:, np.newaxis]

    def read(self, start: int) -> np.ndarray:
        """Return one window in model orientation (timesteps, channels)."""
        start = int(start)

        if start < 0 or start + self.window > self.raw.n_times:
            raise ValueError("Window lies outside the recording.")

        chunk_start = (start // self._chunk_size) * self._chunk_size

        if chunk_start != self._chunk_start:
            # One extra window lets windows run past the chunk boundary.
            stop = min(
                self.raw.n_times,
                chunk_start + self._chunk_size + self.window,
            )
            self._chunk = _read_filtered_range(
                self.raw, self.actual, chunk_start, stop, self.sfreq
            )
            self._chunk_start = chunk_start

        offset = start - chunk_start
        data = self._chunk[:, offset:offset + self.window]

        return ((data - self._mean) / self._std).T.astype(DTYPE, copy=False)

    def batches(self, starts, batch_size: int = 64):
        """Yield (n, timesteps, channels) arrays without loading everything."""
        for index in range(0, len(starts), batch_size):
            yield np.stack(
                [self.read(s) for s in starts[index:index + batch_size]]
            )


# ---------------------------------------------------------------------------
# Training windows
# ---------------------------------------------------------------------------

def _select_window_indices(labels, limit, rng):
    """Keep every seizure window and sample background across the recording."""
    labels = np.asarray(labels, dtype=np.int64)

    if limit is None or len(labels) <= limit:
        return np.arange(len(labels))

    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)

    if len(positive) >= limit:
        selected = rng.choice(positive, size=limit, replace=False)
    else:
        chosen_negative = rng.choice(
            negative,
            size=min(limit - len(positive), len(negative)),
            replace=False,
        )
        selected = np.concatenate([positive, chosen_negative])

    return np.sort(selected)


def collect_training_windows(
    files,
    channels,
    mean,
    std,
    max_windows: int = MAX_WINDOWS_TRAIN,
    seizure_stride_seconds: float = TRAIN_SEIZURE_STRIDE_SECONDS,
):
    """Build normalized training windows, shape (samples, timesteps, channels).

    Never use this for evaluation: it samples the background and takes seizure
    windows on a denser grid than the evaluation grid.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    per_file = min(MAX_WINDOWS_PER_FILE, max_windows // max(len(files), 1))

    X_parts, y_parts = [], []
    counts = {"seizure": 0, "background": 0, "sfreq": None, "recordings": []}

    for path in files:
        path = Path(path)
        raw = ep.load_edf(path, preload=False)

        try:
            reader = RecordingReader(raw, channels, mean, std)

            if counts["sfreq"] is None:
                counts["sfreq"] = reader.sfreq
            elif not np.isclose(counts["sfreq"], reader.sfreq):
                raise ValueError("Training recordings mix sampling rates.")

            intervals = _get_intervals(raw, path)

            grid = window_starts(raw.n_times, reader.sfreq)
            grid = grid[label_starts(grid, reader.sfreq, intervals) == 0]

            dense = window_starts(
                raw.n_times, reader.sfreq, seizure_stride_seconds
            )
            dense = dense[label_starts(dense, reader.sfreq, intervals) == 1]

            starts = np.concatenate([grid, dense])
            labels = np.concatenate(
                [np.zeros(len(grid), np.int64), np.ones(len(dense), np.int64)]
            )

            chosen = _select_window_indices(labels, per_file, rng)
            chosen = chosen[np.argsort(starts[chosen], kind="stable")]

            X = np.empty(
                (len(chosen), reader.window, len(channels)), dtype=DTYPE
            )
            for row, index in enumerate(chosen):
                X[row] = reader.read(starts[index])

            y = labels[chosen]
            X_parts.append(X)
            y_parts.append(y)

            counts["seizure"] += int((y == 1).sum())
            counts["background"] += int((y == 0).sum())
            counts["recordings"].append({
                "file": path.name,
                "seizure_events": len(intervals[0]),
                "seizure_windows": int((y == 1).sum()),
                "background_windows": int((y == 0).sum()),
            })
        finally:
            raw.close()

    if not X_parts:
        raise ValueError("No training recordings were supplied.")

    X = X_parts[0] if len(X_parts) == 1 else np.concatenate(X_parts)

    return X, np.concatenate(y_parts), counts


# ---------------------------------------------------------------------------
# Channel selection from training recordings only
# ---------------------------------------------------------------------------

def calculate_training_channel_ranking(training_files, channels, out_dir):
    """Rank channels on exactly the windows the model is trained on."""
    training_files = [Path(f) for f in training_files]
    mean, std, _ = compute_training_stats(training_files, channels)
    X, y, counts = collect_training_windows(
        training_files, channels, mean, std
    )

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Training recordings must contain both seizure and "
            "background windows for channel selection."
        )

    features = np.stack([
        es.calculate_channel_features(window.T, counts["sfreq"])[1]
        for window in X
    ])
    importance, score_info = es.compute_channel_importance(
        features, y, channels
    )
    ranked = es.rank_channels(importance)

    top5 = es.select_top_channels(ranked, 5)

    if len(top5) < 5:
        raise ValueError("At least five independent channels are required.")

    top4 = top5[:4]

    out_dir = Path(out_dir)
    es.save_selection_results(
        ranked,
        top5,
        top4,
        es.METHOD_DESCRIPTION,
        extra={
            "random_seed": RANDOM_SEED,
            "selection_scope": SELECTION_SCOPE,
            "training_recording_names": [f.name for f in training_files],
            "training_windows": counts,
            "unannotated_as_background": USE_UNANNOTATED_AS_BACKGROUND,
            "polarity_duplicates_skipped": "P7-T7 / T7-P7",
            **score_info,
        },
        out_dir=out_dir,
    )
    es.plot_channel_importance(ranked, out_dir / "electrode_importance.png")

    return ranked, top5, top4


# ---------------------------------------------------------------------------
# Selected-channel loading
# ---------------------------------------------------------------------------

def load_selected_channels(path=None, training_files=None):
    """Load channel subsets only when their provenance is valid.

    When training_files is given, the selection must have been computed from
    exactly those recordings; otherwise it would leak held-out data.
    """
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

    if scope != SELECTION_SCOPE:
        logger.warning(
            "Ignoring old channel selection: training-only provenance "
            "is not established."
        )
        return None

    if training_files is not None:
        expected = sorted(Path(f).name for f in training_files)
        if sorted(payload.get("training_recording_names", [])) != expected:
            logger.warning(
                "Ignoring channel selection: it was not computed from %s.",
                expected,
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

def preprocessing_config(sfreq: float) -> dict:
    """The preprocessing that a trained model depends on."""
    return {
        "sfreq_hz": float(sfreq),
        "filter": "4th-order Butterworth band-pass, zero-phase (sosfiltfilt)",
        "low_freq_hz": LOW_FREQ,
        "high_freq_hz": HIGH_FREQ,
        "notch_hz": NOTCH_FREQ,
        "chunk_seconds": CHUNK_SECONDS,
        "filter_context_seconds": FILTER_CONTEXT_SECONDS,
        "window_seconds": WINDOW_SECONDS,
        "overlap_seconds": OVERLAP_SECONDS,
        "normalization": "per-channel z-score, training statistics only",
    }


def save_experiment_config(payload, path=None):
    """Save experiment configuration."""
    if path is None:
        path = EXPERIMENT_RESULTS_DIR / "experiment_config.json"

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    return path
