
from pathlib import Path
import re
import warnings

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_DIR = Path("Data/Raw/chb06")
OUTPUT_DIR = Path("Data/Processed/chb06")
SUMMARY_FILE = DATA_DIR / "chb06-summary.txt"

OUTPUT_FILE = OUTPUT_DIR / "chb06_windows.npz"

EDF_FILES = [
    "chb06_01.edf",
    "chb06_02.edf",
    "chb06_04.edf",
]

WINDOW_SECONDS = 10
STRIDE_SECONDS = 5

LOW_FREQ = 0.5
HIGH_FREQ = 40.0

CHUNK_SECONDS = 60
FILTER_PADDING_SECONDS = 5

# Keep False to avoid assuming that every unannotated
# interval is a clinically confirmed normal EEG period.
#
# Set True only if you explicitly accept the assumption
# that non-seizure recording periods are background data.
USE_UNANNOTATED_AS_BACKGROUND = True

SEIZURE_OVERLAP_THRESHOLD = 0.50

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# ANNOTATION PARSING
# --------------------------------------------------

def parse_annotations():
    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"CHB-MIT summary not found: {SUMMARY_FILE}"
        )

    text = SUMMARY_FILE.read_text(
        encoding="utf-8",
        errors="replace"
    )

    annotations = {}
    sections = re.split(r"(?=File Name:)", text)

    for section in sections:
        match = re.search(
            r"File Name:\s*(\S+)",
            section
        )

        if not match:
            continue

        filename = match.group(1)

        starts = re.findall(
            r"Seizure\s+\d+\s+Start Time:\s*(\d+)\s*seconds",
            section,
            flags=re.IGNORECASE
        )

        ends = re.findall(
            r"Seizure\s+\d+\s+End Time:\s*(\d+)\s*seconds",
            section,
            flags=re.IGNORECASE
        )

        if len(starts) != len(ends):
            raise ValueError(
                f"Mismatched seizure annotations: {filename}"
            )

        intervals = []

        for start, end in zip(starts, ends):
            start = int(start)
            end = int(end)

            if end <= start:
                raise ValueError(
                    f"Invalid seizure interval in {filename}: "
                    f"{start}-{end}"
                )

            intervals.append((start, end))

        annotations[filename] = intervals

    return annotations


# --------------------------------------------------
# WINDOW LABELING
# --------------------------------------------------

def label_window(start_time, end_time, seizure_intervals):
    window_duration = end_time - start_time

    maximum_overlap = 0.0

    for seizure_start, seizure_end in seizure_intervals:
        overlap = max(
            0.0,
            min(end_time, seizure_end)
            - max(start_time, seizure_start)
        )

        maximum_overlap = max(maximum_overlap, overlap)

    overlap_ratio = maximum_overlap / window_duration

    if overlap_ratio >= SEIZURE_OVERLAP_THRESHOLD:
        return 1

    # Windows that partially overlap a seizure but do not
    # meet the positive threshold are excluded.
    if maximum_overlap > 0:
        return None

    if USE_UNANNOTATED_AS_BACKGROUND:
        return 0

    return None


# --------------------------------------------------
# CHANNEL SELECTION
# --------------------------------------------------

def select_unique_channels(raw):
    eeg_channels = mne.pick_types(
        raw.info,
        eeg=True,
        exclude=[]
    )

    selected = []
    seen = set()

    for index in eeg_channels:
        name = raw.ch_names[index].strip().upper()

        # CHB-MIT contains duplicate T8-P8 derivations.
        normalized = re.sub(r"-[01]$", "", name)

        if normalized in seen:
            continue

        seen.add(normalized)
        selected.append(index)

    if len(selected) < 4:
        raise ValueError(
            f"Only {len(selected)} unique EEG channels found."
        )

    return selected


# --------------------------------------------------
# FILTER DESIGN
# --------------------------------------------------

def create_filter(sfreq):
    nyquist = sfreq / 2.0

    if HIGH_FREQ >= nyquist:
        raise ValueError(
            f"High frequency {HIGH_FREQ} Hz must be below "
            f"Nyquist frequency {nyquist} Hz."
        )

    return butter(
        4,
        [LOW_FREQ, HIGH_FREQ],
        btype="bandpass",
        fs=sfreq,
        output="sos"
    )


# --------------------------------------------------
# RECORDING PROCESSING
# --------------------------------------------------

def process_recording(filename, seizure_intervals):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    print(f"\nProcessing: {filename}")

    raw = mne.io.read_raw_edf(
        path,
        preload=False,
        verbose="ERROR"
    )

    try:
        sfreq = float(raw.info["sfreq"])
        total_samples = raw.n_times

        window_size = int(round(WINDOW_SECONDS * sfreq))
        stride = int(round(STRIDE_SECONDS * sfreq))
        chunk_size = int(round(CHUNK_SECONDS * sfreq))
        padding = int(round(FILTER_PADDING_SECONDS * sfreq))

        if window_size <= 0 or stride <= 0:
            raise ValueError("Invalid window or stride size.")

        channel_indices = select_unique_channels(raw)
        channel_names = [
            raw.ch_names[index]
            for index in channel_indices
        ]

        filter_sos = create_filter(sfreq)

        last_start = total_samples - window_size

        if last_start < 0:
            print("Recording is shorter than one window.")
            return [], [], []

        windows = []
        labels = []
        metadata = []

        # Chunk boundaries are aligned with the window stride.
        aligned_chunk_size = max(
            stride,
            (chunk_size // stride) * stride
        )

        for core_start in range(
            0,
            last_start + 1,
            aligned_chunk_size
        ):
            core_end = min(
                core_start + aligned_chunk_size,
                last_start + stride
            )

            read_start = max(0, core_start - padding)

            read_end = min(
                total_samples,
                core_end + window_size + padding
            )

            chunk = raw.get_data(
                picks=channel_indices,
                start=read_start,
                stop=read_end
            )

            if not np.isfinite(chunk).all():
                raise ValueError(
                    f"Non-finite EEG values found in {filename}."
                )

            # Filter with surrounding context to reduce
            # chunk-boundary filtering artefacts.
            filtered = sosfiltfilt(
                filter_sos,
                chunk,
                axis=1
            )

            for start_sample in range(
                core_start,
                min(core_end, last_start + 1),
                stride
            ):
                end_sample = start_sample + window_size

                local_start = start_sample - read_start
                local_end = local_start + window_size

                window_start = start_sample / sfreq
                window_end = end_sample / sfreq

                label = label_window(
                    window_start,
                    window_end,
                    seizure_intervals
                )

                if label is None:
                    continue

                window = filtered[:, local_start:local_end]

                if window.shape[1] != window_size:
                    raise RuntimeError(
                        f"Incorrect window shape in {filename}."
                    )

                windows.append(
                    window.astype(np.float32, copy=True)
                )

                labels.append(label)

                metadata.append(
                    (filename, window_start, window_end)
                )

            del chunk
            del filtered

        print("Unique EEG channels:", len(channel_names))
        print("Channel names:", channel_names)
        print("Accepted windows:", len(windows))
        print("Seizure windows:", sum(labels))
        print("Background windows:", labels.count(0))

        return windows, labels, metadata

    finally:
        raw.close()


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    annotations = parse_annotations()

    all_windows = []
    all_labels = []
    all_metadata = []

    for filename in EDF_FILES:
        windows, labels, metadata = process_recording(
            filename,
            annotations.get(filename, [])
        )

        all_windows.extend(windows)
        all_labels.extend(labels)
        all_metadata.extend(metadata)

    if not all_windows:
        raise RuntimeError(
            "No windows were generated. Check annotations "
            "and USE_UNANNOTATED_AS_BACKGROUND."
        )

    X = np.stack(
        all_windows,
        axis=0
    ).astype(np.float32)

    y = np.asarray(
        all_labels,
        dtype=np.int8
    )

    metadata_array = np.asarray(
        all_metadata,
        dtype=str
    )

    if X.shape[0] != y.shape[0]:
        raise RuntimeError("X and y have different sample counts.")

    if not np.isfinite(X).all():
        raise RuntimeError("Non-finite values found in X.")

    np.savez_compressed(
        OUTPUT_FILE,
        X=X,
        y=y,
        metadata=metadata_array
    )

    print("\nPREPROCESSING COMPLETED")
    print("Window data shape:", X.shape)
    print("Labels shape:", y.shape)
    print("Seizure windows:", int(np.sum(y == 1)))
    print("Background windows:", int(np.sum(y == 0)))
    print(
        "Positive percentage:",
        round(float(np.mean(y == 1) * 100), 3),
        "%"
    )
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
