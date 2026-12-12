
from pathlib import Path
import re
import mne

DATA_DIR = Path("Data/Raw/chb06")
SUMMARY_FILE = DATA_DIR / "chb06-summary.txt"

def parse_annotations(file_path):
    text = file_path.read_text(encoding="utf-8", errors="replace")
    annotations = {}

    sections = re.split(r"(?=File Name:)", text)

    for section in sections:
        name = re.search(r"File Name:\s*(\S+)", section)

        if not name:
            continue

        filename = name.group(1)
        events = []

        starts = re.findall(
            r"Seizure\s+\d+\s+Start Time:\s*(\d+)\s*seconds",
            section
        )

        ends = re.findall(
            r"Seizure\s+\d+\s+End Time:\s*(\d+)\s*seconds",
            section
        )

        if len(starts) != len(ends):
            raise ValueError(f"Mismatched seizure times: {filename}")

        for start, end in zip(starts, ends):
            start, end = int(start), int(end)

            if end <= start:
                raise ValueError(f"Invalid interval: {filename}")

            events.append((start, end))

        annotations[filename] = events

    return annotations


annotations = parse_annotations(SUMMARY_FILE)

for filename in [
    "chb06_01.edf",
    "chb06_02.edf",
    "chb06_04.edf"
]:
    print(f"\nRecording: {filename}")

    path = DATA_DIR / filename
    raw = mne.io.read_raw_edf(
        path,
        preload=False,
        verbose="ERROR"
    )

    duration = raw.n_times / raw.info["sfreq"]
    events = annotations.get(filename, [])

    print("Duration:", duration, "seconds")
    print("Seizure count:", len(events))

    for index, (start, end) in enumerate(events, 1):
        valid = 0 <= start < end <= duration

        print(
            f"Seizure {index}: {start}-{end} seconds | "
            f"{'VALID' if valid else 'INVALID'}"
        )

    raw.close()

print("\nAnnotation verification completed.")
