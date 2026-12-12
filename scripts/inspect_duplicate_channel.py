
from pathlib import Path

import mne
import numpy as np

folder = Path("Data/Raw/chb06")
channel_a = "T8-P8-0"
channel_b = "T8-P8-1"

for path in sorted(folder.glob("*.edf")):
    print(f"\n{'=' * 60}")
    print(f"Recording: {path.name}")

    raw = mne.io.read_raw_edf(
        path,
        preload=False,
        verbose="ERROR"
    )

    sfreq = int(raw.info["sfreq"])
    duration = raw.n_times / sfreq

    positions = {
        "Beginning": 0,
        "Middle": int((duration / 2) * sfreq),
        "End": raw.n_times - (60 * sfreq),
    }

    for segment, start in positions.items():
        stop = start + (60 * sfreq)

        data = raw.get_data(
            picks=[channel_a, channel_b],
            start=start,
            stop=stop
        )

        signal_a = data[0]
        signal_b = data[1]

        correlation = np.corrcoef(signal_a, signal_b)[0, 1]
        max_difference = np.max(np.abs(signal_a - signal_b))

        print(f"\n{segment}:")
        print("Correlation:", round(float(correlation), 6))
        print("Identical:", np.array_equal(signal_a, signal_b))
        print("Maximum difference:", float(max_difference))

    raw.close()
