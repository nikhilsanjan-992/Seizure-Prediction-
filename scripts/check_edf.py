
from pathlib import Path
import mne

folder = Path("Data/Raw/chb06")

for path in sorted(folder.glob("*.edf")):
    print(f"\n{'=' * 60}")
    print(f"Checking: {path.name}")

    try:
        raw = mne.io.read_raw_edf(
            path,
            preload=False,
            verbose="ERROR"
        )

        print("Status: VALID")
        print("Sampling rate:", raw.info["sfreq"])
        print("Channels:", len(raw.ch_names))
        print(
            "Duration:",
            round(raw.n_times / raw.info["sfreq"], 2),
            "seconds"
        )

        print("\nChannel names:")
        for index, name in enumerate(raw.ch_names, start=1):
            print(f"{index:2}. {name}")

        raw.close()

    except Exception as e:
        print("Status: FAILED")
        print("Error:", repr(e))
