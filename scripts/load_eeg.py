
from pathlib import Path
import mne

data_folder = Path("Data/Raw/chb06")

files = [
    "chb06_01.edf",
    "chb06_02.edf",
    "chb06_04.edf"
]

for filename in files:
    file_path = data_folder / filename

    print("\nLoading:", filename)

    raw = mne.io.read_raw_edf(
        file_path,
        preload=False,
        verbose=False
    )

    print("Sampling frequency:", raw.info["sfreq"], "Hz")
    print("Number of channels:", len(raw.ch_names))
    print("Channel names:", raw.ch_names)
    print("Duration:", round(raw.n_times / raw.info["sfreq"], 2), "seconds")

    raw.close()

print("\nAll recordings loaded successfully.")
