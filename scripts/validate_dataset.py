
from pathlib import Path
import numpy as np

file_path = Path("Data/Processed/chb06/chb06_windows.npz")

data = np.load(file_path)

X = data["X"]
y = data["y"]
metadata = data["metadata"]

print("DATASET VALIDATION")
print("------------------")

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Metadata shape:", metadata.shape)

print("Data type:", X.dtype)
print("Contains NaN:", np.isnan(X).any())
print("Contains infinity:", np.isinf(X).any())

print("\nLabel distribution:")
print("Non-seizure:", np.sum(y == 0))
print("Seizure:", np.sum(y == 1))

print("\nRecording-wise distribution:")

for filename in np.unique(metadata[:, 0]):
    mask = metadata[:, 0] == filename

    print("\n", filename)
    print("Total windows:", np.sum(mask))
    print("Seizure windows:", np.sum(y[mask] == 1))
    print("Non-seizure windows:", np.sum(y[mask] == 0))

assert X.shape[0] == y.shape[0] == metadata.shape[0]
# 23 EDF channels minus the duplicated T8-P8 = 22 unique derivations.
assert X.shape[1:] == (22, 2560)
assert np.isfinite(X).all()
assert np.isin(y, [0, 1]).all()

print("\nDATASET VALIDATION PASSED")
