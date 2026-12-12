# Legacy artifacts: do not cite

These files were in the repository before the CHB06 detection experiment. They are kept
unchanged for traceability, and no current code reads them as results.

- `results/metrics/*`
- `results/plots/*`
- `models/cnn_bilstm_22.keras`, `models/cnn_bilstm_5.keras`, `models/cnn_bilstm_4.keras`

## Why they are not valid results

The evidence says they were produced from synthetic signals, not CHB-MIT EEG:

- Their 22 channel names (`FP1`, `FP2`, ..., `FPZ`, `A1`, `A2`) equal the list in
  `scripts/create_sample_edf.py`, in the same order. The CHB06 recordings contain bipolar
  derivations such as `FP1-F7` and none of those names.
- That script writes 180-second files with one 90-second "background" and one 90-second
  "seizure" block. Such a file gives 35 windows: 18 seizure and 17 background. The stored
  test set has exactly those counts, and the stored channel selection used 105 windows
  (54 seizure, 51 background), which is three such files.

This is strong circumstantial evidence rather than proof: the EDF files they were computed
from are not in the repository.

They would not be useful even if the data were real. All three models labelled every test
window as a seizure (specificity 0.0), and the channel selection used a recording that also
served as validation data.

## Current results

See `results/chb06_detection/` and `models/chb06_detection/`.
