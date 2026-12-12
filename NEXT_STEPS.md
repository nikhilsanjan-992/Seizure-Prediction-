# NeuroSelect — Project Handover

## 1. Project overview

NeuroSelect is an EEG-based epileptic seizure detection prototype using the CHB-MIT dataset.

The project includes:
- EEG preprocessing and segmentation.
- 22-, 5- and 4-channel configurations.
- CNN-BiLSTM as the primary proposed model.
- Random Forest as a comparison baseline.
- FastAPI backend and React frontend.

Current scope is seizure detection, not early seizure prediction.

## 2. Completed work

- EEG preprocessing and dataset pipeline.
- CHB-MIT seizure annotation-based window labelling.
- Electrode selection and channel comparison.
- CNN-BiLSTM detection prototype.
- Random Forest baseline.
- Expanded CHB06 development-data training and grouped validation.
- Independent audit of expanded validation labels, predictions and metrics.
- FastAPI inference backend.
- React frontend and probability timeline.
- Automated tests and experiment documentation.

Expanded validation is development evidence, not final-test performance. The CNN-BiLSTM still has substantial false-positive limitations.

## 3. Attribution experiment — awaiting training

The attribution experiment investigates the effects of:
- Training-recording diversity.
- Number of unique training windows.
- Number of optimizer steps.

Status:
- Protocol reviewed.
- Normalization and training-window preparation independently checked.
- Three-seed sampling lists generated reproducibly.
- 24 attribution tests and dry-run checks reported passing.
- Training has NOT started.
- No attribution results exist.

The experiment is awaiting computer readiness and training execution. Do not report attribution conclusions until training and independent result verification are complete.

Key files:
- `scripts/run_attribution_experiment.py`
- `tests/test_attribution_experiment.py`
- `results/chb06_attribution/PROTOCOL.md`
- `results/chb06_attribution/protocol.json`
- `results/chb06_attribution/normalization.json`
- `results/chb06_attribution/training_windows/`

## 4. Next steps

1. Ensure at least 2.5 GB of free physical RAM before training.
2. Keep the computer plugged in, awake and adequately cooled.
3. Run the approved three-seed attribution experiment.
4. Independently verify predictions, metrics and factor effects.
5. Evaluate the 5-channel and 4-channel configurations on development data.
6. Select the alarm threshold using development recordings only.
7. Freeze the model and evaluation procedure.
8. Evaluate reserved final-test recordings once.
9. Update the manuscript, tables, figures and final status with verified results.

## 5. Research limitations

- Current experiments use one patient (CHB06).
- The number of seizure events is limited.
- Unannotated background intervals are not clinically verified normal EEG.
- Report precision, recall, false alarms per hour and time-in-alarm together.
- Current filtering is not validated for real-time operation.
- The 22-channel configuration contains a reversed-polarity duplicate derivation, representing 21 independent signals.

## 6. Final-test protection

Reserved final-test recordings must not be opened during protocol development, debugging, model tuning or threshold selection.

Do not access final-test EEG until all development decisions and the evaluation procedure are frozen.

## 7. Dataset and Git information

- Repository: https://github.com/nikhilsanjan-992/Seizure-Prediction-.git
- Working branch: `fix/seizure-detection-prototype`
- Raw EDF recordings 01, 02 and 04 are tracked through Git LFS.
- The 13 additional EDF recordings are excluded from Git and must be downloaded from the official CHB-MIT/PhysioNet source and checksum-verified.

## 8. Documentation status

Use these as current project references:
- `README.md`
- `results/FINAL_STATUS.md`
- `results/chb06_attribution/PROTOCOL.md`

The following documents are marked outdated and must be reviewed before relying on them:
- `paper/PAPER_READINESS.md`
- `paper/reproducibility.md`

## 9. Handover rules

- Inspect existing code and saved outputs before changing them.
- Preserve previous experiment results.
- Record all experimental changes.
- Never claim an experiment passed unless it was actually run and verified.
- Distinguish completed work, development results and pending research.
