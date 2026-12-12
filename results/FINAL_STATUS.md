# NeuroSelect: project status

Date: 12 December 2026, updated after the expanded-data experiment. Branch:
`fix/seizure-detection-prototype`.

## Summary

- **The prototype works end to end.** A real CHB-MIT recording can be uploaded in the browser,
  scored by a trained model, and shown with the same scores as the offline evaluation.
- **More training data improved detection, but it is not usable yet.** Trained on 6-7 recordings
  instead of one, the same 22-channel CNN-BiLSTM detected all 7 validation seizures and was in alarm
  5.8% of the time. It still raises about 18 false alarms per hour, with 2.1% window precision.
- **The final test has not been run.** Seven recordings with three seizures are reserved for it, and
  their EEG has not been opened.
- **The application still serves the original models,** which are in alarm 39-57% of the time.
- **The scope is narrow.** This is seizure detection, not early prediction, on one subject
  (chb06). It says nothing about other patients.

## Progress

| Stage | Status |
|---|---|
| Working prototype: pipeline, backend, frontend | Done |
| Original experiment: 22, 5 and 4 channels, with Random Forest baseline | Done |
| Diagnosis of the false alarms | Done |
| 13 more chb06 recordings, checksums verified | Done |
| Expanded-data training and validation, 22 channels | Done |
| Alarm threshold and smoothing, chosen on validation predictions | Proposed, not started |
| Architecture or hyperparameter changes | Not started |
| Expanded-data models with 5 and 4 channels | Not started |
| Final test on the reserved recordings | Not started |
| Rewrite of `paper/` | Not started |

## Results: expanded data (validation)

Nine recordings, 35.7 hours, 7 seizures, 25,678 windows of which 25 are seizure. Each recording is
scored by a model that was not trained on it. 22 channels, one random seed, threshold 0.5.

| Model | TN / FP / FN / TP | Seizures detected | Time in alarm | False alarms / hour | Recall | Precision | Specificity | F1 | Mean ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN-BiLSTM | 24849 / 804 / 8 / 17 | 7 of 7 | 5.8% | 17.60 | 0.6800 | 0.0207 | 0.9687 | 0.0402 | 0.964 |
| Random Forest | 25644 / 9 / 24 / 1 | 1 of 7 | 0.07% | 0.22 | 0.0400 | 0.1000 | 0.9996 | 0.0571 | 0.938 |

Mean ROC-AUC is the unweighted average over the four recordings that contain seizures. The other five
recordings have no ROC-AUC, so their false alarms do not affect it.

CNN-BiLSTM by recording:

| Recording | Seizures detected | Seizure windows found | False-positive windows | False alarms / hour | Time in alarm | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| chb06_01 | 3 of 3 | 5 of 10 | 63 | 12.98 | 4.5% | 0.934 |
| chb06_02 | none present | - | 59 | 12.50 | 4.0% | - |
| chb06_03 | none present | - | 59 | 11.75 | 3.8% | - |
| chb06_04 | 2 of 2 | 6 of 8 | 26 | 6.79 | 2.3% | 0.996 |
| chb06_05 | none present | - | 25 | 5.75 | 1.7% | - |
| chb06_06 | none present | - | 211 | 39.00 | 13.0% | - |
| chb06_07 | none present | - | 101 | 19.50 | 6.4% | - |
| chb06_09 | 1 of 1 | 4 of 4 | 93 | 17.50 | 6.0% | 0.996 |
| chb06_10 | 1 of 1 | 2 of 3 | 167 | 31.75 | 10.8% | 0.931 |

What these results support:

- Training on a single recording was a major cause of the original false alarms. On the same
  recordings, precision rose from 0.0019 to 0.0202 against the model trained on `chb06_01`, and from
  0.0023 to 0.0151 against the model trained on `chb06_04`. Recall rose as well. The full comparison
  is in [README.md](../README.md).
- The detections are unlikely to be chance alone. Alarms covering the same time at random positions
  would touch about 0.7 of the 7 seizures.
- The Random Forest separates the classes fairly well by ROC-AUC, but rarely reaches the 0.5
  threshold, so it misses 6 of 7 seizures.
- `chb06_06` and `chb06_10`, scored by the same model, produce 47% of the false-positive windows.

These are development results. They may be used to choose settings, so they cannot also serve as the
final evaluation.

## Results: original experiment

Held-out recordings `chb06_01` and `chb06_04` combined: 5,527 windows, 18 of them seizure.

| Model | Channels | TN / FP / FN / TP | Seizures detected | Time in alarm | False alarms / hour | Recall | Precision | Specificity | F1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| CNN-BiLSTM | 22 | 3710 / 1799 / 10 / 8 | 5 of 5 | 45.4% | 57.86 | 0.4444 | 0.0044 | 0.6734 | 0.0088 |
| CNN-BiLSTM | 5 | 3783 / 1726 / 11 / 7 | 4 of 5 | 39.0% | 40.83 | 0.3889 | 0.0040 | 0.6867 | 0.0080 |
| CNN-BiLSTM | 4 | 3413 / 2096 / 9 / 9 | 5 of 5 | 56.8% | 75.93 | 0.5000 | 0.0043 | 0.6195 | 0.0085 |
| Random Forest | 22 | 5479 / 30 / 17 / 1 | 1 of 5 | 0.9% | 1.82 | 0.0556 | 0.0323 | 0.9946 | 0.0408 |
| Random Forest | 5 | 5408 / 101 / 13 / 5 | 3 of 5 | 3.4% | 9.88 | 0.2778 | 0.0472 | 0.9817 | 0.0806 |
| Random Forest | 4 | 5378 / 131 / 13 / 5 | 3 of 5 | 4.2% | 10.92 | 0.2778 | 0.0368 | 0.9762 | 0.0649 |

False alarms per hour on `chb06_02`, which has no seizures:

| Model | Channels | Trained on chb06_01 | Trained on chb06_04 |
|---|---:|---:|---:|
| CNN-BiLSTM | 22 | 37.25 | 94.00 |
| CNN-BiLSTM | 5 | 6.00 | 84.75 |
| CNN-BiLSTM | 4 | 74.75 | 94.75 |
| Random Forest | 22 | 5.00 | 1.50 |
| Random Forest | 5 | 17.50 | 5.50 |
| Random Forest | 4 | 23.50 | 5.50 |

What these results support:

- In the combined results the Random Forest has higher precision and F1 for every channel count.
  Per held-out recording, its average precision is higher in six of six comparisons and its ROC-AUC
  in five of six. With 22 channels it detects no seizure in `chb06_04`.
- The CNN-BiLSTM overlaps more seizures, but it is also in alarm for 39-57% of the time, so some
  overlap is expected by chance.
- No channel count can be called better than another. The differences rest on five seizures.
- Channel selection is unstable. Training on `chb06_01` selects F3-C3, FZ-CZ, FT9-FT10, F4-C4 and
  CZ-PZ; training on `chb06_04` selects FP2-F8, C3-P3, P4-O2, P7-O1 and P3-O1. No channel is in
  both lists.

The epochs, threshold and protocol of this experiment were fixed before any result was seen, and
nothing in it was tuned afterwards. [README.md](../README.md) gives the method and the ROC-AUC values.

## What was tested

All commands were run on real chb06 recordings whose SHA-256 checksums match PhysioNet.

| Check | Command | Outcome |
|---|---|---|
| Test suite | `python -m pytest` | 42 passed, 3 third-party warnings |
| Expanded data: files | `python scripts/run_improved_experiment.py check` | 0 problems: 16 checksums match, 9 development recordings have 22 channels at 256 Hz and 7 seizures |
| Expanded data: training and validation | `python scripts/run_improved_experiment.py more-data` | Exit 0, 4 folds. Metrics recomputed from the saved predictions with separate code: no mismatch |
| Training and evaluation | `python scripts/run_experiment.py` | Exit 0, 6 models |
| Baseline | `python scripts/run_baseline.py` | Exit 0 |
| Dataset validation | `python scripts/validate_dataset.py` | Passed: 8,406 windows, 22 channels, 18 seizure, no NaN or infinity |
| Experiment validation | `python scripts/validate_experiment.py` | 44 of 44 checks passed |
| Preprocessing check | `python scripts/test_preprocessing.py` | Success, after fixing a crash found by this run |
| Model shape check | `python scripts/test_model.py` | Success |
| Frontend build | `npm run build` in `frontend/` | Exit 0 |

The test suite was rerun after the expanded-data code changes. The other checks of the original
experiment, the backend and the browser were run before them and not repeated.

**Live backend** (uvicorn on port 8000): `/health`, `/channels` and `/metrics` returned 200. `/predict`
on the full `chb06_04.edf` returned 200 for 22, 5 and 4 channels, in 8 to 16 seconds. A non-EDF file
and an unknown configuration each returned 400 with a clear message.

**Browser** (Microsoft Edge, real frontend and backend, `chb06_04.edf`):

- The results table equals `comparison.csv` for all three configurations.
- All 2,651 window scores equal the stored evaluation scores, with a maximum difference of 0.
- The verdict, window counts, detections table, chart and channel list match the backend response.
- A corrupted file shows the backend's error message. There were no page errors.

The browser check was a one-off script and is not part of the repository. The backend and
pipeline checks are in `tests/`.

## Requested fixes

| Finding | Status |
|---|---|
| EDF discovery called in the wrong module | Fixed |
| Validation set without seizures, leaking channel selection | Fixed: one seizure recording held out per fold, selection on training data only |
| Class weights computed but not used, data not shuffled | Fixed and tested |
| `select_electrodes.py` broken | Fixed and run |
| Backend normalized each upload with its own statistics | Fixed: uses the saved training statistics |
| "Prediction" wording, fake signal preview, fake progress | Removed. Real scores and results are shown |
| Validation script expected the wrong channel count | Fixed: expects 22 |
| Documentation mixed working and unverified features | README and this file rewritten; `paper/` marked as outdated |
| Metrics from synthetic signals | Replaced by real results in a separate folder. Old files kept; see [LEGACY_ARTIFACTS.md](LEGACY_ARTIFACTS.md) |

## Remaining issues

**Research**

1. Detection performance is not usable: about 18 false alarms per hour with the expanded data.
   Settings may be chosen on the nine development recordings only, then confirmed once on the
   reserved test recordings.
2. Only one subject and one random seed were used. There are no confidence intervals, and
   generalization to other patients is untested.
3. Background labels are weak. CHB-MIT marks only seizures, so unannotated EEG is assumed to be
   background.
4. The original models flag most of `chb06_04` after about 1 h 45 min. An earlier version of this file
   blamed rising EEG amplitude; testing did not support that. The flagged windows contain more
   20-40 Hz activity, but removing it barely helped, so the exact cause is not established. The
   expanded-data model is in alarm for 2.3% of this recording.
5. The 22 channels hold 21 independent signals, because `P7-T7` is `T7-P7` with reversed polarity.

**Software**

6. `paper/` still describes the older, unexecuted experiment. It carries a notice but must be
   rewritten before submission.
7. `scripts/create_sample_edf.py` writes synthetic files into the real data folder. Do not run it
   there. Both experiments now use fixed lists of recordings, so extra files are ignored. The older
   `scripts/check_edf.py`, `scripts/inspect_duplicate_channel.py` and `scripts/inspect_dataset.py
   --all` open every recording, including the final test ones. Do not run them before the final test.
8. `scripts/test_preprocessing.py` also applies a notch filter, which the experiment does not use.
   It checks the general preprocessing functions, not the experiment's exact filter.
9. The interface shows the original CNN-BiLSTM models and results only, not the Random Forest or the
   expanded-data models.
10. The filter needs future samples, so the system works on recorded files and not in real time.
11. The backend has no authentication and was tested only on one Windows computer.

## Files

**New:** `src/inference.py`, `frontend/src/ProbabilityTimeline.jsx`, `tests/` (6 files), `pytest.ini`,
`requirements-dev.txt`, `results/LEGACY_ARTIFACTS.md`, `results/chb06_detection/`,
`models/chb06_detection/`.

**New for the expanded-data experiment:** `scripts/run_improved_experiment.py`,
`tests/test_improved_experiment.py` (one of the 6), `results/chb06_improved/`,
`models/chb06_improved/`, and 13 recordings in `Data/Raw/chb06/` that are excluded from Git. It also
changed `src/config.py`, `src/dataset.py`, `src/train.py` and `.gitignore`.

**Modified:**

- `.gitignore`
- `src/`: `config.py`, `dataset.py`, `electrode_selection.py`, `evaluate.py`, `preprocessing.py`,
  `train.py`
- `scripts/`: `run_baseline.py`, `run_experiment.py`, `select_electrodes.py`,
  `test_preprocessing.py`, `validate_dataset.py`, `validate_experiment.py`
- `backend/main.py`
- `frontend/`: `index.html`, `src/App.jsx`, `src/api.js`, `src/index.css`
- `README.md`, `results/FINAL_STATUS.md`
- `paper/` (outdated notice only): `manuscript.md`, `PAPER_READINESS.md`, `reproducibility.md`,
  `figures/README.md`, `tables/table_electrode_selection.md`, `tables/table_main_results.md`

**Unchanged:** `results/metrics/`, `results/plots/` and `models/cnn_bilstm_*.keras` are
byte-identical to their state before this work. No file was deleted.
