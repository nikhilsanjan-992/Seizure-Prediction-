# NeuroSelect

EEG seizure **detection** with 22, 5 and 4 bipolar channels, using a CNN-BiLSTM on CHB-MIT
recordings.

> **This is seizure detection, not early seizure prediction.** The model decides whether a
> 10-second window contains a seizure that is already happening. It uses no preictal labels, no
> prediction horizon and gives no advance warning. The repository name is historical.
>
> Research prototype from one subject. Not a clinical or diagnostic device.

## Results

**The software works end to end, but the models are not yet useful detectors.** Two experiments have
been run with the same CNN-BiLSTM:

- **Original experiment:** trained on one recording. The models are in alarm for 39-57% of the time.
- **Expanded data:** trained on 6-7 recordings, 22 channels. This cut the false-positive windows
  sharply and all 7 validation seizures were detected, but there are still about 18 false alarms per
  hour and only about 1 in 48 flagged windows is a seizure.

The expanded-data numbers are **validation results**. A final test set has been set aside and has not
been used.

### Expanded data (22 channels, validation)

Nine recordings, 35.7 hours, 7 seizures, 25,678 windows of which 25 are seizure. Every recording is
scored by a model that was not trained on it. The Random Forest is trained on the same windows.

| Model | Seizures detected | Time in alarm | False alarms / hour | Window recall | Window precision | Specificity | F1 | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN-BiLSTM | 7 of 7 | 5.8% | 17.60 | 0.6800 | 0.0207 | 0.9687 | 0.0402 | 0.964 |
| Random Forest | 1 of 7 | 0.07% | 0.22 | 0.0400 | 0.1000 | 0.9996 | 0.0571 | 0.938 |

Mean ROC-AUC is the average over the four recordings that contain seizures.

The original CNN-BiLSTM models compared with the expanded-data models, on the same recordings. Each
original model is scored only on recordings it was not trained on, so the two pairs cover different
recordings:

| CNN-BiLSTM | Scored on | Seizures detected | Time in alarm | False alarms / hour | Recall | Precision | Specificity | F1 | Mean ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original, trained on chb06_01 | 03, 04, 05, 06, 09, 10 | 4 of 4 | 25.0% | 31.46 | 0.4000 | 0.0019 | 0.8159 | 0.0038 | 0.689 |
| Expanded data | same 6 | 4 of 4 | 6.3% | 18.92 | 0.8000 | 0.0202 | 0.9659 | 0.0395 | 0.975 |
| Original, trained on chb06_04 | 01, 02, 05, 06, 07, 09, 10 | 5 of 5 | 34.4% | 80.87 | 0.5294 | 0.0023 | 0.8061 | 0.0046 | 0.686 |
| Expanded data | same 7 | 5 of 5 | 6.6% | 19.85 | 0.6471 | 0.0151 | 0.9643 | 0.0295 | 0.954 |

- **More training recordings helped** on every measure in both comparisons, except seizures detected,
  which was already complete.
- **Neither model is clearly better.** The CNN-BiLSTM finds the seizures but raises many false
  alarms. The Random Forest raises few, but misses 6 of 7 seizures; its higher precision is 1 correct
  window out of 10 flagged.
- **False alarms are uneven.** `chb06_06` and `chb06_10` produce 47% of the CNN-BiLSTM's
  false-positive windows.
- **The evidence is small:** 7 seizures, one patient, one random seed.

### Original experiment (one training recording)

In this experiment a simple Random Forest does better than the CNN-BiLSTM on most measures.

Both held-out seizure recordings combined (7.7 hours, 5 seizures, 5,527 windows of which 18 are
seizure):

| Model | Channels | Seizures detected | Time in alarm | False alarms / hour | Window recall | Window precision | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN-BiLSTM | 22 | 5 of 5 | 45.4% | 57.86 | 0.4444 | 0.0044 | 0.6734 | 0.0088 |
| CNN-BiLSTM | 5 | 4 of 5 | 39.0% | 40.83 | 0.3889 | 0.0040 | 0.6867 | 0.0080 |
| CNN-BiLSTM | 4 | 5 of 5 | 56.8% | 75.93 | 0.5000 | 0.0043 | 0.6195 | 0.0085 |
| Random Forest | 22 | 1 of 5 | 0.9% | 1.82 | 0.0556 | 0.0323 | 0.9946 | 0.0408 |
| Random Forest | 5 | 3 of 5 | 3.4% | 9.88 | 0.2778 | 0.0472 | 0.9817 | 0.0806 |
| Random Forest | 4 | 3 of 5 | 4.2% | 10.92 | 0.2778 | 0.0368 | 0.9762 | 0.0649 |

ROC-AUC for each held-out recording (0.5 is chance):

| Model | Channels | chb06_04 | chb06_01 |
|---|---:|---:|---:|
| CNN-BiLSTM | 22 | 0.5268 | 0.7048 |
| CNN-BiLSTM | 5 | 0.3574 | 0.7078 |
| CNN-BiLSTM | 4 | 0.4639 | 0.7005 |
| Random Forest | 22 | 0.7584 | 0.6828 |
| Random Forest | 5 | 0.7678 | 0.7360 |
| Random Forest | 4 | 0.7915 | 0.7111 |

How to read these numbers:

- **"5 of 5 seizures" is not a success.** A detector that is in alarm about half of the time
  overlaps most seizures by chance. Only about 1 in 230-250 windows flagged by a CNN-BiLSTM is a
  seizure.
- **Accuracy is misleading**, so it is left out. Always answering "background" would score 99.67%;
  the CNN-BiLSTM models score 62-69%.
- **No channel count can be called best.** With five seizures, a difference of one seizure or a
  few windows is not evidence. These results do not show that 4 or 5 channels can replace 22.
- **Trained on one recording, the CNN-BiLSTM does not carry over to another.** It is close to or
  below chance on chb06_04, where it flags most windows after about 1 h 45 min. Those windows contain
  more 20-40 Hz activity, but removing it barely helped, so the exact cause is not established.
  Higher EEG amplitude, the earlier explanation, was tested and not supported.

No setting of the original experiment was changed after its results were seen. The expanded-data
experiment was designed afterwards, in response to them.

## Data

Subject chb06 of the [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/),
256 Hz. All 16 files match the SHA-256 checksums published by PhysioNet.

| Use | Recordings | Seizures |
|---|---|---:|
| Original experiment | 01, 02, 04 | 5 |
| Expanded data: training and validation | 01, 02, 03, 04, 05, 06, 07, 09, 10 | 7 |
| Final test, **not used yet** | 13, 14, 15, 16, 17, 18, 24 | 3 |

The final test recordings have only been checksummed; their EEG has not been opened. They are to be
scored once, after every setting is fixed. 01, 02 and 04 were already examined in the original
experiment, so they can no longer serve as test data.

The original experiment in detail:

| Recording | Length | Seizures | Seizure windows | Background windows |
|---|---:|---:|---:|---:|
| chb06_01 | 4.01 h | 3 | 10 | 2,870 |
| chb06_02 | 4.00 h | 0 | 0 | 2,879 |
| chb06_04 | 3.68 h | 2 | 8 | 2,639 |
| **Total** | | **5** | **18** | **8,388** |

That is 8,406 labelled windows of 2,560 samples on 22 channels. Another 8 windows that overlap
a seizure by less than half are excluded.

- **Background labels are weak.** CHB-MIT annotates seizures only. Every other period is
  *assumed* to be background; nobody has verified it as normal EEG.
- **22 channels, 21 independent signals.** `P7-T7` is `T7-P7` with reversed polarity
  (correlation -1.0). Both stay in the 22-channel montage to match the dataset, but a reduced
  montage never contains both. The EDF files have a 23rd channel, an exact copy of `T8-P8`,
  which is dropped.

## Method

The original experiment:

1. **Folds.** Leave-one-seizure-recording-out: train on `chb06_01` and test on `chb06_04`, then
   the reverse. Each seizure is tested once, by a model that never saw its recording.
   `chb06_02` has no seizures, so it is never trained on and only measures false alarms.
2. **No validation set.** With two seizure recordings, a validation set would contain no seizure
   or would use up a training recording. The number of epochs (10) and the threshold (0.5) were
   fixed before any result was seen. There is no early stopping and no threshold tuning.
3. **Preprocessing.** 0.5-40 Hz Butterworth band-pass (4th order, zero-phase), no notch filter,
   then z-scoring with the mean and standard deviation of the fold's training recording.
4. **Windows.** 10 s, every 5 s. A window is a seizure if at least half of it is annotated as
   seizure. For training only, seizure windows are taken every 1 s and at most 1,000 windows per
   recording are used. These overlap heavily and do not add independent seizures.
5. **Channel selection.** Mean ANOVA F-statistic over 11 features per channel, computed on the
   fold's training windows only.
6. **Model.** Conv1D(32) - BatchNorm - ReLU - MaxPool - Conv1D(64) - BatchNorm - ReLU -
   BiLSTM(32) - Dropout(0.3) - Dense(1, sigmoid). Adam 1e-3, batch size 8, balanced class
   weights, reshuffled every epoch, seed 42.
7. **Evaluation.** Every window of the held-out recordings is scored at the natural class balance.
8. **Baseline.** Random Forest (200 trees, balanced class weights) on the mean, standard deviation,
   RMS and peak-to-peak amplitude of each channel, with the same folds, channels, windows and
   threshold.

The expanded-data experiment keeps the architecture, preprocessing, class weighting, epochs, batch
size, seed and threshold. It differs in three ways:

- **Four folds over nine recordings.** Validation recordings are 01+02+07, 04+03, 09+05 and 10+06.
  Each fold trains on all the others.
- **At most 500 training windows per recording** instead of 1,000, so 3,000-3,500 per fold.
- **22 channels only.** There is no channel selection.

`src/inference.py` produces the predictions for both the evaluation and the backend, with the
saved channel order, filter settings and training statistics.

## Status

| Feature | Status |
|---|---|
| EDF loading, summary parsing, filtering, windowing, labelling | Implemented, tested on chb06 |
| Channel selection per fold | Implemented, run on chb06 |
| 22/5/4 CNN-BiLSTM training and evaluation | Implemented, run on chb06 |
| Random Forest baseline | Implemented, run on chb06 |
| Re-validation of results (`scripts/validate_experiment.py`) | Implemented, run on chb06 |
| FastAPI backend and React frontend | Implemented, tested with chb06 recordings |
| Expanded-data training, 22 channels | Implemented, run on chb06 (validation results only) |
| Expanded-data training, 5 and 4 channels | Not run |
| Final test on the reserved recordings | Not run |
| Expanded-data models in the application | Not connected. The backend serves the original models |
| Useful detection performance | Not achieved, see [Results](#results) |
| Other CHB-MIT subjects | Not tested |
| Performance on other subjects | Not established |
| Clinical validity | Not established |
| Wearable or real-time use | Not implemented. The zero-phase filter needs future samples |
| Early seizure prediction | Not implemented |

## Limitations

- One subject and seven seizures so far. No claim about other patients is possible.
- One random seed in both experiments, so no confidence intervals are given.
- The expanded-data results are validation results. Any setting chosen from them must be confirmed on
  the final test recordings.
- Channel selection is unstable: the two folds' top-5 lists have no channel in common. The
  selected channels must not be presented as optimal electrodes.
- The original models, including those in the application, are trained on a single recording each.

The full account of what was built, tested and left open is in
[results/FINAL_STATUS.md](results/FINAL_STATUS.md).

## Setup

Python 3.12 and Node.js, from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt     # requirements.txt is enough without the tests
cd frontend; npm ci; cd ..
```

Place the recordings and `chb06-summary.txt` in `Data/Raw/chb06/`. The 13 recordings added for the
expanded-data experiment (1.86 GB) are not in Git; download them from
[PhysioNet](https://physionet.org/content/chbmit/1.0.0/chb06/).

## Reproducing the experiments

Original experiment:

```powershell
python scripts/select_electrodes.py     # channel selection per fold
python scripts/run_experiment.py        # trains 6 models (2 folds x 22/5/4 channels)
python scripts/run_baseline.py          # Random Forest on the same folds
python scripts/validate_experiment.py   # recomputes and checks everything above
python -m pytest                        # test suite
```

The first three refuse to replace existing results unless given `--overwrite`.

Expanded data, about 1 h 35 min on a laptop CPU:

```powershell
python scripts/run_improved_experiment.py check      # checksums, channels, annotations
python scripts/run_improved_experiment.py more-data  # trains and validates 4 folds
```

Finished folds are skipped, so an interrupted run can be resumed. Results of either experiment can
differ slightly between machines because TensorFlow is not bit-reproducible across CPUs.

| Output | Location |
|---|---|
| Comparison table, per-recording metrics | `results/chb06_detection/comparison.csv`, `metrics.json` |
| Random Forest results | `results/chb06_detection/baseline_comparison.csv` |
| Outcome of the 44 re-validation checks | `results/chb06_detection/validation.json` |
| Protocol, data checksums, software versions | `results/chb06_detection/experiment_config.json` |
| Score of every held-out window | `results/chb06_detection/<fold>/predictions_<n>.csv` |
| Models with channels and normalization | `models/chb06_detection/<fold>/` |
| Expanded data: metrics, training curve, score of every window | `results/chb06_improved/more_data/<fold>/` |
| Expanded data: models | `models/chb06_improved/more_data/<fold>/` |

`results/metrics/`, `results/plots/` and `models/cnn_bilstm_*.keras` are older files that appear
to come from synthetic signals. Do not cite them; see
[results/LEGACY_ARTIFACTS.md](results/LEGACY_ARTIFACTS.md).

## Running the application

```powershell
python -m uvicorn backend.main:app --port 8000
cd frontend; npm run dev                # second terminal, http://localhost:5173
```

The backend serves the original models of the fold trained on `chb06_01`, so `chb06_04.edf` is the fair
file for a demonstration. The interface warns when an uploaded file was used for training.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Which data, models and results are available |
| `GET /channels` | Channels of the served models, and the selection of each fold |
| `GET /metrics` | Measured results |
| `POST /predict` | `file` (`.edf` or `.edf.gz`, 256 Hz, CHB-MIT bipolar channels) and `configuration` (`22`, `5` or `4`). Returns detections and the score of every window |

## Project structure

```
src/        pipeline: config, eeg_pipeline, preprocessing, dataset, electrode_selection,
            model, train, inference, evaluate, validation
scripts/    command-line runners
backend/    FastAPI application
frontend/   React + Vite application
tests/      pytest suite
Data/       CHB-MIT recordings (Raw) and the windowed dataset (Processed)
models/     trained models: chb06_detection/ (original), chb06_improved/ (expanded data)
results/    metrics and plots: chb06_detection/ (original), chb06_improved/ (expanded data)
paper/      manuscript draft, written before the experiment was run
```
