# Channel experiment: protocol

Written on 13 December 2026, before any model of this experiment was trained. Status: **code tested on
synthetic signals only. No EEG has been used for channel selection, training or scoring.**

The task is seizure **detection** on one subject (chb06), not early prediction.

This is a new experiment. It does not replace or change the protocol or the results of the earlier
ones (`chb06_detection`, `chb06_improved`, `chb06_attribution`).

## 1. Question and hypothesis

**Question.** Can the CNN-BiLSTM keep its seizure-detection performance when the input is reduced from
22 EEG channels to 5 or 4, with the channels chosen by a data-driven ranking?

**Hypothesis.** With 5 channels, and with 4, the mean ROC-AUC is at most 0.05 lower than with 22.

| PICO | |
|---|---|
| Population | CHB-MIT recordings of subject chb06, with and without seizures |
| Intervention | 5 or 4 channels selected by ANOVA F-score ranking, CNN-BiLSTM |
| Comparison | All 22 channels, same CNN-BiLSTM |
| Outcome | ROC-AUC, accuracy, precision, recall, specificity, F1, false alarms per hour, time in alarm, seizures detected |

The channels are chosen by the F-score ranking **before** training. The CNN-BiLSTM does not choose them.

## 2. Data and folds

Nine development recordings: 35.7 hours and 7 seizures. The folds are those of the expanded-data
experiment.

| Fold | Trains on | Held out | Training windows (seizure + background) | Held-out windows (seizure + background) | Held-out seizures |
|---|---|---|---:|---:|---:|
| `val_chb06_01` | 03, 04, 05, 06, 09, 10 | 01, 02, 07 | 3,000 (72 + 2,928) | 8,638 (10 + 8,628) | 3 |
| `val_chb06_04` | 01, 02, 05, 06, 07, 09, 10 | 04, 03 | 3,500 (77 + 3,423) | 5,526 (8 + 5,518) | 2 |
| `val_chb06_09` | 01, 02, 03, 04, 06, 07, 10 | 09, 05 | 3,500 (102 + 3,398) | 5,757 (4 + 5,753) | 1 |
| `val_chb06_10` | 01, 02, 03, 04, 05, 07, 09 | 10, 06 | 3,500 (106 + 3,394) | 5,757 (3 + 5,754) | 1 |

Another 10 held-out windows overlap a seizure by less than half. They are scored but do not count as
seizure or background.

All of the following is unchanged from the expanded-data experiment:

- **Preprocessing.** 256 Hz, 0.5-40 Hz Butterworth band-pass (4th order, zero-phase), no notch filter.
- **Windows.** 10 s, every 5 s.
- **Labels.** Seizure if at least half of the window is annotated as seizure, background if none of it
  is. Background means "not annotated"; nobody verified it as normal EEG.
- **Training windows.** 500 per recording: every seizure window at a 1 s step, and background windows
  drawn at random. The draw always uses seed 42.

## 3. Separation of training and held-out data

Whole recordings are held out. A fold's held-out recordings are not used for its channel ranking,
normalization, class weights or training. There is no early stopping, no checkpoint selection and no
threshold tuning, so held-out data decide nothing.

## 4. Channel selection

The established method, unchanged, run once per fold on that fold's training windows:

1. Compute 11 features per channel and window: mean, standard deviation, variance, RMS, line length,
   Hjorth mobility, Hjorth complexity, and relative delta, theta, alpha and beta power.
2. Compute the ANOVA F-score of each feature, seizure against background windows.
3. A channel's score is the mean of its 11 F-scores, divided by the highest channel's mean.
4. Rank the channels. Ties are ordered by name.
5. Take the best 5, skipping a channel whose reversed-polarity copy is already chosen (`P7-T7` and
   `T7-P7`). The best 4 are the first 4 of these.

Each fold has its own channels. They are the top-ranked channels of that fold, not optimal electrodes.

**Windows used for the ranking.** The ranking uses exactly the windows the model is trained on, which
is the stated rule of the existing code. The existing function would not do that here: it stops at
2,000 windows, or 285-333 per recording, while training uses 500. This experiment therefore calls the
same feature, score, ranking and selection functions on the training windows directly. The method is
the same; the number of windows is not the function's default.

## 5. Configurations

| Configuration | Input channels | CNN-BiLSTM parameters |
|---|---|---:|
| 22 channels | All 22 bipolar channels (21 independent signals) | 35,041 |
| 5 channels | Best 5 of the fold | 32,321 |
| 4 channels | Best 4 of the fold | 32,161 |

Within a fold, the three configurations are trained on the same windows, in the same order for the same
seed, with the same class weights. Normalization is per channel, so a channel has identical values in
every configuration. Only the number of input columns differs.

A channel is the difference between two electrodes, so 5 channels can need up to 10 electrodes. The
number of electrodes is reported for every selection.

## 6. Seeds

42, 43 and 44. The seed sets the first weights, the dropout and the order of the windows.

It does not change the training windows or the selected channels. The spread across seeds therefore
shows training randomness only, not the effect of choosing other windows, recordings or patients.

3 configurations x 4 folds x 3 seeds = **36 models**. The 22-channel models are trained again for all
three seeds, so that every model comes from the same code.

## 7. Model and training

- Conv1D(32, 5) - BatchNorm - ReLU - MaxPool - Conv1D(64, 3) - BatchNorm - ReLU - BiLSTM(32) -
  Dropout(0.3) - Dense(1, sigmoid). Unchanged.
- Adam with a constant learning rate of 0.001, binary cross-entropy, batch size 8, 10 epochs (3,750
  steps in the first fold, 4,380 in the others).
- Balanced class weights from the fold's training labels.
- The model after the last epoch is used. The threshold is fixed at 0.5.

## 8. Metrics

Every held-out window is scored at its natural class balance.

| Metric | Calculation |
|---|---|
| **ROC-AUC (primary)** | One value per recording with seizures, then the unweighted mean over those four recordings (01, 04, 09, 10) |
| Accuracy, precision, recall, specificity, F1 | From the true and false positives and negatives, added over the nine recordings |
| False alarms per hour | Flagged windows that touch or overlap are merged into one alarm. An alarm that overlaps no seizure is a false alarm. Total divided by total hours |
| Time in alarm | Total length of all alarms divided by total recording time |
| Seizures detected | Seizures overlapped by at least one alarm, out of 7 |

- Scores of different models are not on a common scale, so they are never pooled into one ROC-AUC.
- **Accuracy is never used alone.** Always answering "background" would score 99.9%.
- False alarms per hour is always reported with time in alarm, because one very long alarm counts once.
- Results are given per seed, with mean and standard deviation over the three seeds.

## 9. Proposed criterion for "performance maintained"

> **Provisional, subject to supervisor approval.** It must be confirmed or changed before training
> starts, not after results are seen.

A reduced configuration meets the criterion if its mean ROC-AUC is **no more than 0.05 below** that of
the 22-channel configuration with the same seed, **in each of the three seeds**.

- This is a descriptive rule with a chosen margin. It is not a statistical non-inferiority test, and no
  significance is claimed.
- The result is always stated with the 22-channel ROC-AUC itself, recall, false alarms per hour, time
  in alarm and seizures detected. Staying close to a weak reference is not useful performance.
- If the criterion is not met, that is the result. The margin, the seeds and the threshold are not
  changed afterwards.

**Reproduction check.** The 22-channel models with seed 42 repeat the expanded-data experiment
(ROC-AUC 0.964, 17.60 false alarms per hour). Both results are listed side by side. Small differences
are expected, because training is not exactly repeatable. A large difference, or a large spread across
seeds, must be reported first, because it weakens the comparison. The attribution experiment gives
reason for caution: with slightly fewer windows and steps, its 22-channel models reached only 0.699.

## 10. Protection against data leakage

| Risk | Protection |
|---|---|
| Ranking sees held-out EEG | While a fold's data are prepared, only its training recordings can be opened. During the ranking itself, none can |
| A selection from another fold or experiment is used | Every selection stores its recordings and is refused if they are not the fold's own |
| Training data differ from the expanded-data experiment | Recordings, window counts, mean and standard deviation are compared with the earlier models before the ranking |
| Training data change between runs | The SHA-256 of the training windows is stored and checked by every job |
| Configurations are scored on different windows | Recording, start time and label of every window must equal the stored windows of the expanded-data experiment |
| Results edited or mixed up | Checksums for every output, and all metrics are recomputed from the predictions before any table is written |

**Remaining limits.** All recordings come from one patient, and models are partly trained on recordings
made after the held-out ones. The folds share training recordings, so they are not independent.

## 11. Protection of the final test

Recordings 13, 14, 15, 16, 17, 18 and 24 are reserved. They are not in the list of recordings this
experiment knows. The code refuses to open a file with one of these names and has no option to allow it.

The block covers files opened by Python code in this script. It does not cover other programs.

Nothing in this experiment is a final-test result. The final test needs its own protocol, including one
fixed set of channels for all recordings.

## 12. Outputs

Everything is written to `results/chb06_channels/` and `models/chb06_channels/`, which no earlier
experiment uses.

| Output | Content |
|---|---|
| `protocol.json` | Settings. Every step stops if the code no longer matches them |
| `earlier_outputs.json` | SHA-256 of every earlier model and result, checked before selection, training and analysis, and again after training |
| `selection/<fold>/` | Channel ranking, selected channels, recordings with checksums, window counts, normalization |
| `models/.../seed_<s>/<fold>/channels_<n>/` | Model, settings, training curve |
| `results/.../seed_<s>/<fold>/channels_<n>/` | Score of every held-out window, metrics per recording |
| `metrics_by_recording.csv`, `metrics_by_fold.csv`, `metrics_by_seed.csv` | All metrics at each level |
| `summary.csv` | Mean and standard deviation over the seeds |
| `roc_auc_vs_22_channels.csv` | Difference from 22 channels per seed and fold, and the proposed criterion |
| `selected_channels.csv` | Channels and number of electrodes per fold |
| `reproduction_check.csv` | 22 channels, seed 42, next to the expanded-data experiment |

The seven CSV tables are written only when all 36 results exist and pass every check.

Each model is trained in its own process, and its folder appears only when complete. An interrupted
model is trained again from the start; finished ones are kept and never replaced.

## Not part of this experiment

- **Random Forest.** It remains the project's comparison baseline, but it is not in the approved design
  of this experiment. It can be added later on the same windows.
- **Other ways to choose channels,** such as random or fixed sets. Without them, the experiment can show
  that 5 or 4 channels are enough, but not that the ranking chose better ones than another method.
- **Statistical significance, other patients, clinical validation and real-time use.**

## Commands

```powershell
python scripts/run_channel_experiment.py dry-run    # synthetic signals only
python scripts/run_channel_experiment.py plan       # settings and checksums, no EEG
python scripts/run_channel_experiment.py select     # reads training EEG, trains nothing
python scripts/run_channel_experiment.py train      # trains 36 models; repeat to resume
python scripts/run_channel_experiment.py validate   # checks every result
python scripts/run_channel_experiment.py analyze    # writes the tables
```

Expected time for `train`, from earlier runs on the same computer: 10-14 hours. Temporary files need up
to 3.5 GB of disk.

## Changes to this protocol

None. Any later change is listed here with its date and reason.
