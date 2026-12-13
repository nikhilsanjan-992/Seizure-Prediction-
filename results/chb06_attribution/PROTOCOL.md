# Attribution experiment: protocol

Planned and dry-run checked on 12 December 2026, before any training. Status on 13 December 2026:
**training and analysis completed** (36 runs, 72 models). The design and the rules below are unchanged
since planning. See [Outcome](#outcome-added-after-the-analysis) at the end.

**All results are development results.** The seven final test recordings have not been used, so there
are no final-test results.

**Question.** The CNN-BiLSTM improved when it was trained on 6-7 recordings instead of one. Was that
due to more varied recordings, more training windows, or more training steps?

The task is seizure detection on one subject (chb06), not early prediction.

## Conditions

Every combination of three factors, for each of the seeds 42, 43 and 44:

| Condition | Training recordings | Unique windows (seizure + background) | Steps | Passes over the windows |
|---|---|---:|---:|---:|
| C1 | 1 | 840 (14 + 826) | 1,050 | 10 |
| C2 | 1 | 840 (14 + 826) | 3,150 | 30 |
| C3 | 1 | 2,520 (42 + 2,478) | 1,050 | 3.3 |
| C4 | 1 | 2,520 (42 + 2,478) | 3,150 | 10 |
| C5 | 6-7 | 840 (14 + 826) | 1,050 | 10 |
| C6 | 6-7 | 840 (14 + 826) | 3,150 | 30 |
| C7 | 6-7 | 2,520 (42 + 2,478) | 1,050 | 3.3 |
| C8 | 6-7 | 2,520 (42 + 2,478) | 3,150 | 10 |

## Training sets and validation

| Training set | Trains on | Validates |
|---|---|---|
| `single_chb06_01` | 01 | 04, 03, 09, 05, 10, 06 |
| `single_chb06_04` | 04 | 01, 02, 07, 09, 05, 10, 06 |
| `multi_val_chb06_01` | 03, 04, 05, 06, 09, 10 | 01, 02, 07 |
| `multi_val_chb06_04` | 01, 02, 05, 06, 07, 09, 10 | 04, 03 |
| `multi_val_chb06_09` | 01, 02, 03, 04, 06, 07, 10 | 09, 05 |
| `multi_val_chb06_10` | 01, 02, 03, 04, 05, 07, 09 | 10, 06 |

- Only 01 and 04 can be single sources. They have 47 and 42 seizure windows; 09 has 17 and 10 has 13.
- Single-recording conditions give two complete prediction sets over the nine recordings. Fold 1 is
  scored by the 04 model and fold 2 by the 01 model. Set A uses 01 for fold 3 and 04 for fold 4; set B
  swaps them. Results are reported for both sets and averaged.
- The final test recordings (13-18 and 24) are blocked: opening one raises an error.

## Normalization

Each model uses the per-channel mean and standard deviation of all samples in **its own training
recordings**, and nothing else. The rule is the same in all eight conditions. Window count, steps and
seed do not affect the statistics, so there are six sets, saved in `normalization.json` and again in
every model's JSON file. The saved values are applied to that model's validation recordings.

## Sampling

- **Candidates.** Background: 10 s windows every 5 s that contain no annotated seizure. Seizure: 10 s
  windows every 1 s that are at least half seizure. Windows with less overlap are not used.
- **Without replacement.** No window appears twice in a training set.
- **Nested.** The 840 windows are drawn from the 2,520.
- **Equal shares.** Every training recording supplies the same number of windows: 420 or 140 each with
  six recordings, 360 or 120 each with seven.
- **New draw per seed.** Quotas stay the same. Seeds 42 and 43 share 13-16% of the windows in the
  multi-recording sets, but 87-94% in the single-recording sets, because one recording has few
  windows to spare.
- **Class balance.** Always 1 seizure window in 60, so the loss weights are the same everywhere:
  30.0 for seizure and 0.508 for background.

Background windows per recording:

| Training set | 2,520 windows | 840 windows |
|---|---|---|
| Single 01 or 04 | 2,478 | 826 |
| Fold 1 | 04: 405, 09: 406, 10: 407, others 420 | 04, 09: 135, 10: 136, others 140 |
| Fold 2 | 01: 345, 09: 346, 10: 347, others 360 | 01, 09: 115, 10: 116, others 120 |
| Fold 3 | 01: 345, 04: 346, 10: 347, others 360 | 01, 04: 115, 10: 116, others 120 |
| Fold 4 | 01, 04, 09: 346, others 360 | 01, 04: 115, 09: 116, others 120 |

Seizure windows per seizure. 01 has three seizures, 04 has two, 09 and 10 have one each:

| Training set | 2,520 windows | 840 windows |
|---|---|---|
| Single 01 | 01: 14, 14, 14 | 01: 5, 5, 4 |
| Single 04 | 04: 21, 21 | 04: 7, 7 |
| Fold 1 | 04: 8, 7; 09: 14; 10: 13 | 04: 3, 2; 09: 5; 10: 4 |
| Fold 2 | 01: 5, 5, 5; 09: 14; 10: 13 | 01: 2, 2, 1; 09: 5; 10: 4 |
| Fold 3 | 01: 5, 5, 5; 04: 7, 7; 10: 13 | 01: 2, 2, 1; 04: 3, 2; 10: 4 |
| Fold 4 | 01: 4, 5, 5; 04: 7, 7; 09: 14 | 01: 1, 2, 2; 04: 3, 2; 09: 4 |

The exact windows are in `training_windows/seed_<n>/<training set>.csv`.

## Training

- Batch size 8. Windows are shuffled, used once each, then shuffled again. Both window counts divide
  by 8, so every batch is full.
- Each run takes exactly 3,150 steps (25,200 windows shown). The model at step 1,050 (8,400 windows
  shown) is saved from that same run, which then continues.
- No validation data is seen during training. Both checkpoints are always scored and reported, and
  none is selected.
- Adam with a constant learning rate of 0.001, for every model.
- The architecture is unchanged (35,041 parameters). With the same seed, all conditions start from
  identical weights.
- The threshold is fixed at 0.5.

## Analysis

Reported for every condition, seed, fold and prediction set: confusion matrix, precision, recall,
specificity, F1, ROC-AUC, false alarms per hour, time in alarm and seizures detected. Definitions are
the ones used so far; ROC-AUC is averaged over recordings with seizures.

- **Main effect** of a factor: the average of its four matched high-minus-low differences.
- **Interactions:** how much one factor's effect changes with another, for each pair and for all three.
- **Contribution:** the C8 - C1 difference split among the factors, averaged over the six orders in
  which they can be raised. The three parts add up to the total.
- Each is given per seed and per fold, with mean and standard deviation across the three seeds.
- **Main metric:** mean ROC-AUC, because it does not depend on the threshold. False alarms per hour and
  time in alarm are read together with recall and seizures detected.
- **First check:** if C8 does not clearly exceed C1, the earlier gain was not reproduced, and that is
  the result.
- **Wording rule, fixed in advance:** a factor is called a clear contributor only if its main effect on
  ROC-AUC averages at least 0.05, and is positive in all three seeds and in at least three of four
  folds. Otherwise it is called inconclusive. The limit is a judgement, not a statistical test.

No statistical significance is claimed.

## Limitations

1. **Recording diversity also changes seizure diversity.** Single sets contain 2-3 seizures,
   multi-recording sets 4-6. Their effects cannot be separated here.
2. **It also changes the normalization statistics,** because each model uses only its own recordings.
   The diversity effect includes this.
3. One subject, seven seizures and three seeds. Each fold's ROC-AUC rests on one recording.
4. Folds share training recordings, and the same single-recording models score several folds, so folds
   are not independent.
5. The spread across seeds understates sampling variation for the single-recording sets, whose windows
   are nearly the same for every seed.
6. C1 and C8 resemble the two earlier experiments but use fewer windows and steps, so their scores
   will differ from them.

## Resources

Measured in the dry run on 12 December 2026, 8 GB computer:

| Item | Value |
|---|---|
| Peak private memory, with one gradient computed but no training | 1,353 MB |
| Peak RAM in use by that process | 1,149 MB |
| Required before each job starts | 1,500 MB of free RAM, 2,500 MB of RAM plus page file, 3 GB of disk |
| Temporary training file | up to 541 MB, removed after use |
| Training runs | 12 per seed, 36 in total, 113,400 steps |
| Expected time, at the speed of the previous training | 9-13 hours for three seeds |

Each training run is its own process. Its output is renamed into place only when complete, with
checksums; text files are compared without regard to line endings, so the checksums also hold on Linux
and macOS. An interrupted training run is repeated from step 0, so both checkpoints always come from
one run; finished runs are kept. Existing outputs are never replaced.

## Commands

```powershell
python scripts/run_attribution_experiment.py plan      # done
python scripts/run_attribution_experiment.py dry-run   # done
python scripts/run_attribution_experiment.py train     # done; repeat to resume
python scripts/run_attribution_experiment.py analyze   # done
```

## Outcome (added after the analysis)

Added on 13 December 2026. It applies the rules above without changing them. These are **development
results** on the nine development recordings (one subject, seven seizures), not final-test results.

Change in mean ROC-AUC over all folds, from `effects.csv`:

| Effect | Seed 42 | Seed 43 | Seed 44 | Mean | Folds with a gain | Result |
|---|---:|---:|---:|---:|---:|---|
| Total, C8 - C1 | +0.172 | +0.077 | -0.026 | +0.074 | 4 of 4 | not a gain in every seed |
| Recording diversity | +0.046 | +0.005 | -0.075 | -0.008 | 1 of 4 | inconclusive |
| Unique windows | +0.056 | +0.073 | +0.054 | +0.061 | 4 of 4 | clear contributor |
| Training steps | +0.029 | -0.040 | +0.012 | +0.000 | 2 of 4 | inconclusive |

- **First check: C8 did not clearly exceed C1.** The mean gain is positive, but seed 44 shows a loss.
  The earlier gain was not clearly reproduced.
- **Unique windows: clear contributor** under the wording rule. The same change also raised false
  alarms by 47.8 per hour and time in alarm by 29.6 percentage points, with 4.9 more of the seven
  seizures detected on average.
- **Recording diversity and training steps: inconclusive.**

C8 reached a mean ROC-AUC of 0.699 with 54.0 false alarms per hour. The complete tables are
`summary.csv`, `effects.csv`, `metrics_by_condition.csv` and `metrics_by_recording.csv`.
