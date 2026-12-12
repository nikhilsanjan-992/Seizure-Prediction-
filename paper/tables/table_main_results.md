# Table: Main Results — 22 vs 5 vs 4 Channels (CNN-BiLSTM)

> **Outdated draft.** This file was written before any experiment on real EEG and describes an
> earlier design. Since then, a seizure **detection** experiment has been run on CHB-MIT chb06.
> The project does not perform early seizure prediction. Where this file disagrees with
> [README.md](../../README.md) or [results/FINAL_STATUS.md](../../results/FINAL_STATUS.md), those are
> correct: in particular on the dataset, the results, the filter (Butterworth, no notch), the
> evaluation folds and the absence of a validation set.

Status: **no experiment has been run** (no dataset, no trained models, no electrode
selection). Every cell is therefore N/A. This table is intentionally empty of values; it is
provided so measured results can be inserted verbatim from the Phase 6 output files
(`results/metrics/comparison.csv`, re-validated by `scripts/validate_experiment.py`).

| Configuration | Channels | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 22 | 22 | N/A | N/A | N/A | N/A | N/A | N/A |
| 5 | 5 | N/A | N/A | N/A | N/A | N/A | N/A |
| 4 | 4 | N/A | N/A | N/A | N/A | N/A | N/A |

Metric definitions (threshold 0.5, test split):

- Accuracy = (TP + TN) / (TP + TN + FP + FN)
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- Specificity = TN / (TN + FP)
- F1 = 2 * Precision * Recall / (Precision + Recall)
- ROC-AUC = area under the receiver operating characteristic curve (requires recorded
  per-sample scores)

Zero denominators are reported as NA, never estimated.