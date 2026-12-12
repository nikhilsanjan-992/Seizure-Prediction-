"""NeuroSelect Phase 7 Random Forest baseline on the Phase 6 folds.

Usage:
    python scripts/run_baseline.py [--overwrite]      (after run_experiment.py)

Same folds, channels, normalization, training windows, held-out windows,
threshold and metrics as the CNN-BiLSTM; only the classifier differs. Features
are mean, std, RMS and peak-to-peak per channel and window.

Writes results/chb06_detection/baseline_comparison.csv and, per fold,
baseline_predictions_<n>.csv.
"""

import argparse
import sys

import numpy as np

from run_experiment import PROJECT_ROOT, build_comparison, evaluate_fold

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config  # noqa: E402
import dataset as ds  # noqa: E402
import evaluate as ev  # noqa: E402
import inference as inf  # noqa: E402

N_ESTIMATORS = 200


def window_summary_features(X: np.ndarray) -> np.ndarray:
    """(windows, timesteps, channels) -> (windows, channels * 4)."""
    X = np.asarray(X, dtype=np.float64)
    return np.concatenate(
        [X.mean(axis=1), X.std(axis=1), np.sqrt(np.mean(X ** 2, axis=1)),
         np.ptp(X, axis=1)], axis=1,
    )


def main() -> int:
    from sklearn.ensemble import RandomForestClassifier

    parser = argparse.ArgumentParser(description="Random Forest baseline")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_path = config.EXPERIMENT_RESULTS_DIR / "baseline_comparison.csv"
    if out_path.is_file() and not args.overwrite:
        print(f"{out_path} already exists. Use --overwrite.")
        return 4

    folds = ds.build_evaluation_folds(ds.discover_dataset())
    results = {"22": {}, "5": {}, "4": {}}

    for fold in folds:
        for config_id in results:
            # Channels and statistics of the CNN-BiLSTM bundle of this fold.
            meta = inf.read_metadata(
                config.EXPERIMENT_MODEL_DIR / fold["name"], config_id
            )
            names, mean, std = meta["channels"], meta["mean"], meta["std"]
            X, y, _ = ds.collect_training_windows(
                fold["train"], names, mean, std
            )
            forest = RandomForestClassifier(
                n_estimators=N_ESTIMATORS, class_weight="balanced",
                random_state=ds.RANDOM_SEED, n_jobs=-1,
            ).fit(window_summary_features(X), y)
            del X

            def predict(raw):
                sfreq = float(raw.info["sfreq"])
                starts = ds.window_starts(raw.n_times, sfreq)
                reader = ds.RecordingReader(raw, names, mean, std)
                features = np.concatenate(
                    [window_summary_features(b) for b in reader.batches(starts)]
                )
                return starts / sfreq, forest.predict_proba(features)[:, 1]

            results[config_id][fold["name"]] = evaluate_fold(
                predict, fold, ev.DEFAULT_THRESHOLD,
                config.EXPERIMENT_RESULTS_DIR / fold["name"]
                / f"baseline_predictions_{config_id}.csv",
            )
            for name, m in results[config_id][fold["name"]].items():
                print(f"{fold['name']} {config_id:>2} ch {name}: "
                      f"cm={m['confusion_matrix']} "
                      f"seizures={m['seizures_detected']}/{m['seizures_total']} "
                      f"FA/h={m['false_alarms_per_hour']:.2f} "
                      f"AUC={m['roc_auc']} AP={m['average_precision']}",
                      flush=True)

    ev.save_comparison_csv(build_comparison(results, folds), out_path)
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
