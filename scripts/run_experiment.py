"""NeuroSelect Phase 6 experiment: seizure DETECTION with 22 / 5 / 4 channels.

Usage:
    python scripts/select_electrodes.py          (first)
    python scripts/run_experiment.py [--epochs 10] [--batch-size 8] [--overwrite]
    python scripts/run_experiment.py --summarize-only

--summarize-only rebuilds metrics.json, comparison.csv and the comparison plot
from the saved per-window predictions without training anything.

Protocol (fixed before any result was seen):
    * Leave-one-seizure-recording-out folds (dataset.build_evaluation_folds).
    * Channels and normalization are fitted on the fold's training recording.
    * No validation set, no early stopping, no threshold tuning: the epoch
      count and the 0.5 threshold are constants.
    * EVERY window of the held-out recording is scored, at its natural class
      balance. Seizure-free recordings are scored only for false alarms.
    * Per-window predictions are saved, so every metric can be recomputed.

Exit codes: 0 done, 1 no data, 2 invalid data, 3 selection missing,
4 results already exist.
"""

import argparse
import csv
import gc
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config  # noqa: E402
import dataset as ds  # noqa: E402
import eeg_pipeline as ep  # noqa: E402
import evaluate as ev  # noqa: E402
import inference as inf  # noqa: E402

EPOCHS = 10
BATCH_SIZE = 8
PREDICTION_COLUMNS = ["recording", "start_seconds", "label", "probability"]


def check_provenance(edf_files) -> dict:
    """Compare recordings with the checksums published by PhysioNet."""
    report = {}
    for path in edf_files:
        digest = inf.sha256_file(path)
        official = ds.PHYSIONET_SHA256.get(path.name)
        status = ("NOT_LISTED" if official is None
                  else "VERIFIED" if digest == official else "MISMATCH")
        report[path.name] = {"sha256": digest, "physionet": status}
        print(f"  {path.name}: {status}")
    return report


def score_recording(predict, path, seizures) -> tuple[list[dict], float]:
    """Predict and label every window of one recording."""
    raw = ep.load_edf(path)
    try:
        starts, probabilities = predict(raw)
        sfreq = float(raw.info["sfreq"])
        labels = ds.label_starts(
            np.round(starts * sfreq).astype(np.int64), sfreq,
            (seizures, [], []),
        )
        duration = raw.n_times / sfreq
    finally:
        raw.close()
    rows = [
        {"recording": path.name, "start_seconds": float(s), "label": int(y),
         "probability": float(p)}
        for s, y, p in zip(starts, labels, probabilities)
    ]
    return rows, duration


def summarize(rows, seizures, duration, threshold) -> dict:
    """Window metrics (excluded windows removed) and event metrics."""
    labels = np.array([r["label"] for r in rows])
    scores = np.array([r["probability"] for r in rows])
    starts = np.array([r["start_seconds"] for r in rows])
    keep = labels >= 0
    metrics = ev.compute_metrics(
        labels[keep], (scores[keep] >= threshold).astype(int), scores[keep],
        threshold,
    )
    events = inf.detect_events(starts, scores, threshold)
    metrics.update(ev.compute_event_metrics(events, seizures, duration))
    return metrics


def read_predictions(path) -> dict[str, list[dict]]:
    """Saved per-window predictions grouped by recording."""
    grouped: dict[str, list[dict]] = {}
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            grouped.setdefault(row["recording"], []).append({
                "start_seconds": float(row["start_seconds"]),
                "label": int(row["label"]),
                "probability": float(row["probability"]),
            })
    return grouped


def results_from_predictions(folds, prefix="predictions") -> dict:
    """Compute every metric from the saved predictions."""
    durations = {}
    for path in ds.discover_dataset():
        raw = ep.load_edf(path)
        durations[path.name] = ep.get_duration(raw)
        raw.close()
    return {
        config_id: {
            fold["name"]: {
                name: summarize(rows, fold["seizures"][name], durations[name],
                                ev.DEFAULT_THRESHOLD)
                for name, rows in read_predictions(
                    config.EXPERIMENT_RESULTS_DIR / fold["name"]
                    / f"{prefix}_{config_id}.csv"
                ).items()
            }
            for fold in folds
        }
        for config_id in ("22", "5", "4")
    }


def save_summary(results, folds) -> list[dict]:
    """Write metrics.json, comparison.csv and the comparison plot."""
    results_dir = config.EXPERIMENT_RESULTS_DIR
    rows = build_comparison(results, folds)
    ev.save_comparison_csv(rows, results_dir / "comparison.csv")
    ev.save_error_analysis(results, results_dir / "metrics.json")
    ev.plot_channel_comparison(
        [r for r in rows if r["scope"] == "pooled"],
        results_dir / "channel_comparison.png",
    )
    for row in rows:
        if row["scope"] == "pooled":
            print(f"  {row['configuration']:>2} ch: {row['confusion_matrix']} "
                  f"seizures {row['seizures_detected']}/{row['seizures_total']} "
                  f"FA/h {row['false_alarms_per_hour']:.2f} "
                  f"time in alarm {row['alarm_time_fraction']:.1%}")
    return rows


def evaluate_fold(predict, fold, threshold, out_path) -> dict:
    """Score all held-out recordings of a fold and persist the predictions."""
    all_rows, recordings = [], {}
    for path in [fold["test"], *fold["background_test"]]:
        seizures = fold["seizures"][path.name]
        rows, duration = score_recording(predict, path, seizures)
        all_rows += rows
        recordings[path.name] = summarize(rows, seizures, duration, threshold)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)
    return recordings


def build_comparison(results: dict, folds: list[dict]) -> list[dict]:
    """Per-fold rows plus one row pooling the held-out seizure recordings.

    Pooling adds up counts only. Scores of different models are not on a
    common scale, so pooled ranking metrics (ROC-AUC, AP) are left undefined.
    """
    rows = []
    for config_id, by_fold in results.items():
        held_out = []
        for fold in folds:
            for name, metrics in by_fold[fold["name"]].items():
                kind = ("held-out seizure recording"
                        if name == fold["test"].name else "background only")
                rows.append({"configuration": config_id,
                             "channels": int(config_id),
                             "scope": f"{fold['name']} | {name} | {kind}",
                             **metrics})
                if name == fold["test"].name:
                    held_out.append(metrics)

        total = {k: sum(m["confusion_matrix"][k] for m in held_out)
                 for k in ("tn", "fp", "fn", "tp")}
        y_true = np.repeat([0, 0, 1, 1], [total[k] for k in ("tn", "fp", "fn", "tp")])
        y_pred = np.repeat([0, 1, 0, 1], [total[k] for k in ("tn", "fp", "fn", "tp")])
        pooled = ev.compute_metrics(y_true, y_pred)
        hours = sum(m["hours"] for m in held_out)
        rows.append({
            "configuration": config_id, "channels": int(config_id),
            "scope": "pooled", **pooled,
            "seizures_detected": sum(m["seizures_detected"] for m in held_out),
            "seizures_total": sum(m["seizures_total"] for m in held_out),
            "false_alarms_per_hour":
                sum(m["false_alarms"] for m in held_out) / hours,
            "alarm_time_fraction":
                sum(m["alarm_seconds"] for m in held_out) / (hours * 3600),
        })
    return rows


def train_configuration(fold, channels, args, training_info):
    """Train one model and return the bundle path."""
    import tensorflow as tf
    import train as tr

    mean, std, _ = ds.compute_training_stats(fold["train"], channels)
    X, y, counts = ds.collect_training_windows(
        fold["train"], channels, mean, std
    )
    ds.validate_model_inputs(X, y, len(channels), X.shape[1])
    print(f"  training windows: {X.shape}, seizure={counts['seizure']}, "
          f"background={counts['background']}, "
          f"class weights={tr.compute_class_weights(y)}")

    model, history = tr.train_cnn_bilstm(
        X, y, None, None, num_channels=len(channels), timesteps=X.shape[1],
        epochs=args.epochs, batch_size=args.batch_size,
    )
    info = {**training_info, "windows": counts,
            "class_weights": tr.compute_class_weights(y)}
    path = inf.save_bundle(
        model, config.EXPERIMENT_MODEL_DIR / fold["name"], channels, mean,
        std, counts["sfreq"], ev.DEFAULT_THRESHOLD, info,
    )
    curve = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    del X, y, model, history
    tf.keras.backend.clear_session()
    gc.collect()
    return path, curve


def main() -> int:
    parser = argparse.ArgumentParser(description="NeuroSelect detection experiment")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing results of this experiment")
    parser.add_argument("--summarize-only", action="store_true",
                        help="rebuild the summary from saved predictions")
    args = parser.parse_args()

    if args.summarize_only:
        folds = ds.build_evaluation_folds(ds.discover_dataset())
        save_summary(results_from_predictions(folds), folds)
        return 0

    results_dir = config.EXPERIMENT_RESULTS_DIR
    if (results_dir / "comparison.csv").is_file() and not args.overwrite:
        print(f"Results already exist in {results_dir}. Use --overwrite.")
        return 4

    edf_files = ds.discover_dataset()
    if not edf_files:
        print(f"NO REAL EDF DATASET FOUND under {config.RAW_DATA_DIR}")
        return 1

    print("DATA PROVENANCE (SHA-256 vs PhysioNet CHB-MIT 1.0.0)")
    provenance = check_provenance(edf_files)
    if any(p["physionet"] == "MISMATCH" for p in provenance.values()):
        print("BLOCKED: a recording differs from the published CHB-MIT file.")
        return 2

    channels22 = ds.common_channels_across(edf_files)
    if len(channels22) != 22:
        print(f"Expected 22 bipolar derivations, found {len(channels22)}.")
        return 2
    folds = ds.build_evaluation_folds(edf_files)

    montages = {}
    for fold in folds:
        selection = ds.load_selected_channels(
            results_dir / fold["name"] / "selected_channels.json",
            training_files=fold["train"],
        )
        if selection is None:
            print(f"BLOCKED: no valid channel selection for {fold['name']}. "
                  "Run scripts/select_electrodes.py first.")
            return 3
        montages[fold["name"]] = {
            "22": channels22, "5": selection["top_5"], "4": selection["top_4"],
        }

    started = datetime.now(timezone.utc)
    results = {"22": {}, "5": {}, "4": {}}
    for fold in folds:
        fold_dir = results_dir / fold["name"]
        for config_id, channels in montages[fold["name"]].items():
            print(f"\n=== {fold['name']} | {config_id} channels: {channels}",
                  flush=True)
            clock = time.perf_counter()
            path, curve = train_configuration(fold, channels, args, {
                "recordings": [f.name for f in fold["train"]],
                "held_out": [fold["test"].name]
                + [f.name for f in fold["background_test"]],
                "epochs": args.epochs, "batch_size": args.batch_size,
                "seed": ds.RANDOM_SEED,
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            ev.plot_training_curve(
                curve, fold_dir / f"training_curve_{config_id}.png",
                title=f"{config_id} channels, trained on "
                      f"{fold['train'][0].stem}" + ("+" if len(fold["train"]) > 1 else ""),
            )

            # Evaluate the bundle exactly as the backend will load it.
            model, meta = inf.load_bundle(path.parent, config_id)
            recordings = evaluate_fold(
                lambda raw: inf.predict_recording(
                    model, raw, meta["channels"], meta["mean"], meta["std"],
                    meta["preprocessing"]["sfreq_hz"],
                ),
                fold, meta["threshold"],
                fold_dir / f"predictions_{config_id}.csv",
            )
            results[config_id][fold["name"]] = recordings
            ev.plot_confusion_matrix(
                recordings[fold["test"].name],
                f"{config_id} channels - held-out {fold['test'].stem}",
                fold_dir / f"confusion_matrix_{config_id}.png",
            )
            for name, m in recordings.items():
                print(f"  {name}: cm={m['confusion_matrix']} "
                      f"seizures={m['seizures_detected']}/{m['seizures_total']} "
                      f"FA/h={m['false_alarms_per_hour']:.2f} "
                      f"AUC={m['roc_auc']} AP={m['average_precision']}")
            print(f"  elapsed {time.perf_counter() - clock:.0f} s", flush=True)

    print("\nPOOLED HELD-OUT SEIZURE RECORDINGS")
    save_summary(results, folds)
    inf.set_deployed_fold(folds[0]["name"])

    import tensorflow as tf
    ds.save_experiment_config({
        "task": "seizure detection (ictal vs background windows); "
                "NOT early seizure prediction",
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "data": provenance,
        "folds": [{
            "name": f["name"],
            "train": [p.name for p in f["train"]],
            "test": f["test"].name,
            "background_test": [p.name for p in f["background_test"]],
            "montages": montages[f["name"]],
        } for f in folds],
        "seizures": {k: list(map(list, v)) for k, v in folds[0]["seizures"].items()},
        "deployed_fold": folds[0]["name"],
        "validation_set": None,
        "preprocessing": ds.preprocessing_config(256.0),
        "training": {
            "epochs": args.epochs, "batch_size": args.batch_size,
            "optimizer": "Adam(1e-3)", "loss": "binary_crossentropy",
            "class_weights": "balanced, training labels, passed to fit()",
            "shuffle": "every epoch", "seed": ds.RANDOM_SEED,
            "seizure_stride_seconds": ds.TRAIN_SEIZURE_STRIDE_SECONDS,
            "max_windows_per_recording": ds.MAX_WINDOWS_PER_FILE,
        },
        "threshold": ev.DEFAULT_THRESHOLD,
        "labels": "CHB-MIT summary seizure intervals; unannotated periods "
                  "used as background are weak labels",
        "generalization": "one subject; no subject-independent claim",
        "software": {"python": platform.python_version(),
                     "tensorflow": tf.__version__, "numpy": np.__version__},
    })
    print(f"\nRESULTS RECORDED in {results_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
