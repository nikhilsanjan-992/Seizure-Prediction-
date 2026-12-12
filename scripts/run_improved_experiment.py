"""NeuroSelect improved experiment: more chb06 recordings (seizure DETECTION).

Usage:
    python scripts/run_improved_experiment.py check
    python scripts/run_improved_experiment.py more-data

check       verifies checksums, channels, sampling rate and annotations of the
            development recordings, and only the checksums of the final test
            recordings.
more-data   the ORIGINAL CNN-BiLSTM (same architecture, class weights, epochs,
            batch size, seed and 0.5 threshold), trained on the larger
            development set with 22 channels. It shows what data alone changes.
            Finished folds are skipped, so an interrupted run can be resumed.

The same validation recordings are also scored by the original experiment's
22-channel models (only those not trained on the recording) and by a Random
Forest trained on the same windows as the CNN-BiLSTM.

Final test recordings (dataset.FINAL_TEST_RECORDINGS) are never opened here.

Writes results/chb06_improved/more_data/ and models/chb06_improved/more_data/.
"""

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

from run_baseline import N_ESTIMATORS, window_summary_features
from run_experiment import (
    BATCH_SIZE, EPOCHS, PREDICTION_COLUMNS, PROJECT_ROOT, score_recording,
    summarize,
)

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config  # noqa: E402
import dataset as ds  # noqa: E402
import eeg_pipeline as ep  # noqa: E402
import evaluate as ev  # noqa: E402
import inference as inf  # noqa: E402

CHANNELS = ds.EXPECTED_BIPOLAR_CHANNELS
WINDOWS_PER_RECORDING = 500
RESULTS = config.IMPROVED_RESULTS_DIR / "more_data"
MODELS = config.IMPROVED_MODEL_DIR / "more_data"


def check() -> int:
    """Validate the files. Test recordings are only hashed, never read."""
    problems = 0
    present = {Path(p).name: Path(p) for p in ep.discover_edf_files()}
    development = [n for f in ds.DEVELOPMENT_FOLDS.values() for n in f]

    for name in sorted([*development, *ds.FINAL_TEST_RECORDINGS]):
        role = "development" if name in development else "final test"
        path = present.get(name)
        if path is None:
            problems += 1
            print(f"  {name}: MISSING ({role})")
            continue
        ok = inf.sha256_file(path) == ds.PHYSIONET_SHA256[name]
        line = f"  {name}: checksum {'OK' if ok else 'WRONG'}, {role}"
        if role == "development":
            raw = ep.load_edf(path)
            usable = set(CHANNELS) <= set(ds._channel_map(raw))
            rate = float(raw.info["sfreq"])
            seizures = ds._get_intervals(raw, path)[0]
            line += (f", {raw.n_times / rate / 3600:.2f} h, {rate:g} Hz, "
                     f"22 channels {'OK' if usable else 'MISSING'}, "
                     f"{len(seizures)} seizure(s)")
            ok = ok and usable and rate == 256.0
            raw.close()
        problems += not ok
        print(line, flush=True)
    print(f"{problems} problem(s)")
    return 0 if problems == 0 else 2


def write_training_windows(files, mean, std, path):
    """Training windows of all recordings in one on-disk array."""
    X_out, labels, recordings, row = None, [], [], 0
    for file in files:
        X, y, counts = ds.collect_training_windows(
            [file], CHANNELS, mean, std, max_windows=WINDOWS_PER_RECORDING
        )
        if not np.isfinite(X).all():
            raise ValueError(f"{file.name} contains NaN or infinite values.")
        if X_out is None:
            X_out = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.float32,
                shape=(WINDOWS_PER_RECORDING * len(files), *X.shape[1:]),
            )
        X_out[row:row + len(X)] = X
        row += len(X)
        labels.append(y)
        recordings += counts["recordings"]
    X_out.flush()
    return X_out[:row], np.concatenate(labels), recordings


def score(predict, path) -> tuple[list[dict], dict]:
    seizures = ds.recording_seizures(path)
    rows, duration = score_recording(predict, path, seizures)
    return rows, summarize(rows, seizures, duration, ev.DEFAULT_THRESHOLD)


def cnn_predictor(bundle_dir):
    model, meta = inf.load_bundle(bundle_dir, "22")
    return lambda raw: inf.predict_recording(
        model, raw, meta["channels"], meta["mean"], meta["std"],
        meta["preprocessing"]["sfreq_hz"],
    )


def forest_predictor(X, y, mean, std):
    from sklearn.ensemble import RandomForestClassifier

    features = np.concatenate([
        window_summary_features(X[i:i + 64]) for i in range(0, len(X), 64)
    ])
    forest = RandomForestClassifier(
        n_estimators=N_ESTIMATORS, class_weight="balanced",
        random_state=ds.RANDOM_SEED, n_jobs=-1,
    ).fit(features, y)

    def predict(raw):
        sfreq = float(raw.info["sfreq"])
        starts = ds.window_starts(raw.n_times, sfreq)
        reader = ds.RecordingReader(raw, CHANNELS, mean, std)
        test = np.concatenate(
            [window_summary_features(b) for b in reader.batches(starts)]
        )
        return starts / sfreq, forest.predict_proba(test)[:, 1]

    return predict


def run_fold(fold, work_dir) -> None:
    import train as tr

    out = RESULTS / fold["name"]
    if (out / "metrics.json").is_file():
        print(f"{fold['name']}: already done, skipped")
        return

    clock = time.perf_counter()
    print(f"\n=== {fold['name']} | train {[f.name for f in fold['train']]}",
          flush=True)
    mean, std, _ = ds.compute_training_stats(fold["train"], CHANNELS)
    windows_path = Path(work_dir) / f"{fold['name']}.npy"
    X, y, recordings = write_training_windows(
        fold["train"], mean, std, windows_path
    )
    weights = tr.compute_class_weights(y)
    print(f"  windows {X.shape}, seizure {int(y.sum())}, weights {weights}",
          flush=True)

    predictors = {"random_forest": forest_predictor(X, y, mean, std)}
    model, history = tr.train_cnn_bilstm(
        X, y, None, None, num_channels=len(CHANNELS), timesteps=X.shape[1],
        epochs=EPOCHS, batch_size=BATCH_SIZE,
    )
    inf.save_bundle(
        model, MODELS / fold["name"], CHANNELS, mean, std, 256.0,
        ev.DEFAULT_THRESHOLD, {
            "recordings": [f.name for f in fold["train"]],
            "held_out": [f.name for f in fold["validation"]],
            "epochs": EPOCHS, "batch_size": BATCH_SIZE, "seed": ds.RANDOM_SEED,
            "windows": recordings, "class_weights": weights,
        },
    )
    predictors["cnn_more_data"] = cnn_predictor(MODELS / fold["name"])

    # Original models, each only on recordings it was not trained on.
    for original in sorted(config.EXPERIMENT_MODEL_DIR.glob("test_*")):
        trained_on = inf.read_metadata(original, "22")["training"]["recordings"]
        if fold["validation"][0].name not in trained_on:
            predictors[f"cnn_original_{Path(trained_on[0]).stem}"] = (
                cnn_predictor(original)
            )

    out.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for name, predict in predictors.items():
        all_rows, metrics[name] = [], {}
        for path in fold["validation"]:
            rows, metrics[name][path.name] = score(predict, path)
            all_rows += rows
            m = metrics[name][path.name]
            print(f"  {name:<22} {path.name}: {m['confusion_matrix']} "
                  f"seizures {m['seizures_detected']}/{m['seizures_total']} "
                  f"FA/h {m['false_alarms_per_hour']:.2f} "
                  f"alarm {m['alarm_time_fraction']:.1%} "
                  f"AUC {m['roc_auc']}", flush=True)
        with open(out / f"predictions_{name}.csv", "w", newline="",
                  encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=PREDICTION_COLUMNS)
            writer.writeheader()
            writer.writerows(all_rows)

    curve = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    (out / "history.json").write_text(json.dumps(curve, indent=2), "utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), "utf-8")

    import tensorflow as tf
    del X, predictors, model
    tf.keras.backend.clear_session()
    gc.collect()
    try:
        windows_path.unlink()
    except OSError:
        print(f"  could not remove the temporary file {windows_path}")
    print(f"  elapsed {(time.perf_counter() - clock) / 60:.1f} min", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["check", "more-data"])
    parser.add_argument("--work-dir", default=None,
                        help="folder for temporary training windows (~0.8 GB)")
    args = parser.parse_args()

    if args.step == "check":
        return check()

    import tempfile
    work_dir = args.work_dir or tempfile.mkdtemp(prefix="neuroselect_")
    for fold in ds.development_folds():
        run_fold(fold, work_dir)
    print("MORE-DATA STEP DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
