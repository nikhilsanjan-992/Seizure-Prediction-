"""NeuroSelect channel experiment: 22 vs 5 vs 4 channels on the expanded data.

Seizure DETECTION on one subject (chb06), not early prediction. The design is
fixed in results/chb06_channels/PROTOCOL.md.

Usage:
    python scripts/run_channel_experiment.py dry-run   # synthetic signals only
    python scripts/run_channel_experiment.py plan      # settings and checksums, no EEG
    python scripts/run_channel_experiment.py select    # reads training EEG, no training
    python scripts/run_channel_experiment.py train     # long; resumable
    python scripts/run_channel_experiment.py validate  # checks every saved result
    python scripts/run_channel_experiment.py analyze   # validate, then write the tables

A job is one model: one seed, one fold and one channel count, 36 in total. Each
job runs in its own process and appears on disk only when complete. Finished
jobs are skipped, so an interrupted run is resumed by repeating the command.

The three channel counts of a fold are trained on the same windows and scored
on the same held-out windows. Only the recordings needed for the current step
can be opened; final test recordings are always refused.
"""

import argparse
import contextlib
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

import numpy as np

import run_attribution_experiment as ae
import run_improved_experiment as ie
from run_experiment import (
    BATCH_SIZE, EPOCHS, PREDICTION_COLUMNS, PROJECT_ROOT, read_predictions,
    summarize,
)
from validate_experiment import same_metrics

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import dataset as ds  # noqa: E402
import eeg_pipeline as ep  # noqa: E402
import electrode_selection as es  # noqa: E402
import evaluate as ev  # noqa: E402
import inference as inf  # noqa: E402

NAME = "chb06_channels"
CHANNELS = ds.EXPECTED_BIPOLAR_CHANNELS
CHANNEL_COUNTS = (22, 5, 4)
SEEDS = (42, 43, 44)
FOLDS = tuple(ds.DEVELOPMENT_FOLDS)
DEVELOPMENT = tuple(sorted(n for f in ds.DEVELOPMENT_FOLDS.values() for n in f))
SFREQ = 256.0
LEARNING_RATE = 1e-3
MARGIN = 0.05   # provisional, subject to supervisor approval
METRICS = (
    "roc_auc", "accuracy", "precision", "recall", "specificity", "f1",
    "false_alarms_per_hour", "alarm_time_fraction", "seizures_detected",
)


@dataclass(frozen=True)
class Experiment:
    """Where the experiment reads and writes. The dry run uses its own root."""
    root: Path
    recordings: dict = field(default_factory=dict)   # development name: path
    checksums: dict = field(default_factory=dict)

    @property
    def results(self):
        return self.root / "results" / NAME

    @property
    def models(self):
        return self.root / "models" / NAME

    @property
    def reference(self):
        """Expanded-data results: they define the held-out windows."""
        return self.root / "results" / "chb06_improved" / "more_data"


def real_experiment() -> Experiment:
    present = {Path(p).name: Path(p) for p in ep.discover_edf_files()}
    return Experiment(
        PROJECT_ROOT, {n: present[n] for n in DEVELOPMENT if n in present},
        ds.PHYSIONET_SHA256)


# ---------------------------------------------------------------------------
# Recording guard
# ---------------------------------------------------------------------------
_allowed = None      # None: guard off. Otherwise the only recordings to open.
_opened = set()      # every recording opened while the guard was on
_installed = False


def _key(path) -> str:
    return os.path.normcase(os.path.abspath(path))


def _recording_name(path) -> str:
    return Path(path).name.lower().removesuffix(".gz")


def guard_recordings(event, args):
    """Audit hook: refuse every recording that the current step may not read."""
    if event != "open" or _allowed is None \
            or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = os.fsdecode(args[0])
    name = _recording_name(path)
    if name.endswith(".edf"):
        if name in ds.FINAL_TEST_RECORDINGS:
            raise PermissionError(f"{name} is reserved for the final test.")
        if _key(path) not in _allowed:
            raise PermissionError(f"{name} may not be read in this step.")
        _opened.add(_key(path))


@contextlib.contextmanager
def only_recordings(paths=()):
    """Within this block, no other EDF file can be opened by Python code."""
    global _allowed, _installed
    paths = list(paths)
    for path in paths:
        if _recording_name(path) in ds.FINAL_TEST_RECORDINGS:
            raise PermissionError(f"{path} is reserved for the final test.")
    if not _installed:
        sys.addaudithook(guard_recordings)
        _installed = True
    before, _allowed = _allowed, frozenset(map(_key, paths))
    try:
        yield
    finally:
        _allowed = before


# ---------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------
def fold_split(fold: str) -> tuple[list[str], list[str]]:
    """Training and held-out recordings, as in the expanded-data experiment."""
    held_out = list(ds.DEVELOPMENT_FOLDS[fold])
    return [n for n in DEVELOPMENT if n not in held_out], held_out


def jobs(seeds=SEEDS) -> list[tuple[int, str, int]]:
    return [(s, f, n) for s in seeds for f in FOLDS for n in CHANNEL_COUNTS]


def job_folder(root: Path, job) -> Path:
    seed, fold, count = job
    if seed not in SEEDS or fold not in FOLDS or count not in CHANNEL_COUNTS:
        raise ValueError(f"{job} is not part of the experiment.")
    return root / f"seed_{seed}" / fold / f"channels_{count:02d}"


def protocol() -> dict:
    return {
        "task": "seizure detection (not early prediction)",
        "channel_counts": list(CHANNEL_COUNTS),
        "seeds": list(SEEDS),
        "folds": {f: dict(zip(("train", "held_out"), fold_split(f)))
                  for f in FOLDS},
        "channel_selection": es.METHOD_DESCRIPTION,
        "selection_windows": "exactly the fold's training windows",
        "training_windows_per_recording": ie.WINDOWS_PER_RECORDING,
        "training_window_sampling_seed": ds.RANDOM_SEED,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "optimizer": f"Adam, constant learning rate {LEARNING_RATE}",
        "class_weights": "balanced, from the fold's training labels",
        "threshold": ev.DEFAULT_THRESHOLD,
        "channels": list(CHANNELS),
        "preprocessing": ds.preprocessing_config(SFREQ),
        "primary_metric": "mean ROC-AUC over the recordings with seizures",
        "maintenance_margin": MARGIN,
        "maintenance_margin_status": "provisional, subject to supervisor approval",
    }


# ---------------------------------------------------------------------------
# Plan and protection of earlier outputs
# ---------------------------------------------------------------------------
def earlier_outputs(exp) -> dict[str, str]:
    """Checksums of every file of the earlier experiments (documents excluded)."""
    return {
        p.relative_to(exp.root).as_posix(): inf.sha256_file(p)
        for root in (exp.root / "models", exp.root / "results")
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix != ".md" and NAME not in p.parts
    }


def verify_earlier_outputs(exp) -> int:
    """Raise if any file recorded by plan is missing or changed."""
    listed = json.loads((exp.results / "earlier_outputs.json").read_text("utf-8"))
    changed = [n for n, digest in listed.items() if not (exp.root / n).is_file()
               or not ae.matches_checksum(exp.root / n, digest)]
    if changed:
        raise RuntimeError(f"Earlier outputs missing or changed: {changed[:5]}")
    return len(listed)


def plan(exp) -> None:
    """Write the settings and the checksums of earlier outputs. Reads no EEG."""
    ae.write_once(exp.results / "protocol.json", json.dumps(protocol(), indent=2))
    path = exp.results / "earlier_outputs.json"
    if not path.is_file():
        ae.write_once(path, json.dumps(earlier_outputs(exp), indent=2))
    print(f"  {verify_earlier_outputs(exp)} earlier outputs recorded and unchanged")


def check_plan(exp) -> None:
    path = exp.results / "protocol.json"
    if not path.is_file():
        raise RuntimeError("Run the plan step first.")
    if json.loads(path.read_text("utf-8")) != json.loads(json.dumps(protocol())):
        raise RuntimeError("The code no longer matches protocol.json.")
    verify_earlier_outputs(exp)


# ---------------------------------------------------------------------------
# Training windows and channel selection
# ---------------------------------------------------------------------------
def recording_paths(exp, names) -> list[Path]:
    missing = [n for n in names if n not in exp.recordings]
    if missing:
        raise FileNotFoundError(f"Missing development recordings: {missing}")
    return [exp.recordings[n] for n in names]


def verify_recordings(exp, names) -> dict[str, str]:
    """SHA-256 of each recording, after comparing it with the official one."""
    found = {p.name: inf.sha256_file(p) for p in recording_paths(exp, names)}
    wrong = [n for n, digest in found.items() if digest != exp.checksums.get(n)]
    if wrong:
        raise RuntimeError(f"Recordings differ from the official files: {wrong}")
    return found


def windows_digest(X, y) -> str:
    digest = hashlib.sha256(json.dumps([X.shape, np.asarray(y).tolist()]).encode())
    for i in range(0, len(X), 64):
        digest.update(np.ascontiguousarray(X[i:i + 64]).tobytes())
    return digest.hexdigest()


def build_windows(exp, fold: str, work_dir) -> dict:
    """Write the fold's 22-channel training windows; read training EEG only."""
    train, _ = fold_split(fold)
    files = recording_paths(exp, train)
    with only_recordings(files):
        checksums = verify_recordings(exp, train)
        mean, std, _ = ds.compute_training_stats(files, CHANNELS)
        X, y, counts = ie.write_training_windows(
            files, mean, std, Path(work_dir) / f"{fold}.npy")
    np.save(Path(work_dir) / f"{fold}_labels.npy", y)
    return {
        "fold": fold, "recordings": checksums, "windows": counts,
        "mean": mean.tolist(), "std": std.tolist(),
        "windows_sha256": windows_digest(X, y),
    }


def open_windows(work_dir, fold: str):
    """The stored windows, opened read-only."""
    y = np.load(Path(work_dir) / f"{fold}_labels.npy")
    return np.load(Path(work_dir) / f"{fold}.npy", mmap_mode="r")[:len(y)], y


def fold_windows(exp, fold: str, work_dir):
    """The windows used for channel selection, rebuilt if they are gone."""
    expected = fold_record(exp, fold)["windows_sha256"]
    try:
        X, y = open_windows(work_dir, fold)
        if windows_digest(X, y) == expected:
            return X, y
        del X
    except (OSError, ValueError):
        pass
    print(f"  rebuilding the training windows of {fold}", flush=True)
    if build_windows(exp, fold, work_dir)["windows_sha256"] != expected:
        raise RuntimeError(f"{fold}: training windows differ from the selection's.")
    return open_windows(work_dir, fold)


def check_training_data(exp, record: dict) -> None:
    """The fold must repeat the training data of the expanded-data experiment."""
    folder = exp.root / "models" / "chb06_improved" / "more_data" / record["fold"]
    earlier = inf.read_metadata(folder, str(len(CHANNELS)))
    if earlier["channels"] != CHANNELS \
            or earlier["training"]["recordings"] != list(record["recordings"]) \
            or earlier["training"]["windows"] != record["windows"] \
            or not np.allclose(earlier["mean"], record["mean"], rtol=1e-9, atol=0) \
            or not np.allclose(earlier["std"], record["std"], rtol=1e-9, atol=0):
        raise RuntimeError(f"{record['fold']}: training data differ from the "
                           "expanded-data experiment.")


def selection_folder(exp, fold: str) -> Path:
    return exp.results / "selection" / fold


def rank_fold(X, y) -> tuple[list, list, dict]:
    """The established ranking, applied to exactly the training windows."""
    features = np.stack(
        [es.calculate_channel_features(window.T, SFREQ)[1] for window in X])
    importance, info = es.compute_channel_importance(features, y, CHANNELS)
    if info["degenerate"]:
        raise ValueError("The channel ranking is degenerate.")
    ranked = es.rank_channels(importance)
    return ranked, es.select_top_channels(ranked, 5), info


def select_fold(exp, fold: str, work_dir) -> None:
    """Rank the channels of one fold on its training recordings."""
    train, held_out = fold_split(fold)
    record = {**build_windows(exp, fold, work_dir), "held_out": held_out}
    check_training_data(exp, record)
    with only_recordings():           # no recording can be opened from here on
        X, y = open_windows(work_dir, fold)
        ranked, top5, info = rank_fold(X, y)
        stage = ae.staging_folder(exp.results, ("selection", fold))
        es.save_selection_results(
            ranked, top5, top5[:4], es.METHOD_DESCRIPTION, out_dir=stage, extra={
                "random_seed": ds.RANDOM_SEED,
                "selection_scope": ds.SELECTION_SCOPE,
                "training_recording_names": train,
                "unannotated_as_background": ds.USE_UNANNOTATED_AS_BACKGROUND,
                "polarity_duplicates_skipped": "P7-T7 / T7-P7", **info,
            })
        (stage / "training_data.json").write_text(
            json.dumps(record, indent=2), "utf-8")
        ae.commit(stage, selection_folder(exp, fold), {"fold": fold})
    print(f"  {fold}: {top5}", flush=True)


def select(exp, work_dir) -> None:
    check_plan(exp)
    for fold in FOLDS:
        if ae.is_complete(selection_folder(exp, fold)):
            print(f"  {fold}: already selected, skipped")
        else:
            select_fold(exp, fold, work_dir)


def fold_record(exp, fold: str) -> dict:
    """Training data of a fold, checked against the design."""
    folder = selection_folder(exp, fold)
    if not ae.is_complete(folder):
        raise RuntimeError(f"No channel selection for {fold}. Run select first.")
    record = json.loads((folder / "training_data.json").read_text("utf-8"))
    if (record["fold"], list(record["recordings"]), record["held_out"]) \
            != (fold, *fold_split(fold)):
        raise RuntimeError(f"{fold}: the selection used other recordings.")
    return record


def fold_channels(exp, fold: str, count: int) -> list[str]:
    """Input channels of a model. Reduced sets come from this fold only."""
    if count not in CHANNEL_COUNTS:
        raise ValueError(f"{count} channels are not part of the experiment.")
    if count == len(CHANNELS):
        return list(CHANNELS)
    fold_record(exp, fold)
    selection = ds.load_selected_channels(
        selection_folder(exp, fold) / "selected_channels.json",
        training_files=fold_split(fold)[0])
    if selection is None:
        raise RuntimeError(f"{fold}: invalid channel selection.")
    channels = selection[f"top_{count}"]
    if not set(channels) <= set(CHANNELS) or len(set(channels)) != count:
        raise RuntimeError(f"{fold}: invalid channels {channels}.")
    return channels


# ---------------------------------------------------------------------------
# Held-out windows
# ---------------------------------------------------------------------------
def reference_fold(exp, fold: str) -> tuple[dict, dict]:
    """Held-out windows and recording facts of the expanded-data experiment."""
    folder = exp.reference / fold
    windows = read_predictions(folder / "predictions_cnn_more_data.csv")
    facts = json.loads((folder / "metrics.json").read_text("utf-8"))["cnn_more_data"]
    if list(windows) != fold_split(fold)[1]:
        raise RuntimeError(f"{fold}: unexpected reference recordings.")
    return windows, facts


def window_ids(rows) -> list[tuple[float, int]]:
    return [(r["start_seconds"], r["label"]) for r in rows]


def check_windows(exp, fold: str, predictions: dict) -> None:
    """Every model must score exactly the reference windows, in order."""
    reference, _ = reference_fold(exp, fold)
    if {n: window_ids(r) for n, r in predictions.items()} \
            != {n: window_ids(r) for n, r in reference.items()} \
            or list(predictions) != list(reference):
        raise RuntimeError(f"{fold}: held-out windows differ from the reference.")


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
def training_info(exp, job) -> dict:
    """Everything that defines a model; saved with it and checked later."""
    seed, fold, count = job
    record = fold_record(exp, fold)
    positive = sum(w["seizure_windows"] for w in record["windows"])
    total = positive + sum(w["background_windows"] for w in record["windows"])
    return {
        "experiment": NAME, "seed": seed, "fold": fold, "channel_count": count,
        "recordings": list(record["recordings"]),
        "recording_sha256": record["recordings"],
        "held_out": record["held_out"],
        "windows": record["windows"], "windows_sha256": record["windows_sha256"],
        "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "class_weights": {"0": total / (2 * (total - positive)),
                          "1": total / (2 * positive)},
    }


def fit_model(X, y, seed: int):
    """The expanded-data training, with a chosen seed."""
    import train as tr

    model, history = tr.train_cnn_bilstm(
        X, y, None, None, num_channels=X.shape[2], timesteps=X.shape[1],
        epochs=EPOCHS, batch_size=BATCH_SIZE, seed=seed)
    return model, {k: [float(v) for v in vals]
                   for k, vals in history.history.items()}


def subset_file(work_dir, job) -> Path:
    """Temporary training windows of a 5- or 4-channel job."""
    return Path(work_dir) / ("_".join(map(str, job)) + ".npy")


def train_job(exp, job, stage: Path, work_dir, fit=fit_model) -> None:
    """Train on the fold's stored windows. No recording is needed or allowed."""
    import tensorflow as tf
    import train as tr

    seed, fold, count = job
    info, channels = training_info(exp, job), fold_channels(exp, fold, count)
    record = fold_record(exp, fold)
    index = [CHANNELS.index(c) for c in channels]
    X, y = fold_windows(exp, fold, work_dir)
    weights = tr.compute_class_weights(y)
    if not np.allclose([weights[0], weights[1]], list(info["class_weights"].values())):
        raise RuntimeError(f"{job}: unexpected class weights {weights}.")

    if count < len(CHANNELS):      # same windows, fewer columns
        part = np.lib.format.open_memmap(
            subset_file(work_dir, job), mode="w+", dtype=X.dtype, shape=(*X.shape[:2], count))
        for i in range(0, len(X), 64):
            part[i:i + 64] = X[i:i + 64][:, :, index]
        part.flush()
        X = part
        del part

    with only_recordings():
        model, history = fit(X, y, seed)
    inf.save_bundle(
        model, stage, channels, np.array(record["mean"])[index],
        np.array(record["std"])[index], SFREQ, ev.DEFAULT_THRESHOLD, {
            **info, "software": {
                "python": platform.python_version(), "numpy": np.__version__,
                "tensorflow": tf.__version__}})
    (stage / "history.json").write_text(json.dumps(history, indent=2), "utf-8")


def score_job(exp, job, models: Path, stage: Path) -> None:
    """Score every held-out window with the saved model."""
    _, fold, count = job
    model, meta = inf.load_bundle(models, str(count))
    _, held_out = fold_split(fold)
    files = recording_paths(exp, held_out)

    def predict(raw):
        return inf.predict_recording(
            model, raw, meta["channels"], meta["mean"], meta["std"],
            meta["preprocessing"]["sfreq_hz"])

    predictions, metrics = {}, {}
    with only_recordings(files):
        verify_recordings(exp, held_out)
        for path in files:
            predictions[path.name], metrics[path.name] = ie.score(predict, path)
    check_windows(exp, fold, predictions)

    with open(stage / "predictions.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        for rows in predictions.values():
            writer.writerows(rows)
    (stage / "metrics.json").write_text(json.dumps(metrics, indent=2), "utf-8")


def run_job(exp, job, work_dir, fit=fit_model, score=score_job) -> str:
    """Train and score one model. Output becomes visible only when complete."""
    models, results = job_folder(exp.models, job), job_folder(exp.results, job)
    models_done = ae.is_complete(models)
    if ae.is_complete(results):
        if not models_done:
            raise RuntimeError(f"{results} has no matching model.")
        return "skipped"
    info = dict(zip(("seed", "fold", "channels"), job))
    if not models_done:
        stage = ae.staging_folder(exp.models, job)
        train_job(exp, job, stage, work_dir, fit)
        ae.commit(stage, models, info)
    stage = ae.staging_folder(exp.results, job)
    score(exp, job, models, stage)
    ae.commit(stage, results, info)
    return "scored" if models_done else "trained"


def train_all(exp, work_dir, seeds=SEEDS) -> int:
    check_plan(exp)
    for fold in FOLDS:
        fold_record(exp, fold)
    recording_paths(exp, DEVELOPMENT)
    pending = [j for j in jobs(seeds) if not ae.is_complete(job_folder(exp.results, j))]
    print(f"{len(pending)} of {len(jobs(seeds))} jobs to run", flush=True)
    ae.keep_awake()
    for number, job in enumerate(pending, 1):
        problem = ae.resource_problem(work_dir)
        if problem:
            print(f"STOPPED before job {number}: {problem}. "
                  "Finished jobs are kept; run the command again to continue.")
            return 3
        clock = time.perf_counter()
        print(f"[{number}/{len(pending)}] {job}", flush=True)
        code = subprocess.run([
            sys.executable, "-u", __file__, "job", "--work-dir", str(work_dir),
            "--job", *map(str, job)]).returncode
        # The job itself cannot delete a file that TensorFlow still maps.
        try:
            subset_file(work_dir, job).unlink(missing_ok=True)
        except OSError:
            print(f"    could not remove {subset_file(work_dir, job)}")
        if code:
            print(f"STOPPED: job {job} failed with exit code {code}.")
            return code
        print(f"    {(time.perf_counter() - clock) / 60:.1f} min", flush=True)
    print(f"{verify_earlier_outputs(exp)} earlier outputs unchanged\nTRAINING DONE")
    return 0


# ---------------------------------------------------------------------------
# Validation of individual results
# ---------------------------------------------------------------------------
def job_problems(exp, job) -> list[str]:
    """Every way in which one saved result contradicts the design."""
    _, fold, count = job
    models, results = job_folder(exp.models, job), job_folder(exp.results, job)
    try:
        if not (ae.is_complete(models) and ae.is_complete(results)):
            return ["not finished"]
        meta = inf.read_metadata(models, str(count))
        record = fold_record(exp, fold)
        channels = fold_channels(exp, fold, count)
        predictions = read_predictions(results / "predictions.csv")
        stored = json.loads((results / "metrics.json").read_text("utf-8"))
        _, facts = reference_fold(exp, fold)
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        return [str(error)]

    problems = []
    if inf.sha256_file(models / f"cnn_bilstm_{count}.keras") != meta["model_sha256"]:
        problems.append("model file does not match its metadata")
    if meta["channels"] != channels:
        problems.append("model channels differ from the selection")
    index = [CHANNELS.index(c) for c in channels]
    for key in ("mean", "std"):
        if meta[key] != [record[key][i] for i in index]:
            problems.append(f"normalization {key} is not the training set's")
    if meta["threshold"] != ev.DEFAULT_THRESHOLD \
            or meta["preprocessing"] != ds.preprocessing_config(SFREQ):
        problems.append("threshold or preprocessing differs")
    saved = {k: v for k, v in meta["training"].items() if k != "software"}
    if not same_metrics(training_info(exp, job), saved):
        problems.append("training settings differ")
    try:
        check_windows(exp, fold, predictions)
    except RuntimeError as error:
        return [*problems, str(error)]
    scores = [r["probability"] for rows in predictions.values() for r in rows]
    if not all(0 <= s <= 1 for s in scores):       # also false for NaN
        problems.append("scores are not probabilities")
        return problems
    for name, rows in predictions.items():
        seizures = [(s["start"], s["end"]) for s in facts[name]["seizures"]]
        again = summarize(rows, seizures, facts[name]["hours"] * 3600,
                          ev.DEFAULT_THRESHOLD)
        if name not in stored or not same_metrics(again, stored[name]):
            problems.append(f"{name}: metrics do not match the predictions")
    return problems


def validate(exp) -> dict[tuple, list[str]]:
    """Problems per job; empty when every result is valid."""
    check_plan(exp)
    found = {job: job_problems(exp, job) for job in jobs()}
    found = {job: problems for job, problems in found.items() if problems}
    print(f"  {len(jobs()) - len(found)} of {len(jobs())} results valid")
    return found


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def combine(items: list[dict]) -> dict:
    """Metrics over several recordings: counts are added, ROC-AUC is averaged
    over the recordings with seizures."""
    out = ae.pool(items)
    total = out["tn"] + out["fp"] + out["fn"] + out["tp"]
    return {**out, "accuracy": (out["tn"] + out["tp"]) / total}


def margin_met(differences) -> bool:
    """Proposed rule: no seed loses more than the margin against 22 channels."""
    return all(d >= -MARGIN - 1e-12 for d in differences)


def over_seeds(values) -> dict:
    return {**{f"seed_{s}": v for s, v in zip(SEEDS, values)},
            "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}


def analyze(exp) -> None:
    """Write the tables, only if every individual result is valid."""
    problems = validate(exp)
    if problems:
        raise RuntimeError(f"{len(problems)} results are missing or invalid, "
                           f"first {next(iter(problems.items()))}. "
                           "No table was written. Run validate for the full list.")
    metrics = {job: json.loads((job_folder(exp.results, job) / "metrics.json")
                               .read_text("utf-8")) for job in jobs()}
    by_recording, by_fold, by_seed, reproduction, values = [], [], [], [], {}
    for seed in SEEDS:
        for count in CHANNEL_COUNTS:
            items = []
            for fold in FOLDS:
                recordings = metrics[(seed, fold, count)]
                for name, m in recordings.items():
                    by_recording.append({"seed": seed, "channels": count,
                                         "fold": fold, "recording": name,
                                         **combine([m])})
                by_fold.append({"seed": seed, "channels": count, "fold": fold,
                                **combine(list(recordings.values()))})
                items += recordings.values()
                values[(fold, count, seed)] = by_fold[-1]
            by_seed.append({"seed": seed, "channels": count, **combine(items)})
            values[("all", count, seed)] = by_seed[-1]

    summary = [
        {"channels": count, "metric": metric,
         **over_seeds([values[("all", count, s)][metric] for s in SEEDS])}
        for count in CHANNEL_COUNTS for metric in METRICS]
    comparison = []
    for count in CHANNEL_COUNTS[1:]:
        for scope in ("all", *FOLDS):
            change = [values[(scope, count, s)]["roc_auc"]
                      - values[(scope, 22, s)]["roc_auc"] for s in SEEDS]
            comparison.append({
                "channels": count, "scope": scope, **over_seeds(change),
                "proposed_margin": MARGIN if scope == "all" else "",
                "margin_met_in_every_seed":
                    margin_met(change) if scope == "all" else ""})
    selected = []
    for fold in FOLDS:
        for count in CHANNEL_COUNTS[1:]:
            channels = fold_channels(exp, fold, count)
            electrodes = sorted({e for c in channels for e in c.split("-")})
            selected.append({
                "fold": fold, "channels": count, "selected": " ".join(channels),
                "electrode_count": len(electrodes),
                "electrodes": " ".join(electrodes)})
        _, earlier = reference_fold(exp, fold)
        for name, m in metrics[(SEEDS[0], fold, 22)].items():
            reproduction.append({
                "fold": fold, "recording": name,
                "roc_auc_expanded_data": earlier[name]["roc_auc"],
                "roc_auc_this_run": m["roc_auc"],
                "false_alarms_per_hour_expanded_data":
                    earlier[name]["false_alarms_per_hour"],
                "false_alarms_per_hour_this_run": m["false_alarms_per_hour"]})

    for name, rows in (
            ("metrics_by_recording", by_recording), ("metrics_by_fold", by_fold),
            ("metrics_by_seed", by_seed), ("summary", summary),
            ("roc_auc_vs_22_channels", comparison),
            ("selected_channels", selected), ("reproduction_check", reproduction)):
        ae.write_table(exp.results / f"{name}.csv", rows)
    print(f"  tables written to {exp.results}")


# ---------------------------------------------------------------------------
# Dry run on synthetic signals
# ---------------------------------------------------------------------------
SYNTHETIC_SECONDS = 240
SYNTHETIC_SEIZURES = {          # as many per recording as in the real data
    "chb06_01.edf": [(40, 60), (110, 130), (180, 200)],
    "chb06_04.edf": [(50, 70), (150, 170)],
    "chb06_09.edf": [(90, 110)], "chb06_10.edf": [(120, 140)],
}


def write_synthetic_recording(path: Path, seizures, strong, seed: int) -> None:
    """Noise, with a 6 Hz wave on the `strong` channels during seizures."""
    import mne

    rng = np.random.default_rng(seed)
    t = np.arange(int(SYNTHETIC_SECONDS * SFREQ)) / SFREQ
    data = rng.normal(0, 2e-5, (len(CHANNELS), len(t)))
    for start, end in seizures:
        during = (t >= start) & (t < end)
        for rank, name in enumerate(strong):
            data[CHANNELS.index(name), during] += (
                (12 - rank) * 1e-5 * np.sin(2 * np.pi * 6 * t[during]))
    raw = mne.io.RawArray(
        data, mne.create_info(CHANNELS, SFREQ, "eeg"), verbose="ERROR")
    with only_recordings([path]):
        mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose="ERROR")


def synthetic_experiment(root, strong=("F3-C3", "FZ-CZ", "T7-FT9", "P8-O2", "C4-P4"),
                         strong_by_recording=None) -> Experiment:
    """A small stand-in for the project: made-up EDF files and references.

    Nothing computed from it says anything about EEG.
    """
    root = Path(root)
    data = root / "Data" / "Raw" / "chb06"
    data.mkdir(parents=True)
    summary, recordings = [], {}
    for number, name in enumerate(DEVELOPMENT):
        seizures = SYNTHETIC_SEIZURES.get(name, [])
        recordings[name] = data / name
        write_synthetic_recording(
            data / name, seizures, (strong_by_recording or {}).get(name, strong),
            number)
        summary += [f"File Name: {name}",
                    f"Number of Seizures in File: {len(seizures)}"]
        for start, end in seizures:
            summary += [f"Seizure Start Time: {start} seconds",
                        f"Seizure End Time: {end} seconds"]
        summary.append("")
    (data / "chb06-summary.txt").write_text("\n".join(summary), "utf-8")

    with only_recordings(recordings.values()):
        exp = Experiment(root, recordings,
                         {n: inf.sha256_file(p) for n, p in recordings.items()})
    starts = ds.window_starts(int(SYNTHETIC_SECONDS * SFREQ), SFREQ)
    for fold in FOLDS:
        folder = exp.reference / fold
        folder.mkdir(parents=True)
        rows, facts = [], {}
        for name in fold_split(fold)[1]:
            seizures = SYNTHETIC_SEIZURES.get(name, [])
            labels = ds.label_starts(starts, SFREQ, (seizures, [], []))
            part = [{"recording": name, "start_seconds": float(s / SFREQ),
                     "label": int(y), "probability": 0.25}
                    for s, y in zip(starts, labels)]
            facts[name] = summarize(part, seizures, SYNTHETIC_SECONDS, 0.5)
            rows += part
        ae.write_table(folder / "predictions_cnn_more_data.csv", rows)
        (folder / "metrics.json").write_text(
            json.dumps({"cnn_more_data": facts}), "utf-8")

        record = build_windows(exp, fold, data.parent)
        folder = root / "models" / "chb06_improved" / "more_data" / fold
        folder.mkdir(parents=True)
        (folder / "cnn_bilstm_22.keras").write_bytes(b"stand-in")
        (folder / "cnn_bilstm_22.json").write_text(json.dumps({
            "channels": CHANNELS, "mean": record["mean"], "std": record["std"],
            "training": {"recordings": list(record["recordings"]),
                         "windows": record["windows"]}}), "utf-8")
    return exp


def untrained_model(X, y, seed: int):
    """First weights only. Reads one batch to check the input; never fits."""
    import train as tr
    from model import build_cnn_bilstm, compile_model

    model = compile_model(
        build_cnn_bilstm(X.shape[2], X.shape[1], seed=seed), LEARNING_RATE)
    windows, labels = next(iter(
        tr.build_dataset(X, y, BATCH_SIZE, shuffle=True, seed=seed)))
    if model(windows, training=False).shape != (len(labels), 1):
        raise RuntimeError("Unexpected model output.")
    return model, {"untrained": []}


def dry_run() -> int:
    """Every step on synthetic signals, with untrained models."""
    failed = []

    def check(name, ok, info=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)
        if not ok:
            failed.append(name)

    def refuses(call, error):
        try:
            call()
        except error:
            return True
        return False

    print("SYNTHETIC SIGNALS AND UNTRAINED MODELS: no number below is a result")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, \
            mock.patch.object(ie, "WINDOWS_PER_RECORDING", 40):
        root, clock = Path(folder), time.perf_counter()
        exp = synthetic_experiment(root / "project")
        work = root / "work"
        work.mkdir()
        _opened.clear()
        with only_recordings():
            check("recordings are blocked by default", refuses(
                lambda: open(exp.recordings["chb06_01.edf"], "rb"), PermissionError))
        check("a final test recording cannot be allowed", refuses(
            lambda: only_recordings([root / "chb06_13.edf"]).__enter__(),
            PermissionError))

        plan(exp)
        select(exp, work)
        strong = {"F3-C3", "FZ-CZ", "T7-FT9", "P8-O2", "C4-P4"}
        check("selection finds the 5 synthetic channels in every fold", all(
            set(fold_channels(exp, f, 5)) == strong for f in FOLDS))
        check("analysis refuses unfinished results",
              refuses(lambda: analyze(exp), RuntimeError)
              and not (exp.results / "summary.csv").exists())

        outcomes = [run_job(exp, job, work, untrained_model) for job in jobs()]
        check("36 jobs produce a model and predictions",
              outcomes == ["trained"] * 36, "weights never fitted")
        check("a second run skips every finished job", all(
            run_job(exp, job, work, untrained_model) == "skipped"
            for job in jobs()))
        check("every saved result is valid", not validate(exp))
        analyze(exp)
        check("seven tables written", len(list(exp.results.glob("*.csv"))) == 7)
        check("earlier (synthetic) outputs unchanged", verify_earlier_outputs(exp) > 0)
        real = _key(PROJECT_ROOT)
        check("only synthetic recordings were opened",
              len(_opened) == 9 and not any(p.startswith(real) for p in _opened),
              f"{len(_opened)} files")
        print(f"  {time.perf_counter() - clock:.0f} s")
    print("DRY RUN", f"FAILED: {failed}" if failed
          else "PASSED on synthetic data; nothing was trained")
    return 1 if failed else 0


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=[
        "dry-run", "plan", "select", "train", "validate", "analyze", "job"])
    parser.add_argument("--work-dir", default=None,
                        help="folder for temporary training windows (3.5 GB)")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--job", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    with only_recordings():      # nothing may be opened unless a step allows it
        if args.step == "dry-run":
            return dry_run()
        exp = real_experiment()
        work_dir = Path(args.work_dir or Path(tempfile.gettempdir()) / NAME)
        if args.step in ("select", "train", "job"):
            work_dir.mkdir(parents=True, exist_ok=True)
        if args.step == "plan":
            plan(exp)
        elif args.step == "select":
            select(exp, work_dir)
        elif args.step == "train":
            return train_all(exp, work_dir, args.seeds)
        elif args.step == "validate":
            problems = validate(exp)
            for job, found in problems.items():
                print(f"  {job}: {found}")
            return 1 if problems else 0
        elif args.step == "analyze":
            analyze(exp)
        else:
            seed, fold, count = args.job
            print("   ", run_job(exp, (int(seed), fold, int(count)), work_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
