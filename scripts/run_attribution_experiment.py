"""NeuroSelect attribution experiment: why did more data help the CNN-BiLSTM?

A 2 x 2 x 2 factorial design separates recording diversity, the number of
unique training windows and the number of training steps. The protocol is
described in results/chb06_attribution/PROTOCOL.md.

Usage:
    python scripts/run_attribution_experiment.py plan      # windows, statistics
    python scripts/run_attribution_experiment.py dry-run   # checks, no training
    python scripts/run_attribution_experiment.py train     # long; resumable
    python scripts/run_attribution_experiment.py analyze   # tables

train runs each job in its own process. A job is one training run: one seed,
one training set and one window count. It yields two models, the checkpoint at
1,050 steps and the final model at 3,150 steps. Finished jobs are skipped.

Final test recordings are blocked: opening one raises an error. Existing
models and results are hashed by plan and verified by train and analyze.
"""

import argparse
import csv
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from run_experiment import PREDICTION_COLUMNS, PROJECT_ROOT
from run_improved_experiment import cnn_predictor, score

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config  # noqa: E402
import dataset as ds  # noqa: E402
import eeg_pipeline as ep  # noqa: E402
import evaluate as ev  # noqa: E402
import inference as inf  # noqa: E402

NAME = "chb06_attribution"
NOT_EARLIER = {NAME, "chb06_channels"}   # this experiment and the later one
RESULTS = config.RESULTS_DIR / NAME
MODELS = config.MODEL_DIR / NAME

CHANNELS = ds.EXPECTED_BIPOLAR_CHANNELS
SFREQ = 256
SEEDS = (42, 43, 44)
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
WINDOWS = {840: 14, 2520: 42}   # unique training windows: seizure windows
STEPS = (1050, 3150)            # both are saved by every training run
SINGLE_SOURCES = ("chb06_01.edf", "chb06_04.edf")
LOG_EVERY = 105
TEXT_SUFFIXES = {".csv", ".json", ".txt"}   # Git may change their line endings

# Checked before every job. See PROTOCOL.md for the measurements behind them.
MIN_FREE_RAM_MB = 1500
MIN_FREE_COMMIT_MB = 2500   # RAM plus page file that Windows can still promise
MIN_FREE_DISK_GB = 3

DIVERSITY = ("single", "multi")
CONDITIONS = {
    f"C{i}": key for i, key in enumerate(
        itertools.product(DIVERSITY, sorted(WINDOWS), STEPS), 1)
}
FACTORS = ("diversity", "windows", "steps")
METRICS = (
    "roc_auc", "precision", "recall", "specificity", "f1",
    "false_alarms_per_hour", "alarm_time_fraction", "seizures_detected",
)


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------
def block_final_test(event, args):
    """Audit hook: refuse to open a final test recording."""
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        name = Path(os.fsdecode(args[0])).name.lower()
        if name.removesuffix(".gz") in ds.FINAL_TEST_RECORDINGS:
            raise PermissionError(f"{name} is reserved for the final test.")


def existing_outputs() -> dict[str, str]:
    """Checksums of every earlier model and result (documents excluded)."""
    files = [
        p for root in (config.MODEL_DIR, config.RESULTS_DIR)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix != ".md" and not NOT_EARLIER & set(p.parts)
    ]
    return {p.relative_to(PROJECT_ROOT).as_posix(): inf.sha256_file(p)
            for p in files}


def matches_checksum(path: Path, digest: str) -> bool:
    """True if the file has this SHA-256, whatever its line endings.

    The outputs were hashed on Windows, where text files end lines with CRLF.
    Git checks the same files out with LF on Linux and macOS, so a text file may
    also match with all its lines ending in CRLF, or all in LF. Any other
    difference fails, and other files (models, images) must match exactly.
    """
    if inf.sha256_file(path) == digest:
        return True
    if path.suffix not in TEXT_SUFFIXES:
        return False
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    return digest in {hashlib.sha256(data).hexdigest()
                      for data in (lf, lf.replace(b"\n", b"\r\n"))}


def verify_existing_outputs() -> int:
    before = json.loads((RESULTS / "existing_outputs.json").read_text("utf-8"))
    if existing_outputs().keys() != before.keys() or not all(
            matches_checksum(PROJECT_ROOT / name, digest)
            for name, digest in before.items()):
        raise RuntimeError("An earlier model or result has changed.")
    return len(before)


def memory_mb() -> dict[str, float]:
    """Available memory, and this process's peak use (Windows only)."""
    import ctypes
    from ctypes import wintypes

    class Status(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (n, ctypes.c_ulonglong) for n in (
                "total", "free", "commit_limit", "commit_free",
                "virtual_total", "virtual_free", "extended")]

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in (
                "peak_working_set", "working_set", "a", "b", "c", "d",
                "private", "peak_private")]

    status, counters = Status(), Counters()
    status.length = ctypes.sizeof(status)
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.K32GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "total": status.total / 2**20, "free": status.free / 2**20,
        "commit_free": status.commit_free / 2**20,
        "peak_working_set": counters.peak_working_set / 2**20,
        "peak_private": counters.peak_private / 2**20,
    }


def resource_problem(work_dir) -> str | None:
    """Why a job must not start now, or None."""
    memory = memory_mb()
    for key, needed, label in (
            ("free", MIN_FREE_RAM_MB, "RAM"),
            ("commit_free", MIN_FREE_COMMIT_MB, "RAM plus page file")):
        if memory[key] < needed:
            return f"only {memory[key]:.0f} MB of {label} free, {needed} needed"
    for folder in (work_dir, PROJECT_ROOT):
        disk = shutil.disk_usage(folder).free / 2**30
        if disk < MIN_FREE_DISK_GB:
            return f"only {disk:.1f} GB of disk free, {MIN_FREE_DISK_GB} needed"
    return None


def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs. Closing the lid or an
    empty battery still stops the run; it can then be resumed."""
    import ctypes

    continuous, system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(
        ctypes.c_uint(continuous | system_required))


# ---------------------------------------------------------------------------
# Training sets and window selection
# ---------------------------------------------------------------------------
def training_sets() -> dict[str, dict]:
    """The 2 single-recording and 4 multi-recording training sets.

    A single-recording model is scored on every fold that does not validate on
    its source recording.
    """
    folds = ds.DEVELOPMENT_FOLDS
    development = sorted(n for fold in folds.values() for n in fold)
    sets = {}
    for source in SINGLE_SOURCES:
        sets[f"single_{Path(source).stem}"] = {
            "diversity": "single", "train": [source],
            "folds": [f for f, held_out in folds.items()
                      if source not in held_out],
        }
    for fold, held_out in folds.items():
        sets[f"multi_{fold}"] = {
            "diversity": "multi", "folds": [fold],
            "train": [n for n in development if n not in held_out],
        }
    for item in sets.values():
        item["validation"] = [n for f in item["folds"] for n in folds[f]]
    return sets


def even_quota(total: int, capacity: dict) -> dict:
    """Split total as evenly as possible without exceeding any capacity."""
    if total > sum(capacity.values()):
        raise ValueError(f"{total} requested, {sum(capacity.values())} available.")
    quota = dict.fromkeys(capacity, 0)
    for _ in range(total):
        key = min((k for k in capacity if quota[k] < capacity[k]),
                  key=lambda k: (quota[k], -capacity[k], k))
        quota[key] += 1
    return quota


def candidate_windows(path) -> dict:
    """Start seconds a recording can supply.

    background: windows without any seizure, every 5 s.
    seizure:    one list per annotated seizure, windows that are at least half
                seizure, every 1 s.
    """
    raw = ep.load_edf(path)
    try:
        if float(raw.info["sfreq"]) != SFREQ:
            raise ValueError(f"{path.name} is not sampled at {SFREQ} Hz.")
        intervals = ds._get_intervals(raw, path)
        grid = ds.window_starts(raw.n_times, SFREQ)
        dense = ds.window_starts(
            raw.n_times, SFREQ, ds.TRAIN_SEIZURE_STRIDE_SECONDS)
        background = grid[ds.label_starts(grid, SFREQ, intervals) == 0] // SFREQ
        dense = dense[ds.label_starts(dense, SFREQ, intervals) == 1] // SFREQ
    finally:
        raw.close()
    length = ds.WINDOW_SECONDS
    return {
        "background": [int(s) for s in background],
        "seizure": [
            [int(s) for s in dense if s < end and s + length > start]
            for start, end in intervals[0]
        ],
    }


def select_windows(candidates: dict, seed: int, set_index: int) -> list[dict]:
    """Choose the 2,520 windows of one training set, and the 840 within them.

    Sampling is without replacement. Every recording supplies the same number
    of windows. Seizure windows are split evenly over the recordings with
    seizures, then evenly over the seizures of each recording.
    """
    names = sorted(candidates)
    small, large = sorted(WINDOWS)
    background = {n: candidates[n]["background"] for n in names}
    events = {n: dict(enumerate(candidates[n]["seizure"], 1)) for n in names}
    rng = {n: np.random.default_rng([seed, set_index, int(Path(n).stem[6:])])
           for n in names}
    rows: dict[tuple, dict] = {}

    # The second pass draws only from what the first pass kept.
    for size in (large, small):
        per_recording, remainder = divmod(size, len(names))
        if remainder:
            raise ValueError(f"{size} windows do not divide by {len(names)}.")
        supply = {n: sum(map(len, events[n].values())) for n in names if events[n]}
        seizure = even_quota(WINDOWS[size], supply)

        def draw(name, source, count):
            return sorted(
                rng[name].choice(source, count, replace=False).tolist())

        for name in names:
            quota = even_quota(
                seizure.get(name, 0), {k: len(v) for k, v in events[name].items()})
            for event, count in quota.items():
                events[name][event] = draw(name, events[name][event], count)
                for start in events[name][event]:
                    rows[(name, start, 1)] = {"event": event, "size": size}
            background[name] = draw(
                name, background[name], per_recording - seizure.get(name, 0))
            for start in background[name]:
                rows[(name, start, 0)] = {"event": "", "size": size}

    return [
        {"recording": name, "start_seconds": start, "label": label,
         "seizure_event": item["event"], f"in_{small}": int(item["size"] == small)}
        for (name, start, label), item in sorted(rows.items())
    ]


def manifest_path(seed: int, set_name: str) -> Path:
    return RESULTS / "training_windows" / f"seed_{seed}" / f"{set_name}.csv"


def read_manifest(seed: int, set_name: str, windows: int) -> list[dict]:
    with open(manifest_path(seed, set_name), newline="", encoding="utf-8") as f:
        rows = [{**r, "start_seconds": int(r["start_seconds"]),
                 "label": int(r["label"])} for r in csv.DictReader(f)]
    small = min(WINDOWS)
    if windows == small:
        rows = [r for r in rows if r[f"in_{small}"] == "1"]
    return rows


def check_selection(rows, item, windows) -> None:
    """Raise unless the windows follow the protocol."""
    keys = {(r["recording"], r["start_seconds"], r["label"]) for r in rows}
    recordings = {r["recording"] for r in rows}
    if len(rows) != windows or len(keys) != windows:
        raise ValueError("Wrong number of windows, or duplicates.")
    if sum(r["label"] for r in rows) != WINDOWS[windows]:
        raise ValueError("Wrong number of seizure windows.")
    if recordings != set(item["train"]):
        raise ValueError("Windows do not come from exactly the training set.")
    if recordings & {*item["validation"], *ds.FINAL_TEST_RECORDINGS}:
        raise ValueError("A validation or final test recording was used.")


def batch_indices(n_windows: int, steps: int, seed: int):
    """Exactly `steps` batches of 8.

    All windows are permuted, used once each, then permuted again. Both window
    counts divide by 8, so there is never a partial batch.
    """
    if n_windows % BATCH_SIZE:
        raise ValueError("Window count must be a multiple of the batch size.")
    rng = np.random.default_rng([seed, n_windows])
    order = np.empty(0, np.int64)
    for _ in range(steps):
        if not len(order):
            order = rng.permutation(n_windows)
        yield order[:BATCH_SIZE]
        order = order[BATCH_SIZE:]


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
def protocol() -> dict:
    return {
        "task": "seizure detection (not early prediction)",
        "conditions": {
            name: dict(zip(FACTORS, key)) for name, key in CONDITIONS.items()},
        "training_sets": training_sets(),
        "seizure_windows": {str(k): v for k, v in WINDOWS.items()},
        "seeds": list(SEEDS),
        "batch_size": BATCH_SIZE,
        "checkpoints_in_steps": list(STEPS),
        "optimizer": f"Adam, constant learning rate {LEARNING_RATE}",
        "threshold": ev.DEFAULT_THRESHOLD,
        "channels": list(CHANNELS),
        "preprocessing": ds.preprocessing_config(float(SFREQ)),
        "normalization": "mean/std of all samples of the model's own training "
                         "recordings; saved with the model",
        "sampling": "without replacement; new draw per seed; "
                    "840 windows are a subset of the 2,520",
    }


def write_once(path: Path, text: str) -> None:
    """Create a planning file, or check that it is still the same."""
    if path.is_file():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"{path.name} exists and differs. Not replaced.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8", newline="")
    os.replace(partial, path)


def development_paths() -> dict[str, Path]:
    return {p.name: p for fold in ds.development_folds()
            for p in fold["validation"]}


def plan() -> None:
    """Fix the windows and statistics of every model before training."""
    write_once(RESULTS / "protocol.json", json.dumps(protocol(), indent=2))
    if (RESULTS / "existing_outputs.json").is_file():
        verify_existing_outputs()
    else:
        write_once(RESULTS / "existing_outputs.json",
                   json.dumps(existing_outputs(), indent=2))
    paths = development_paths()
    sets = training_sets()

    statistics = {}
    for name, item in sets.items():
        mean, std, _ = ds.compute_training_stats(
            [paths[n] for n in item["train"]], CHANNELS)
        statistics[name] = {"recordings": item["train"],
                            "mean": mean.tolist(), "std": std.tolist()}
        print(f"  statistics {name}: {len(item['train'])} recording(s)", flush=True)
    write_once(RESULTS / "normalization.json", json.dumps(statistics, indent=2))

    candidates = {n: candidate_windows(p) for n, p in paths.items()}
    for seed in SEEDS:
        for index, (name, item) in enumerate(sets.items()):
            rows = select_windows(
                {n: candidates[n] for n in item["train"]}, seed, index)
            lines = [",".join(rows[0])]
            lines += [",".join(str(v) for v in row.values()) for row in rows]
            write_once(manifest_path(seed, name), "\n".join(lines) + "\n")
            for size in WINDOWS:
                check_selection(read_manifest(seed, name, size), item, size)
    print(f"  {len(SEEDS) * len(sets)} window lists written and checked")


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
def jobs(seeds=SEEDS) -> list[tuple[int, str, int]]:
    return [(seed, name, size) for seed in seeds
            for name in training_sets() for size in sorted(WINDOWS)]


def job_folder(root: Path, job) -> Path:
    seed, name, size = job
    return root / f"seed_{seed}" / name / f"windows_{size:04d}"


def staging_folder(root: Path, job) -> Path:
    """Empty folder for unfinished output of this job."""
    folder = root / ".partial" / "_".join(str(v) for v in job)
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    return folder


def commit(stage: Path, final: Path, info: dict) -> None:
    """Publish a finished folder in one rename, with checksums of its files."""
    files = {p.relative_to(stage).as_posix(): inf.sha256_file(p)
             for p in sorted(stage.rglob("*")) if p.is_file()}
    (stage / "complete.json").write_text(
        json.dumps({**info, "files": files}, indent=2), encoding="utf-8")
    if final.exists():
        raise FileExistsError(f"{final} already exists. Not replaced.")
    final.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(10):
        try:
            return os.rename(stage, final)
        except PermissionError:  # a virus scanner may hold a new file briefly
            if attempt == 9:
                raise
            time.sleep(1)


def is_complete(folder: Path) -> bool:
    """True if committed and intact. Raises if committed but damaged."""
    if not folder.exists():
        return False
    marker = folder / "complete.json"
    files = json.loads(marker.read_text("utf-8"))["files"] \
        if marker.is_file() else {"complete.json": None}
    for name, digest in files.items():
        path = folder / name
        if not path.is_file() or not matches_checksum(path, digest):
            raise RuntimeError(f"{path} is missing or damaged.")
    return True


def write_windows(rows, statistics, path: Path) -> tuple[np.memmap, np.ndarray]:
    """Normalized training windows on disk, one window in memory at a time."""
    files = development_paths()
    length = int(ds.WINDOW_SECONDS * SFREQ)
    X = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32,
        shape=(len(rows), length, len(CHANNELS)))
    for name, group in itertools.groupby(
            enumerate(rows), key=lambda item: item[1]["recording"]):
        raw = ep.load_edf(files[name])
        try:
            reader = ds.RecordingReader(
                raw, CHANNELS, statistics["mean"], statistics["std"])
            for index, row in group:
                X[index] = reader.read(row["start_seconds"] * SFREQ)
                if not np.isfinite(X[index]).all():
                    raise ValueError(f"{name} contains NaN or infinite values.")
        finally:
            raw.close()
    X.flush()
    return X, np.array([r["label"] for r in rows], dtype=np.int64)


def new_model(seed: int):
    """Original architecture and optimizer. The seed fixes the first weights."""
    from model import build_cnn_bilstm, compile_model

    return compile_model(
        build_cnn_bilstm(num_channels=len(CHANNELS), seed=seed),
        learning_rate=LEARNING_RATE)


def train_steps(model, X, y, seed, class_weight, save) -> list[dict]:
    """Train for exactly the last checkpoint's steps; save at each checkpoint.

    No validation data is seen, so nothing can be selected on it.
    """
    history = []
    for step, index in enumerate(batch_indices(len(y), max(STEPS), seed), 1):
        logs = model.train_on_batch(
            np.asarray(X[index]), y[index],
            class_weight=class_weight, return_dict=True)
        if step % LOG_EVERY == 0:
            history.append({"step": step, **{k: float(v) for k, v in logs.items()}})
            model.reset_metrics()
        if step in STEPS:
            save(step)
    return history


def train_job(job, stage: Path, work_dir) -> dict:
    import train as tr

    seed, name, size = job
    item = training_sets()[name]
    rows = read_manifest(seed, name, size)
    check_selection(rows, item, size)
    statistics = json.loads(
        (RESULTS / "normalization.json").read_text("utf-8"))[name]
    if statistics["recordings"] != item["train"]:
        raise RuntimeError("Statistics were not computed from the training set.")

    path = Path(work_dir) / f"{seed}_{name}_{size}.npy"
    X, y = write_windows(rows, statistics, path)
    weights = tr.compute_class_weights(y)
    model = new_model(seed)
    run_id = uuid.uuid4().hex

    def save(step):
        inf.save_bundle(
            model, stage / f"steps_{step}", CHANNELS, statistics["mean"],
            statistics["std"], float(SFREQ), ev.DEFAULT_THRESHOLD, {
                "recordings": item["train"], "held_out": item["validation"],
                "seed": seed, "unique_windows": size,
                "seizure_windows": int(y.sum()), "steps": step,
                "batch_size": BATCH_SIZE, "windows_seen": step * BATCH_SIZE,
                "class_weights": weights, "learning_rate": LEARNING_RATE,
                "run_id": run_id,
            })
        print(f"    saved step {step}", flush=True)

    history = train_steps(model, X, y, seed, weights, save)
    (stage / "history.json").write_text(json.dumps(history, indent=2), "utf-8")
    del X
    path.unlink()
    return {"run_id": run_id}


def score_job(job, models: Path, stage: Path) -> dict:
    _, name, _ = job
    files = development_paths()
    for step in STEPS:
        predict = cnn_predictor(models / f"steps_{step}")
        folder = stage / f"steps_{step}"
        folder.mkdir()
        metrics = {}
        with open(folder / "predictions.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=PREDICTION_COLUMNS)
            writer.writeheader()
            for recording in training_sets()[name]["validation"]:
                rows, metrics[recording] = score(predict, files[recording])
                writer.writerows(rows)
        (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), "utf-8")
    return {}


def run_job(job, work_dir, train=train_job, score_models=score_job) -> str:
    """Train and score one job. Output becomes visible only when complete.

    An interrupted training run leaves nothing behind but a .partial folder
    and is repeated from step 0, so both checkpoints always belong to one run.
    """
    models, results = job_folder(MODELS, job), job_folder(RESULTS, job)
    models_done = is_complete(models)
    if is_complete(results):
        if not models_done:
            raise RuntimeError(f"{results} has no matching models.")
        return "skipped"
    info = dict(zip(("seed", "training_set", "windows"), job))
    if not models_done:
        stage = staging_folder(MODELS, job)
        commit(stage, models, {**info, **train(job, stage, work_dir)})
    stage = staging_folder(RESULTS, job)
    commit(stage, results, {**info, **score_models(job, models, stage)})
    return "scored" if models_done else "trained"


def train_all(work_dir, seeds) -> int:
    print(f"{verify_existing_outputs()} earlier files unchanged")
    if json.loads((RESULTS / "protocol.json").read_text("utf-8")) != \
            json.loads(json.dumps(protocol())):
        raise RuntimeError("The code no longer matches protocol.json.")
    pending = [j for j in jobs(seeds) if not is_complete(job_folder(RESULTS, j))]
    print(f"{len(pending)} of {len(jobs(seeds))} jobs to run", flush=True)
    keep_awake()
    for number, job in enumerate(pending, 1):
        problem = resource_problem(work_dir)
        if problem:
            print(f"STOPPED before job {number}: {problem}. "
                  "Finished jobs are kept; run the command again to continue.")
            return 3
        clock = time.perf_counter()
        print(f"[{number}/{len(pending)}] {job}", flush=True)
        code = subprocess.run([
            sys.executable, "-u", __file__, "job", "--work-dir", str(work_dir),
            "--job", *[str(v) for v in job]]).returncode
        if code:
            print(f"STOPPED: job {job} failed with exit code {code}.")
            return code
        print(f"    {(time.perf_counter() - clock) / 60:.1f} min", flush=True)
    print(f"{verify_existing_outputs()} earlier files unchanged\nTRAINING DONE")
    return 0


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def prediction_sets(diversity: str) -> dict[str, dict[str, str]]:
    """Which training set scores each fold, so each recording counts once.

    Two single-recording models can score folds 3 and 4, which gives two
    complete prediction sets. Their results are averaged.
    """
    folds = list(ds.DEVELOPMENT_FOLDS)
    if diversity == "multi":
        return {"all": {f: f"multi_{f}" for f in folds}}
    one, four = (f"single_{Path(s).stem}" for s in SINGLE_SOURCES)
    return {"A": dict(zip(folds, (four, one, one, four))),
            "B": dict(zip(folds, (four, one, four, one)))}


def pool(items: list[dict]) -> dict:
    """Metrics of several recordings. Counts are added; ROC-AUC is averaged
    over the recordings that contain seizures."""
    def ratio(top, bottom):
        return top / bottom if bottom else float("nan")

    tn, fp, fn, tp = (sum(m["confusion_matrix"][k] for m in items)
                      for k in ("tn", "fp", "fn", "tp"))
    hours = sum(m["hours"] for m in items)
    auc = [m["roc_auc"] for m in items if m["roc_auc"] is not None]
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp), "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "roc_auc": ratio(sum(auc), len(auc)),
        "false_alarms_per_hour": sum(m["false_alarms"] for m in items) / hours,
        "alarm_time_fraction":
            sum(m["alarm_seconds"] for m in items) / (hours * 3600),
        "seizures_detected": sum(m["seizures_detected"] for m in items),
        "seizures_total": sum(m["seizures_total"] for m in items),
    }


def factorial_effects(cell: dict[tuple[int, int, int], float]) -> dict[str, float]:
    """Effects from the 8 cell values, keyed by 0/1 (low/high) per factor.

    main:          average of the 4 matched high-minus-low differences.
    interaction:   how much one factor's effect changes between the low and
                   high level of another, averaged over the third.
    contribution:  share of the C8 - C1 difference, averaged over the 6 orders
                   in which the factors can be switched to high. The three
                   contributions add up to the total.
    """
    def value(high):
        return cell[tuple(int(i in high) for i in range(3))]

    out = {}
    for i, factor in enumerate(FACTORS):
        others = [j for j in range(3) if j != i]
        gain = {subset: value({*subset, i}) - value(set(subset))
                for size in range(3)
                for subset in itertools.combinations(others, size)}
        out[f"main_{factor}"] = sum(gain.values()) / 4
        out[f"contribution_{factor}"] = sum(
            g * (1 / 3 if len(s) != 1 else 1 / 6) for s, g in gain.items())
    for i, j in itertools.combinations(range(3), 2):
        k = 3 - i - j
        out[f"interaction_{FACTORS[i]}_x_{FACTORS[j]}"] = sum(
            value({i, j, *extra}) - value({i, *extra})
            - value({j, *extra}) + value(set(extra))
            for extra in ((), (k,))) / 2
    out["interaction_all_three"] = sum(
        (-1) ** (3 - size) * value(set(subset))
        for size in range(4) for subset in itertools.combinations(range(3), size))
    out["total_C8_minus_C1"] = value({0, 1, 2}) - value(set())
    return out


def write_table(path: Path, rows: list[dict]) -> None:
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial, path)


def analyze() -> None:
    """Descriptive tables only. Nothing here is a significance test."""
    missing = [j for j in jobs() if not is_complete(job_folder(RESULTS, j))]
    if missing:
        raise RuntimeError(f"{len(missing)} jobs are not finished.")
    verify_existing_outputs()

    folds = ds.DEVELOPMENT_FOLDS
    scopes = {"all": list(folds), **{f: [f] for f in folds}}
    by_recording, by_condition, values = [], [], {}

    for seed, (condition, (diversity, size, step)) in itertools.product(
            SEEDS, CONDITIONS.items()):
        level = (DIVERSITY.index(diversity), sorted(WINDOWS).index(size),
                 STEPS.index(step))
        metrics = {
            name: json.loads((job_folder(RESULTS, (seed, name, size))
                              / f"steps_{step}" / "metrics.json").read_text("utf-8"))
            for name, item in training_sets().items()
            if item["diversity"] == diversity
        }
        for name, recordings in metrics.items():
            for recording, m in recordings.items():
                by_recording.append({
                    "seed": seed, "condition": condition, "training_set": name,
                    "recording": recording, **pool([m])})
        for scope, names in scopes.items():
            pooled = {
                label: pool([metrics[source[f]][r] for f in names for r in folds[f]])
                for label, source in prediction_sets(diversity).items()}
            for label, m in pooled.items():
                by_condition.append({
                    "seed": seed, "condition": condition, "scope": scope,
                    "prediction_set": label, **m})
            for metric in METRICS:
                values[(scope, metric, seed, level)] = float(
                    np.mean([m[metric] for m in pooled.values()]))

    def across_seeds(numbers):
        return {**{f"seed_{s}": v for s, v in zip(SEEDS, numbers)},
                "mean": float(np.mean(numbers)), "sd": float(np.std(numbers, ddof=1))}

    levels = list(itertools.product(range(2), repeat=3))
    summary, effects = [], []
    for scope, metric in itertools.product(scopes, METRICS):
        for condition, level in zip(CONDITIONS, levels):
            summary.append({
                "scope": scope, "metric": metric, "condition": condition,
                **across_seeds([values[(scope, metric, s, level)] for s in SEEDS])})
        per_seed = [factorial_effects(
            {lv: values[(scope, metric, s, lv)] for lv in levels}) for s in SEEDS]
        for effect in per_seed[0]:
            effects.append({"scope": scope, "metric": metric, "effect": effect,
                            **across_seeds([e[effect] for e in per_seed])})

    for name, rows in (("metrics_by_recording", by_recording),
                       ("metrics_by_condition", by_condition),
                       ("summary", summary), ("effects", effects)):
        write_table(RESULTS / f"{name}.csv", rows)
    print(f"tables written to {RESULTS}")


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------
def dry_run(work_dir) -> int:
    """Check every part except training, and measure memory.

    One gradient is computed on a throwaway model to measure memory. No
    optimizer step is taken and nothing from it is saved.
    """
    failed = []

    def check(name, ok, info=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)
        if not ok:
            failed.append(name)

    report = {"before": memory_mb()}
    check("earlier models and results unchanged",
          verify_existing_outputs() > 0, f"{verify_existing_outputs()} files")
    try:
        open(config.RAW_DATA_DIR / "chb06" / ds.FINAL_TEST_RECORDINGS[0], "rb")
        check("final test recordings are blocked", False)
    except PermissionError:
        check("final test recordings are blocked", True)

    sets = training_sets()
    for seed, name, size in jobs():
        check_selection(read_manifest(seed, name, size), sets[name], size)
    check("window lists follow the protocol", True, f"{len(jobs())} jobs")
    for diversity in DIVERSITY:
        for label, source in prediction_sets(diversity).items():
            scored = [r for f, name in source.items()
                      for r in ds.DEVELOPMENT_FOLDS[f]
                      if f in sets[name]["folds"] and r not in sets[name]["train"]]
            check(f"{diversity} prediction set {label} covers 9 recordings once",
                  len(scored) == len(set(scored)) == 9)

    statistics = json.loads((RESULTS / "normalization.json").read_text("utf-8"))
    earlier = {
        "single_chb06_01": config.EXPERIMENT_MODEL_DIR / "test_chb06_04",
        "single_chb06_04": config.EXPERIMENT_MODEL_DIR / "test_chb06_01",
        **{f"multi_{f}": config.IMPROVED_MODEL_DIR / "more_data" / f
           for f in ds.DEVELOPMENT_FOLDS},
    }
    for name, folder in earlier.items():
        old = inf.read_metadata(folder, "22")
        check(f"statistics of {name} equal the earlier model's",
              old["training"]["recordings"] == statistics[name]["recordings"]
              and np.allclose(old["mean"], statistics[name]["mean"], rtol=1e-9, atol=0)
              and np.allclose(old["std"], statistics[name]["std"], rtol=1e-9, atol=0))

    for size in WINDOWS:
        batches = list(batch_indices(size, max(STEPS), SEEDS[0]))
        used = np.bincount(np.concatenate(batches), minlength=size)
        check(f"{size} windows: {max(STEPS)} batches of {BATCH_SIZE}",
              len(batches) == max(STEPS)
              and {len(b) for b in batches} == {BATCH_SIZE}
              and used.min() == used.max(), f"each window used {used.min()} times")

    import tensorflow as tf

    job = (SEEDS[0], f"multi_{list(ds.DEVELOPMENT_FOLDS)[1]}", max(WINDOWS))
    path = Path(work_dir) / "dry_run.npy"
    clock = time.perf_counter()
    X, y = write_windows(read_manifest(*job), statistics[job[1]], path)
    report["largest_window_file_mb"] = path.stat().st_size / 2**20
    report["window_file_seconds"] = time.perf_counter() - clock
    check("largest training file", X.shape == (2520, 2560, 22) and y.sum() == 42,
          f"{X.shape}, {report['largest_window_file_mb']:.0f} MB, "
          f"{report['window_file_seconds']:.0f} s")

    model, again, other = new_model(42), new_model(42), new_model(43)
    same = [np.array_equal(a, b) for a, b in
            zip(model.get_weights(), again.get_weights())]
    check("same seed gives the same first weights", all(same))
    check("another seed gives other first weights", not all(
        np.array_equal(a, b) for a, b in
        zip(model.get_weights(), other.get_weights())))
    optimizer = model.optimizer.get_config()
    check("Adam with a constant learning rate",
          optimizer["name"] == "adam" and isinstance(optimizer["learning_rate"], float)
          and abs(optimizer["learning_rate"] - LEARNING_RATE) < 1e-9)
    saved = tf.keras.models.load_model(
        earlier[job[1]] / "cnn_bilstm_22.keras", compile=False)

    def architecture(network):
        return [(type(layer).__name__, tuple(w.shape for w in layer.weights),
                 getattr(layer, "rate", None)) for layer in network.layers]
    check("architecture equals the earlier model's",
          architecture(model) == architecture(saved),
          f"{model.count_params()} parameters")

    before = [w.numpy() for w in model.trainable_weights]

    @tf.function
    def gradient(x, target):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(
                target, model(x, training=True)))
        return tape.gradient(loss, model.trainable_weights)

    for index in batch_indices(len(y), 3, SEEDS[0]):
        gradient(tf.constant(np.asarray(X[index])),
                 tf.constant(y[index, None].astype(np.float32)))
    report["after_gradient"] = memory_mb()
    check("no weight was updated", all(
        np.array_equal(a, w.numpy()) for a, w in
        zip(before, model.trainable_weights)))

    recording = sets[job[1]]["validation"][0]
    clock = time.perf_counter()
    rows, metrics = score(
        cnn_predictor(earlier[job[1]]), development_paths()[recording])
    report["seconds_to_score_a_recording"] = time.perf_counter() - clock
    old = json.loads((config.IMPROVED_RESULTS_DIR / "more_data" / job[1][6:]
                      / "metrics.json").read_text("utf-8"))
    check(f"scoring an earlier model on {recording} repeats its result",
          metrics["confusion_matrix"]
          == old["cnn_more_data"][recording]["confusion_matrix"])
    report["after_scoring"] = memory_mb()
    del X
    path.unlink()

    peak = report["after_scoring"]
    print(f"\n  peak private memory of this process: {peak['peak_private']:.0f} MB "
          f"(working set {peak['peak_working_set']:.0f} MB)")
    print(f"  free now: {peak['free']:.0f} of {peak['total']:.0f} MB, "
          f"disk {shutil.disk_usage(PROJECT_ROOT).free / 2**30:.0f} GB")
    print(f"  training could start now: {resource_problem(work_dir) or 'yes'}")
    print(json.dumps(report, indent=2))
    print("DRY RUN", f"FAILED: {failed}" if failed else "PASSED, nothing trained")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["plan", "dry-run", "train", "analyze", "job"])
    parser.add_argument("--work-dir", default=None,
                        help="folder for temporary training windows (0.6 GB)")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--job", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    sys.addaudithook(block_final_test)

    work_dir = args.work_dir or Path(tempfile.gettempdir()) / "neuroselect_attribution"
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    if args.step == "plan":
        plan()
    elif args.step == "dry-run":
        return dry_run(work_dir)
    elif args.step == "train":
        return train_all(work_dir, args.seeds)
    elif args.step == "analyze":
        analyze()
    else:
        seed, name, size = args.job
        print("   ", run_job((int(seed), name, int(size)), work_dir), flush=True)
        memory = memory_mb()
        print(f"    peak private memory {memory['peak_private']:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
