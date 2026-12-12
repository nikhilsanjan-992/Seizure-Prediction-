"""NeuroSelect Phase 8 FastAPI backend (seizure DETECTION, not prediction).

Serves the frontend contract (see ``frontend/src/api.js``):

    GET  /health    availability of dataset, models, channels and metrics
    GET  /channels  ordered channel lists of the served models
    GET  /metrics   rows of results/chb06_detection/comparison.csv
    POST /predict   multipart "file" (EDF) + "configuration" ("22"|"5"|"4")

Served models are the bundles of one evaluation fold, named by
``models/chb06_detection/deployed.json``. A bundle carries the ordered
channels, the TRAINING mean/std and the preprocessing settings, and /predict
runs ``inference.predict_recording`` - the function the evaluation used. No
statistic is computed from the uploaded recording.

The backend never generates EEG, never trains and never writes results.
"""

from __future__ import annotations

import csv
import gzip
import json
import logging
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config  # noqa: E402
import dataset as ds  # noqa: E402
import eeg_pipeline as ep  # noqa: E402
import inference as inf  # noqa: E402

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

logger = logging.getLogger("neuroselect.backend")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)

VALID_CONFIGS = ("22", "5", "4")
ACCEPTED_SUFFIXES = (".edf", ".edf.gz")
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB, also after decompression

NUMERIC_METRICS = (
    "channels", "accuracy", "precision", "recall", "specificity", "f1",
    "roc_auc", "average_precision", "test_samples", "positive_samples",
    "negative_samples", "seizures_detected", "seizures_total",
    "false_alarms_per_hour", "alarm_time_fraction",
)

app = FastAPI(title="NeuroSelect API", version="0.2.0")

# The React dev server (Vite) defaults to these origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_MODEL_CACHE: dict[str, tuple[object, dict]] = {}
# One analysis at a time: a 4 h recording keeps every CPU core busy.
_INFERENCE_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------
def _metadata(config_id: str) -> dict | None:
    """Metadata of a served bundle, or None when it does not exist."""
    directory = inf.deployed_dir(config.EXPERIMENT_MODEL_DIR)
    if directory is None:
        return None
    try:
        return inf.read_metadata(directory, config_id)
    except (inf.BundleError, ValueError) as exc:
        logger.warning("Configuration %s is not available: %s", config_id, exc)
        return None


def _load_model(config_id: str) -> tuple[object, dict]:
    if config_id not in _MODEL_CACHE:
        directory = inf.deployed_dir(config.EXPERIMENT_MODEL_DIR)
        if directory is None:
            raise HTTPException(
                status_code=503,
                detail="No trained model is available. Run scripts/"
                       "select_electrodes.py and scripts/run_experiment.py.",
            )
        try:
            _MODEL_CACHE[config_id] = inf.load_bundle(directory, config_id)
        except inf.BundleError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _MODEL_CACHE[config_id]


def _parse_number(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_metrics_rows() -> list[dict]:
    path = config.EXPERIMENT_RESULTS_DIR / "comparison.csv"
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return [
            {"configuration": raw["configuration"], "scope": raw["scope"],
             **{k: _parse_number(raw.get(k)) for k in NUMERIC_METRICS}}
            for raw in csv.DictReader(fh)
        ]


def _selections_by_fold() -> dict[str, dict]:
    """Top-5/top-4 of every fold, to show how stable the selection is."""
    selections = {}
    for path in sorted(
        config.EXPERIMENT_RESULTS_DIR.glob("*/selected_channels.json")
    ):
        payload = json.loads(path.read_text(encoding="utf-8"))
        selections[path.parent.name] = {
            "trained_on": payload["training_recording_names"],
            "top_5": payload["top_5"], "top_4": payload["top_4"],
        }
    return selections


# ---------------------------------------------------------------------------
# Upload handling
# ---------------------------------------------------------------------------
def _save_upload(file: UploadFile, directory: Path) -> Path:
    """Store the upload as a plain .edf file, decompressing .edf.gz."""
    name = (file.filename or "").lower()
    if not name.endswith(ACCEPTED_SUFFIXES):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{Path(name).name}'. Upload an EDF "
                   "recording (.edf or .edf.gz).",
        )

    destination = directory / "upload.edf"
    source = gzip.open(file.file) if name.endswith(".gz") else file.file
    written = 0
    try:
        with open(destination, "wb") as out:
            while chunk := source.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413, detail="The recording exceeds 2 GiB."
                    )
                out.write(chunk)
    except (gzip.BadGzipFile, EOFError) as exc:
        raise HTTPException(
            status_code=400, detail="The .gz file is corrupted."
        ) from exc

    if written == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return destination


def _training_overlap(path: Path, meta: dict) -> str | None:
    """Name of the training recording this upload is identical to, if any."""
    digest = inf.sha256_file(path)
    for name in meta["training"].get("recordings", []):
        if ds.PHYSIONET_SHA256.get(name) == digest:
            return name
    return None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    """Report the ACTUAL availability of data, models, channels and metrics."""
    models = {c: {"present": _metadata(c) is not None} for c in VALID_CONFIGS}
    ready = all(m["present"] for m in models.values())
    return {
        "status": "ok",
        "task": "seizure detection",
        "model_ready": ready,
        "channels_ready": ready,
        "metrics_ready": bool(_load_metrics_rows()),
        "models": models,
        "dataset_present": bool(ds.discover_dataset()),
    }


@app.get("/channels")
def channels():
    """Ordered channel lists the served models actually use."""
    meta = {c: _metadata(c) for c in VALID_CONFIGS}
    lists = {c: (m["channels"] if m else []) for c, m in meta.items()}
    return {
        "available": all(lists.values()),
        "top_5": lists["5"],
        "top_4": lists["4"],
        "montage_22": lists["22"],
        "selection_by_fold": _selections_by_fold(),
    }


@app.get("/metrics")
def metrics():
    """Measured results: pooled rows plus the per-recording breakdown."""
    rows = _load_metrics_rows()
    return {
        "available": bool(rows),
        "rows": [r for r in rows if r["scope"] == "pooled"],
        "per_recording": [r for r in rows if r["scope"] != "pooled"],
    }


@app.post("/predict")
def predict(file: UploadFile = File(...), configuration: str = Form(...)):
    """Detect seizures in an uploaded EDF recording.

    A plain ``def`` endpoint: FastAPI runs it in a worker thread, so the event
    loop stays responsive during the analysis.
    """
    config_id = configuration.strip()
    if config_id not in VALID_CONFIGS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported configuration '{configuration}'. "
                   f"Expected one of {', '.join(VALID_CONFIGS)}.",
        )

    clock = time.perf_counter()
    directory = Path(tempfile.mkdtemp(prefix="neuroselect_upload_"))
    raw = None
    try:
        path = _save_upload(file, directory)

        with _INFERENCE_LOCK:
            model, meta = _load_model(config_id)

            try:
                raw = ep.load_edf(path, preload=False)
            except Exception as exc:
                logger.warning("EDF parse failed: %s", exc)
                raise HTTPException(
                    status_code=400,
                    detail="Could not read the file as an EDF recording. It "
                           "may be corrupted.",
                ) from exc

            try:
                starts, probabilities = inf.predict_recording(
                    model, raw, meta["channels"], meta["mean"], meta["std"],
                    meta["preprocessing"]["sfreq_hz"],
                )
            except ValueError as exc:
                # Missing channels, other sampling rate, or too short.
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        detections = inf.detect_events(
            starts, probabilities, meta["threshold"]
        )
        return {
            "prediction": "seizure" if detections else "non_seizure",
            # Highest single-window score, not an average over the recording.
            "probability": float(probabilities.max()),
            "threshold": meta["threshold"],
            "segments_analyzed": len(starts),
            "segments_flagged": int((probabilities >= meta["threshold"]).sum()),
            "detections": detections,
            "window_seconds": ds.WINDOW_SECONDS,
            "window_starts": [round(float(s), 3) for s in starts],
            "window_probabilities": [float(p) for p in probabilities],
            "duration_seconds": ep.get_duration(raw),
            "channels_used": meta["channels"],
            "configuration": config_id,
            "model": "CNN-BiLSTM",
            "trained_on": meta["training"].get("recordings", []),
            "identical_training_recording": _training_overlap(path, meta),
            "processing_seconds": round(time.perf_counter() - clock, 2),
        }
    finally:
        if raw is not None:
            raw.close()
        shutil.rmtree(directory, ignore_errors=True)
