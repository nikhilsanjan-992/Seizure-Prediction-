"""Model bundles and whole-recording inference.

A bundle is a trained model plus everything needed to reproduce its input:

    cnn_bilstm_<n>.keras
    cnn_bilstm_<n>.json   channels (ordered), training mean/std,
                          preprocessing settings, threshold, training data

Evaluation (scripts/run_experiment.py) and serving (backend/main.py) both use
this module, so a recording gets the same predictions in either.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import dataset as ds
from config import EXPERIMENT_MODEL_DIR

DEPLOYED_POINTER = "deployed.json"


class BundleError(RuntimeError):
    """The model bundle is missing, altered or inconsistent with the code."""


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Bundles
# ---------------------------------------------------------------------------
def save_bundle(
    model, out_dir, channels, mean, std, sfreq, threshold, training: dict
) -> Path:
    """Save a model together with its preprocessing contract."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / f"cnn_bilstm_{len(channels)}.keras"
    model.save(model_path)

    payload = {
        "task": "seizure detection (not early prediction)",
        "channels": list(channels),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "preprocessing": ds.preprocessing_config(sfreq),
        "threshold": float(threshold),
        "training": training,
        "model_sha256": sha256_file(model_path),
    }
    model_path.with_suffix(".json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return model_path


def read_metadata(bundle_dir, config_id) -> dict:
    """Read a bundle's metadata without loading the model."""
    model_path = Path(bundle_dir) / f"cnn_bilstm_{config_id}.keras"
    meta_path = model_path.with_suffix(".json")

    if not model_path.is_file() or not meta_path.is_file():
        raise BundleError(
            f"No trained model bundle for configuration '{config_id}' in "
            f"{Path(bundle_dir).name}."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_bundle(bundle_dir, config_id) -> tuple[object, dict]:
    """Load (model, metadata), refusing anything inconsistent."""
    model_path = Path(bundle_dir) / f"cnn_bilstm_{config_id}.keras"
    meta = read_metadata(bundle_dir, config_id)

    if sha256_file(model_path) != meta["model_sha256"]:
        raise BundleError(f"{model_path.name} does not match its metadata.")

    current = ds.preprocessing_config(meta["preprocessing"]["sfreq_hz"])
    if meta["preprocessing"] != current:
        raise BundleError(
            f"{model_path.name} was trained with different preprocessing "
            "settings than the current code uses."
        )

    import tensorflow as tf

    model = tf.keras.models.load_model(model_path, compile=False)

    window = round(ds.WINDOW_SECONDS * meta["preprocessing"]["sfreq_hz"])
    expected = (None, window, len(meta["channels"]))
    if tuple(model.input_shape) != expected:
        raise BundleError(
            f"{model_path.name} expects {model.input_shape}, "
            f"metadata describes {expected}."
        )
    return model, meta


def set_deployed_fold(fold_name: str, model_dir=EXPERIMENT_MODEL_DIR) -> Path:
    path = Path(model_dir) / DEPLOYED_POINTER
    path.write_text(json.dumps({"fold": fold_name}, indent=2), encoding="utf-8")
    return path


def deployed_dir(model_dir=EXPERIMENT_MODEL_DIR) -> Path | None:
    """Directory of the bundles served by the backend, if any."""
    pointer = Path(model_dir) / DEPLOYED_POINTER
    if not pointer.is_file():
        return None
    fold = json.loads(pointer.read_text(encoding="utf-8"))["fold"]
    return Path(model_dir) / fold


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def predict_recording(
    model, raw, channels, mean, std, expected_sfreq, batch_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Score every full window. Returns (start_seconds, probabilities)."""
    sfreq = float(raw.info["sfreq"])
    if not np.isclose(sfreq, expected_sfreq):
        raise ValueError(
            f"Recording is sampled at {sfreq:g} Hz; the model was trained "
            f"at {expected_sfreq:g} Hz."
        )

    starts = ds.window_starts(raw.n_times, sfreq)
    if len(starts) == 0:
        raise ValueError(
            f"Recording is shorter than one {ds.WINDOW_SECONDS:g} s window."
        )

    reader = ds.RecordingReader(raw, channels, mean, std)
    probabilities = np.concatenate([
        np.asarray(model.predict_on_batch(batch)).reshape(-1)
        for batch in reader.batches(starts, batch_size)
    ])
    return starts / sfreq, probabilities


def detect_events(
    starts, probabilities, threshold: float,
    window_seconds: float = ds.WINDOW_SECONDS,
) -> list[dict]:
    """Merge overlapping or touching flagged windows into detections."""
    events: list[dict] = []

    for start, probability in zip(starts, probabilities):
        if probability < threshold:
            continue
        start, probability = float(start), float(probability)
        end = start + window_seconds
        if events and start <= events[-1]["end"]:
            events[-1]["end"] = end
            events[-1]["windows"] += 1
            events[-1]["max_probability"] = max(
                events[-1]["max_probability"], probability
            )
        else:
            events.append({
                "start": start, "end": end, "windows": 1,
                "max_probability": probability,
            })
    return events
