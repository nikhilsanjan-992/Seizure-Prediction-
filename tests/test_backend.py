"""FastAPI endpoints. Prediction tests need the trained chb06 bundles."""

import csv
import gzip

import mne
import numpy as np
import pytest

pytest.importorskip("tensorflow")

from fastapi.testclient import TestClient  # noqa: E402

import config  # noqa: E402
import inference as inf  # noqa: E402
from backend import main as backend  # noqa: E402

client = TestClient(backend.app)


@pytest.fixture(scope="module")
def served():
    directory = inf.deployed_dir()
    if directory is None:
        pytest.skip("no trained models; run scripts/run_experiment.py")
    return directory


@pytest.fixture(scope="module")
def clip(chb06_files, tmp_path_factory):
    """Real EEG: 5 minutes of chb06_04 around its first seizure (327-347 s)."""
    raw = mne.io.read_raw_edf(chb06_files[2], verbose="ERROR")
    raw.crop(180, 480).load_data(verbose="ERROR")
    path = tmp_path_factory.mktemp("clip") / "clip.edf"
    mne.export.export_raw(path, raw, fmt="edf", verbose="ERROR")
    return path


def post(name, content, configuration):
    return client.post("/predict", files={"file": (name, content)},
                       data={"configuration": configuration})


def test_health_reports_real_state(chb06_files, served):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["dataset_present"]
    assert body["model_ready"] and body["metrics_ready"]


def test_endpoints_are_honest_without_artifacts(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "EXPERIMENT_MODEL_DIR", tmp_path)
    monkeypatch.setattr(config, "EXPERIMENT_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(backend, "_MODEL_CACHE", {})
    health = client.get("/health")
    assert health.status_code == 200 and not health.json()["model_ready"]
    assert client.get("/metrics").json()["available"] is False
    assert client.get("/channels").json()["available"] is False
    assert post("a.edf", b"0", "4").status_code == 503


def test_channels_come_from_the_served_models(served):
    body = client.get("/channels").json()
    assert body["available"]
    assert [len(body[k]) for k in ("montage_22", "top_5", "top_4")] == [22, 5, 4]
    assert body["top_4"] == body["top_5"][:4]


def test_metrics_are_the_recorded_results(served):
    rows = client.get("/metrics").json()["rows"]
    assert [r["configuration"] for r in rows] == ["22", "5", "4"]
    assert all(r["test_samples"] == 5527 and r["positive_samples"] == 18
               for r in rows)


@pytest.mark.parametrize("configuration", ["22", "5", "4"])
def test_predict_on_real_eeg(served, clip, configuration):
    response = post("clip.edf", clip.read_bytes(), configuration)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["segments_analyzed"] == 59 == len(body["window_probabilities"])
    assert len(body["channels_used"]) == int(configuration)
    assert body["prediction"] == (
        "seizure" if body["detections"] else "non_seizure"
    )
    assert body["probability"] == max(body["window_probabilities"])
    assert body["identical_training_recording"] is None


def test_gz_upload_gives_the_same_result(served, clip):
    plain = post("clip.edf", clip.read_bytes(), "4").json()
    packed = post("clip.edf.gz", gzip.compress(clip.read_bytes(), 1), "4").json()
    assert packed["window_probabilities"] == plain["window_probabilities"]


def test_backend_reproduces_the_evaluation(served, chb06_files):
    """Uploading the full held-out file returns the evaluated predictions."""
    held_out = next(f for f in chb06_files if f.stem == served.name[5:])
    with open(config.EXPERIMENT_RESULTS_DIR / served.name
              / "predictions_4.csv", newline="") as file:
        stored = [float(r["probability"]) for r in csv.DictReader(file)
                  if r["recording"] == held_out.name]
    with open(held_out, "rb") as file:
        body = client.post("/predict", files={"file": (held_out.name, file)},
                           data={"configuration": "4"}).json()
    np.testing.assert_allclose(body["window_probabilities"], stored, atol=1e-5)


def test_invalid_uploads_get_clear_errors(served, clip, tmp_path):
    assert post("a.edf", b"x", "7").status_code == 400
    assert post("a.txt", b"x", "4").status_code == 400
    assert post("a.edf", b"", "4").status_code == 400
    assert post("a.edf", b"not an edf file", "4").status_code == 400
    assert post("a.edf.gz", b"not gzip", "4").status_code == 400

    raw = mne.io.read_raw_edf(clip, verbose="ERROR").load_data(verbose="ERROR")
    path = tmp_path / "few.edf"
    mne.export.export_raw(path, raw.copy().pick(["FP1-F7", "F7-T7"]),
                          fmt="edf", verbose="ERROR")
    response = post("few.edf", path.read_bytes(), "4")
    assert response.status_code == 422
    assert "Missing bipolar derivations" in response.json()["detail"]

    path = tmp_path / "rate.edf"
    mne.export.export_raw(path, raw.copy().resample(128, verbose="ERROR"),
                          fmt="edf", verbose="ERROR")
    response = post("rate.edf", path.read_bytes(), "4")
    assert response.status_code == 422 and "128 Hz" in response.json()["detail"]
