"""Training options, bundles, detections and metrics (logic only)."""

from unittest import mock

import numpy as np
import pytest

import dataset as ds
import evaluate as ev
import inference as inf

keras = pytest.importorskip("tensorflow").keras

import model as M  # noqa: E402
import train as tr  # noqa: E402


def small_data():
    y = np.array([0] * 16 + [1] * 4)
    X = np.zeros((20, 64, 2), np.float32)
    X[:, 0, 0] = np.arange(20)  # makes every window identifiable
    return X, y


def test_fit_receives_class_weights_and_shuffled_data(tmp_path):
    X, y = small_data()
    with mock.patch.object(keras.Model, "fit", autospec=True) as fit:
        tr.train_cnn_bilstm(X, y, None, None, 2, 64, epochs=1,
                            out_dir=tmp_path)
    assert fit.call_args.kwargs["class_weight"] == {0: 0.625, 1: 2.5}
    assert "callbacks" not in fit.call_args.kwargs
    assert list(tmp_path.iterdir()) == []

    data = fit.call_args.args[1]
    epochs = []
    for _ in range(2):
        order, labels = [], []
        for batch_x, batch_y in data:
            order += batch_x.numpy()[:, 0, 0].astype(int).tolist()
            labels += batch_y.numpy().tolist()
        assert sorted(order) == list(range(20))
        assert labels == y[order].tolist()  # windows keep their own label
        epochs.append(order)
    assert epochs[0] != list(range(20)) and epochs[0] != epochs[1]


def test_training_with_validation_still_checkpoints(tmp_path):
    X, y = small_data()
    tr.train_cnn_bilstm(X, y, X, y, 2, 64, epochs=1, out_dir=tmp_path,
                        model_name="probe")
    assert (tmp_path / "probe.keras").is_file()


@pytest.mark.parametrize("channels", [22, 5, 4])
def test_architecture_shapes(channels):
    model = M.build_cnn_bilstm(channels)
    assert model.input_shape == (None, 2560, channels)
    assert model.output_shape == (None, 1)


def save_probe(tmp_path):
    names = ds.EXPECTED_BIPOLAR_CHANNELS[:4]
    return inf.save_bundle(M.build_cnn_bilstm(4), tmp_path, names,
                           [0.0] * 4, [1.0] * 4, 256.0, 0.5, {}), names


def test_bundle_round_trip_and_tamper_detection(tmp_path):
    path, names = save_probe(tmp_path)
    _, meta = inf.load_bundle(tmp_path, "4")
    assert meta["channels"] == names

    with mock.patch.object(ds, "HIGH_FREQ", 30.0):
        with pytest.raises(inf.BundleError, match="preprocessing"):
            inf.load_bundle(tmp_path, "4")

    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(inf.BundleError, match="does not match"):
        inf.load_bundle(tmp_path, "4")
    with pytest.raises(inf.BundleError, match="No trained model"):
        inf.load_bundle(tmp_path, "5")


def test_detections_merge_and_score_against_seizures():
    starts = np.arange(0, 200, 5.0)
    probabilities = np.zeros(40)
    probabilities[[4, 5, 6, 30]] = [0.6, 0.9, 0.5, 0.7]
    events = inf.detect_events(starts, probabilities, 0.5)
    assert [(e["start"], e["end"], e["windows"]) for e in events] == [
        (20.0, 40.0, 3), (150.0, 160.0, 1)
    ]
    assert events[0]["max_probability"] == 0.9

    m = ev.compute_event_metrics(events, [(25, 40), (80, 95)], 1800.0)
    assert (m["seizures_detected"], m["seizures_total"]) == (1, 2)
    assert m["false_alarms"] == 1
    assert m["false_alarms_per_hour"] == 2.0
    assert m["alarm_time_fraction"] == pytest.approx(30 / 1800)


def test_metrics_report_undefined_instead_of_inventing():
    m = ev.compute_metrics(np.zeros(4, int), np.zeros(4, int), np.zeros(4))
    assert m["recall"] is None and m["precision"] is None
    assert m["roc_auc"] is None and m["average_precision"] is None
    assert m["specificity"] == 1.0
