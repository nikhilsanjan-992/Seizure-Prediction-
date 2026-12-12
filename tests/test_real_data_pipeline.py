"""Pipeline checks on the real CHB06 recordings (no models involved)."""

import zipfile

import numpy as np
import pytest

import dataset as ds
import eeg_pipeline as ep
from conftest import ROOT

UNIT = (np.zeros(22), np.ones(22))


def test_discovery_and_montage(chb06_files):
    assert ds.discover_dataset() == sorted(chb06_files)
    assert ds.common_channels_across(chb06_files) == ds.EXPECTED_BIPOLAR_CHANNELS


def test_folds_hold_out_whole_recordings(chb06_files):
    folds = ds.build_evaluation_folds(chb06_files)
    tested = []
    for fold in folds:
        held_out = {fold["test"], *fold["background_test"]}
        assert not held_out & set(fold["train"])
        assert all(fold["seizures"][f.name] for f in fold["train"])
        assert fold["seizures"][fold["test"].name]
        assert [f.name for f in fold["background_test"]] == ["chb06_02.edf"]
        tested += fold["seizures"][fold["test"].name]
    assert [f["test"].name for f in folds] == ["chb06_04.edf", "chb06_01.edf"]
    assert len(tested) == 5


def test_window_labels_match_the_documented_dataset(chb06_files):
    counts = {}
    for path in chb06_files:
        raw = ep.load_edf(path)
        labels = ds.label_starts(
            ds.window_starts(raw.n_times, 256.0), 256.0,
            ds._get_intervals(raw, path),
        )
        raw.close()
        counts[path.name] = [int((labels == k).sum()) for k in (1, 0)]
    assert counts == {"chb06_01.edf": [10, 2870], "chb06_02.edf": [0, 2879],
                      "chb06_04.edf": [8, 2639]}
    assert sum(map(sum, counts.values())) == 8406


def test_channels_keep_the_requested_order(chb06_files):
    raw = ep.load_edf(chb06_files[0])
    names = ["T8-P8", "FP1-F7", "C3-P3"]
    together = ds.RecordingReader(raw, names, np.zeros(3), np.ones(3)).read(0)
    for column, name in enumerate(names):
        alone = ds.RecordingReader(raw, [name], [0.0], [1.0]).read(0)
        np.testing.assert_array_equal(together[:, column], alone[:, 0])
    raw.close()


def test_window_content_does_not_depend_on_which_windows_are_read(chb06_files):
    raw = ep.load_edf(chb06_files[0])
    starts = ds.window_starts(raw.n_times, 256.0)[:30]
    everything = np.concatenate(
        list(ds.RecordingReader(raw, ds.EXPECTED_BIPOLAR_CHANNELS, *UNIT)
             .batches(starts, 7))
    )
    for index in (29, 11, 12, 0):
        alone = ds.RecordingReader(
            raw, ds.EXPECTED_BIPOLAR_CHANNELS, *UNIT
        ).read(starts[index])
        np.testing.assert_array_equal(everything[index], alone)
    raw.close()


def test_reader_reproduces_the_processed_dataset(chb06_files):
    """The reader and scripts/preprocess_eeg.py must agree on real EEG."""
    npz = ROOT / "Data" / "Processed" / "chb06" / "chb06_windows.npz"
    if not npz.is_file():
        pytest.skip("processed dataset is not available")

    with zipfile.ZipFile(npz).open("X.npy") as file:
        np.lib.format.read_magic(file)
        shape, _, dtype = np.lib.format.read_array_header_1_0(file)
        assert shape == (8406, 22, 2560)
        count = 40
        stored = np.frombuffer(
            file.read(count * 22 * 2560 * 4), dtype
        ).reshape(count, 22, 2560)

    raw = ep.load_edf(chb06_files[0])
    reader = ds.RecordingReader(raw, ds.EXPECTED_BIPOLAR_CHANNELS, *UNIT)
    starts = ds.window_starts(raw.n_times, 256.0)[:count]
    mine = np.stack([reader.read(s).T for s in starts])
    raw.close()
    np.testing.assert_allclose(mine, stored, rtol=0, atol=1e-10)


def test_training_windows_and_statistics(chb06_files):
    train = [chb06_files[2]]
    names = ["F7-T7", "T7-FT9"]
    mean, std, used = ds.compute_training_stats(train, names)
    X, y, counts = ds.collect_training_windows(train, names, mean, std, 300)
    assert used == 1
    assert X.shape == (300, 2560, 2) and np.isfinite(X).all()
    assert counts["recordings"][0]["seizure_events"] == 2
    # Two 20 s seizures, 10 s windows every second, >= 50 % overlap.
    assert counts["seizure"] == int((y == 1).sum()) == 42
    background = X[y == 0]
    assert abs(background.mean()) < 0.1 and 0.5 < background.std() < 1.5


def test_polarity_duplicate_is_exact_inversion(chb06_files):
    raw = ep.load_edf(chb06_files[0])
    pair = raw.get_data(picks=["T7-P7", "P7-T7"], start=0, stop=256 * 60)
    raw.close()
    assert np.corrcoef(pair)[0, 1] == pytest.approx(-1.0, abs=1e-6)
