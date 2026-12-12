"""Split integrity and disk-backed training of the improved experiment."""

import numpy as np
import pytest

import dataset as ds
import eeg_pipeline as ep

ALL = [n for fold in ds.DEVELOPMENT_FOLDS.values() for n in fold]


def fake_recordings(monkeypatch, tmp_path, names):
    files = [tmp_path / n for n in names]
    monkeypatch.setattr(ep, "discover_edf_files", lambda root=None: files)


def test_final_test_recordings_are_separate_from_development():
    assert not set(ALL) & set(ds.FINAL_TEST_RECORDINGS)
    assert len(ALL) == len(set(ALL)) == 9
    assert len(set(ds.FINAL_TEST_RECORDINGS)) == 7
    # Everything the original experiment has looked at is development data.
    assert set(ds.ORIGINAL_RECORDINGS) <= set(ALL)
    assert {*ALL, *ds.FINAL_TEST_RECORDINGS} <= set(ds.PHYSIONET_SHA256)


def test_development_folds_never_contain_test_recordings(monkeypatch, tmp_path):
    fake_recordings(monkeypatch, tmp_path, [*ALL, *ds.FINAL_TEST_RECORDINGS])
    validated = []
    for fold in ds.development_folds():
        train = {f.name for f in fold["train"]}
        held_out = {f.name for f in fold["validation"]}
        assert not train & held_out
        assert train | held_out == set(ALL)
        validated += held_out
    assert sorted(validated) == sorted(ALL)


def test_missing_development_recording_is_an_error(monkeypatch, tmp_path):
    fake_recordings(monkeypatch, tmp_path, ALL[1:])
    with pytest.raises(FileNotFoundError, match=ALL[0]):
        ds.development_folds()


def test_new_files_cannot_change_the_original_experiment(monkeypatch, tmp_path):
    extra = ["chb01_01.edf", *ds.FINAL_TEST_RECORDINGS, *ALL]
    fake_recordings(monkeypatch, tmp_path, extra)
    assert [f.name for f in ds.discover_dataset()] == list(ds.ORIGINAL_RECORDINGS)


@pytest.mark.parametrize("shuffle", [False, True])
def test_disk_batches_equal_memory_batches(tmp_path, shuffle):
    import train as tr

    X = np.random.default_rng(0).normal(size=(23, 16, 3)).astype(np.float32)
    y = np.arange(23) % 2
    disk = np.lib.format.open_memmap(
        tmp_path / "X.npy", mode="w+", dtype=np.float32, shape=X.shape
    )
    disk[:] = X

    for _ in range(2):
        memory_batches = list(tr.build_dataset(X, y, 4, shuffle=shuffle))
        disk_batches = list(tr.build_dataset(disk, y, 4, shuffle=shuffle))
        assert len(memory_batches) == len(disk_batches) == 6
        for (a, b), (c, d) in zip(memory_batches, disk_batches):
            if shuffle:
                continue
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)
        # Shuffled or not, every window appears once with its own label.
        windows = np.concatenate([b[0].numpy() for b in disk_batches])
        labels = np.concatenate([b[1].numpy() for b in disk_batches])
        order = [int(np.flatnonzero((X == w).all(axis=(1, 2)))[0]) for w in windows]
        assert sorted(order) == list(range(23))
        np.testing.assert_array_equal(labels, y[order])


def test_model_trains_from_disk(tmp_path):
    import train as tr

    disk = np.lib.format.open_memmap(
        tmp_path / "X.npy", mode="w+", dtype=np.float32, shape=(12, 64, 2)
    )
    disk[:] = np.random.default_rng(1).normal(size=disk.shape)
    _, history = tr.train_cnn_bilstm(
        disk, np.arange(12) % 2, None, None, num_channels=2, timesteps=64,
        epochs=2, batch_size=4,
    )
    assert len(history.history["loss"]) == 2
    assert np.isfinite(history.history["loss"]).all()
