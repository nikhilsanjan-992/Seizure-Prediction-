"""Annotation parsing, window labels and channel selection."""

import mne
import numpy as np
import pytest

import dataset as ds
import electrode_selection as es


def write_summary(tmp_path, body):
    path = tmp_path / "s.txt"
    path.write_text("File Name: chb01_03.edf\n" + body, encoding="utf-8")
    return path


@pytest.mark.parametrize("number", ["1 ", ""])
def test_summary_accepts_numbered_and_unnumbered_seizures(tmp_path, number):
    path = write_summary(
        tmp_path,
        "Number of Seizures in File: 1\n"
        f"Seizure {number}Start Time: 2996 seconds\n"
        f"Seizure {number}End Time: 3036 seconds\n",
    )
    assert es.parse_chbmit_summary(path, "chb01_03.edf") == [(2996.0, 3036.0)]


def test_summary_rejects_seizures_it_cannot_parse(tmp_path):
    path = write_summary(
        tmp_path, "Number of Seizures in File: 1\nSeizure begins: 2996\n"
    )
    with pytest.raises(ValueError, match="declares 1"):
        es.parse_chbmit_summary(path, "chb01_03.edf")


def test_annotation_text_classes():
    expected = {
        "interictal": "background", "non-seizure": "background",
        "background": "background", "normal": "background",
        "preictal": "unknown", "post-ictal": "unknown",
        "abnormal": "unknown", "seizure": "seizure", "ictal": "seizure",
        "sz1": "seizure",
    }
    raw = mne.io.RawArray(
        np.zeros((1, 2000)), mne.create_info(["A"], 100.0, "eeg"),
        verbose="ERROR",
    )
    raw.set_annotations(
        mne.Annotations(range(len(expected)), 1.0, list(expected))
    )
    regions, _ = es._label_regions(raw)
    assert {r["description"]: r["label"] for r in regions} == expected


def test_partial_seizure_overlap_is_excluded_not_background():
    # Seizure 20-34 s; 10 s windows every 5 s at 1 Hz-equivalent positions.
    starts = np.arange(0, 50, 5) * 256
    labels = ds.label_starts(starts, 256.0, ([(20.0, 34.0)], [], []))
    assert labels.tolist() == [0, 0, 0, 1, 1, 1, -1, 0, 0, 0]


def test_reduced_montage_never_contains_a_polarity_duplicate():
    ranked = [("T7-P7", 1.0), ("P7-T7", 0.99), ("F7-T7", 0.9),
              ("C3-P3", 0.8), ("CZ-PZ", 0.7), ("FZ-CZ", 0.6)]
    assert es.select_top_channels(ranked, 5) == [
        "T7-P7", "F7-T7", "C3-P3", "CZ-PZ", "FZ-CZ"
    ]


def test_channel_importance_finds_the_informative_channel():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 30)
    X = rng.normal(size=(60, 3, 11))
    X[y == 1, 1] += 3.0
    scores, _ = es.compute_channel_importance(X, y, ["A", "B", "C"])
    assert es.rank_channels(scores)[0][0] == "B"


def test_selection_from_other_recordings_is_rejected(tmp_path):
    es.save_selection_results(
        [], list("ABCDE"), list("ABCD"), "m",
        extra={"selection_scope": ds.SELECTION_SCOPE,
               "training_recording_names": ["chb06_01.edf", "chb06_02.edf"]},
        out_dir=tmp_path,
    )
    path = tmp_path / "selected_channels.json"
    assert ds.load_selected_channels(path) is not None
    assert ds.load_selected_channels(path, ["chb06_01.edf"]) is None


def test_legacy_synthetic_selection_is_rejected():
    assert ds.load_selected_channels() is None
