"""22/5/4-channel experiment: design, isolation, resume, validation, tables.

All signals are synthetic and no model is fitted: "trained" models keep their
first weights. Passing says the code follows the design. It says nothing about
performance on EEG.
"""

import csv
import dataclasses
import json
import shutil
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import dataset as ds
import inference as inf
import run_attribution_experiment as ae
import run_channel_experiment as ce
import run_improved_experiment as ie
from run_experiment import read_predictions, summarize

keras = pytest.importorskip("tensorflow").keras
pytest.importorskip("edfio")

FOLD = "val_chb06_04"
STRONG = ["F3-C3", "FZ-CZ", "T7-FT9", "P8-O2", "C4-P4"]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """Synthetic project after plan and select."""
    root = tmp_path_factory.mktemp("channels")
    work = root / "work"
    work.mkdir()
    with mock.patch.object(ie, "WINDOWS_PER_RECORDING", 40):
        exp = ce.synthetic_experiment(root / "project", STRONG)
        ce.plan(exp)
        ce.select(exp, work)
        yield exp, work


@pytest.fixture
def project(prepared, tmp_path):
    """A private copy that a test may change. The EDF files are shared."""
    exp, work = prepared
    for name in ("models", "results"):
        shutil.copytree(exp.root / name, tmp_path / name)
    return dataclasses.replace(exp, root=tmp_path), work


def fake_score(roc_auc_by_count):
    """Scores whose ROC-AUC is known: that share of background is below 0.4."""
    def score(exp, job, models, stage):
        _, fold, count = job
        reference, facts = ce.reference_fold(exp, fold)
        rows, metrics = [], {}
        for name, windows in reference.items():
            background = [r for r in windows if r["label"] == 0]
            low = round(roc_auc_by_count[count] * len(background))
            order = {id(r): i for i, r in enumerate(background)}
            part = [{**r, "recording": name, "probability": 0.4 if r["label"] else
                     0.1 if order.get(id(r), 0) < low else 0.45} for r in windows]
            seizures = [(s["start"], s["end"]) for s in facts[name]["seizures"]]
            metrics[name] = summarize(part, seizures, facts[name]["hours"] * 3600, 0.5)
            rows += [{k: r[k] for k in ie.PREDICTION_COLUMNS} for r in part]
        ae.write_table(stage / "predictions.csv", rows)
        (stage / "metrics.json").write_text(json.dumps(metrics))
    return score


SAME = fake_score({22: 0.9, 5: 0.9, 4: 0.9})


def reseal(folder):
    """Give a changed folder valid checksums, to test the checks behind them."""
    path = folder / "complete.json"
    info = json.loads(path.read_text())
    info["files"] = {n: inf.sha256_file(folder / n) for n in info["files"]}
    path.write_text(json.dumps(info))


# --- design ------------------------------------------------------------------
def test_design_has_36_jobs_and_rejects_others(tmp_path):
    assert len(set(ce.jobs())) == 36 and len(ce.jobs([43])) == 12
    assert len({ce.job_folder(tmp_path, j) for j in ce.jobs()}) == 36
    for job in ((45, FOLD, 5), (42, "val_chb06_13", 5), (42, FOLD, 6)):
        with pytest.raises(ValueError):
            ce.job_folder(tmp_path, job)


@pytest.mark.parametrize("fold", ce.FOLDS)
def test_folds_equal_the_expanded_data_experiment(fold):
    train, held_out = ce.fold_split(fold)
    earlier = inf.read_metadata(ie.MODELS / fold, "22")["training"]
    assert earlier["recordings"] == train and earlier["held_out"] == held_out
    assert not set(train) & set(held_out)
    assert not {*train, *held_out} & set(ds.FINAL_TEST_RECORDINGS)
    assert (earlier["epochs"], earlier["batch_size"]) == (ce.EPOCHS, ce.BATCH_SIZE)


def test_held_out_windows_are_those_of_the_expanded_data_experiment():
    exp = ce.Experiment(ce.PROJECT_ROOT)
    rows = [r for fold in ce.FOLDS
            for part in ce.reference_fold(exp, fold)[0].values() for r in part]
    assert sum(r["label"] >= 0 for r in rows) == 25678
    assert sum(r["label"] == 1 for r in rows) == 25


def test_saved_plan_matches_the_code_and_the_earlier_outputs():
    exp = ce.Experiment(ce.PROJECT_ROOT)
    ce.check_plan(exp)
    listed = json.loads((exp.results / "earlier_outputs.json").read_text("utf-8"))
    for folder in ("chb06_detection", "chb06_improved", "chb06_attribution"):
        assert any(f"/{folder}/" in name for name in listed)
    assert not any(ce.NAME in name for name in listed)


# --- channel counts ------------------------------------------------------------
def test_channel_counts(prepared):
    exp, _ = prepared
    for fold in ce.FOLDS:
        full, five, four = (ce.fold_channels(exp, fold, n) for n in (22, 5, 4))
        assert full == ds.EXPECTED_BIPOLAR_CHANNELS
        assert len(set(five)) == 5 and four == five[:4]
        assert set(five) == set(STRONG)
        for wrong in (3, 6, 23):
            with pytest.raises(ValueError, match="not part"):
                ce.fold_channels(exp, fold, wrong)


def test_wrong_channel_list_is_refused(project):
    exp, _ = project
    folder = ce.selection_folder(exp, FOLD)
    path = folder / "selected_channels.json"
    selection = json.loads(path.read_text())
    selection["top_5"][4] = "A1-A2"
    path.write_text(json.dumps(selection))
    with pytest.raises(RuntimeError, match="damaged"):
        ce.fold_channels(exp, FOLD, 5)
    reseal(folder)
    with pytest.raises(RuntimeError, match="invalid channels"):
        ce.fold_channels(exp, FOLD, 5)


# --- channel selection uses training recordings only ----------------------------
def test_selection_does_not_need_or_open_held_out_recordings(project, tmp_path):
    exp, _ = project
    train, held_out = ce.fold_split(FOLD)
    blind = dataclasses.replace(
        exp, recordings={n: exp.recordings[n] for n in train})
    original = ce.selection_folder(exp, FOLD)
    before = {p.name: p.read_bytes() for p in original.iterdir()}
    shutil.rmtree(original)

    work = tmp_path / "work"
    work.mkdir()
    ce._opened.clear()
    ce.select_fold(blind, FOLD, work)
    assert {Path(p).name for p in ce._opened} == set(train)
    assert {p.name: p.read_bytes() for p in original.iterdir()} == before


def test_held_out_signals_cannot_change_the_selection(tmp_path):
    """Held-out recordings carry other strong channels; they have no effect."""
    _, held_out = ce.fold_split(FOLD)
    other = ["FP1-F7", "P4-O2", "F8-T8", "C3-P3", "CZ-PZ"]
    work = tmp_path / "work"
    work.mkdir()
    with mock.patch.object(ie, "WINDOWS_PER_RECORDING", 40):
        exp = ce.synthetic_experiment(
            tmp_path / "project", STRONG, dict.fromkeys(held_out, other))
        ce.select_fold(exp, FOLD, work)
        assert set(ce.fold_channels(exp, FOLD, 5)) == set(STRONG)


def test_reading_a_held_out_recording_is_refused(prepared):
    exp, _ = prepared
    train, held_out = ce.fold_split(FOLD)
    with ce.only_recordings(exp.recordings[n] for n in train):
        ds.recording_seizures(exp.recordings[train[0]])
        with pytest.raises(PermissionError, match="may not be read"):
            ds.recording_seizures(exp.recordings[held_out[0]])


def test_selection_of_another_fold_is_refused(project):
    exp, _ = project
    target = ce.selection_folder(exp, FOLD)
    shutil.rmtree(target)
    shutil.copytree(ce.selection_folder(exp, "val_chb06_01"), target)
    with pytest.raises(RuntimeError, match="other recordings"):
        ce.fold_channels(exp, FOLD, 5)


def test_ranking_is_the_established_one(prepared, tmp_path):
    """Same result as dataset.calculate_training_channel_ranking when neither
    function has to leave out background windows."""
    exp, _ = prepared
    train, _ = ce.fold_split(FOLD)
    with mock.patch.object(ie, "WINDOWS_PER_RECORDING", 200):
        ce.build_windows(exp, FOLD, tmp_path)
    ranked, top5, _ = ce.rank_fold(*ce.open_windows(tmp_path, FOLD))
    expected, expected5, expected4 = ds.calculate_training_channel_ranking(
        [exp.recordings[n] for n in train], ce.CHANNELS, tmp_path / "ranking")
    assert top5 == expected5 and top5[:4] == expected4
    assert [n for n, _ in ranked] == [n for n, _ in expected]
    np.testing.assert_allclose([s for _, s in ranked], [s for _, s in expected])


def test_training_data_must_equal_the_expanded_data_experiment(project, tmp_path):
    exp, _ = project
    path = (exp.root / "models" / "chb06_improved" / "more_data" / FOLD
            / "cnn_bilstm_22.json")
    meta = json.loads(path.read_text())
    meta["training"]["windows"][0]["background_windows"] += 1
    path.write_text(json.dumps(meta))
    shutil.rmtree(ce.selection_folder(exp, FOLD))
    with pytest.raises(RuntimeError, match="expanded-data experiment"):
        ce.select_fold(exp, FOLD, tmp_path)
    assert not ce.selection_folder(exp, FOLD).exists()


# --- seeds -----------------------------------------------------------------------
def fitted_with(seed, channels=2, **options):
    """First weights and batch order that training would use. fit is replaced."""
    import train as tr

    X = np.zeros((24, 64, channels), np.float32)
    X[:, 0, 0] = np.arange(24)
    with mock.patch.object(keras.Model, "fit", autospec=True) as fit:
        if seed is None:
            tr.train_cnn_bilstm(X, np.arange(24) % 2, None, None, channels, 64,
                                epochs=ce.EPOCHS, batch_size=ce.BATCH_SIZE)
        else:
            ce.fit_model(X, np.arange(24) % 2, seed)
    model, data = fit.call_args.args[:2]
    assert fit.call_args.kwargs["epochs"] == 10
    order = [int(v) for x, _ in data for v in x.numpy()[:, 0, 0]]
    return model.get_weights(), order


def test_seed_controls_weights_and_window_order():
    (a, order_a), (b, order_b), (c, order_c) = map(fitted_with, (43, 43, 44))
    assert all(map(np.array_equal, a, b)) and order_a == order_b
    assert not all(map(np.array_equal, a, c)) and order_a != order_c
    # Every channel count sees the windows in the same order.
    assert fitted_with(43, channels=5)[1] == order_a


def test_default_seed_is_unchanged():
    (a, order_a), (b, order_b) = fitted_with(None), fitted_with(42)
    assert all(map(np.array_equal, a, b)) and order_a == order_b


# --- training input and held-out windows -------------------------------------------
def test_reduced_input_is_the_same_windows_with_fewer_channels(project):
    exp, work = project
    seen = {}

    def fit(X, y, seed):
        seen[X.shape[2]] = np.array(X), np.array(y)
        return ce.untrained_model(X, y, seed)

    for count in ce.CHANNEL_COUNTS:
        ce.run_job(exp, (42, FOLD, count), work, fit, SAME)
    for count in (5, 4):
        channels = ce.fold_channels(exp, FOLD, count)
        index = [ce.CHANNELS.index(c) for c in channels]
        np.testing.assert_array_equal(seen[count][0], seen[22][0][:, :, index])
        np.testing.assert_array_equal(seen[count][1], seen[22][1])
        # It also equals what reading only those channels would give.
        meta = inf.read_metadata(
            ce.job_folder(exp.models, (42, FOLD, count)), str(count))
        first = exp.recordings[ce.fold_split(FOLD)[0][0]]
        X, _, _ = ds.collect_training_windows(
            [first], channels, meta["mean"], meta["std"], max_windows=40)
        np.testing.assert_array_equal(X, seen[count][0][:len(X)])


def test_all_channel_counts_score_identical_windows(project):
    exp, work = project
    ids = []
    for count in ce.CHANNEL_COUNTS:
        job = (43, FOLD, count)
        assert ce.run_job(exp, job, work, ce.untrained_model) == "trained"
        assert ce.job_problems(exp, job) == []
        model, meta = inf.load_bundle(ce.job_folder(exp.models, job), str(count))
        assert model.input_shape == (None, 2560, count)
        assert meta["training"]["seed"] == 43
        ids.append({n: ce.window_ids(r) for n, r in read_predictions(
            ce.job_folder(exp.results, job) / "predictions.csv").items()})
    assert ids[0] == ids[1] == ids[2] and list(ids[0]) == ce.fold_split(FOLD)[1]


@pytest.mark.parametrize("change", ["drop", "relabel", "shift", "recording"])
def test_other_held_out_windows_are_refused(prepared, change):
    exp, _ = prepared
    predictions, _ = ce.reference_fold(exp, FOLD)
    ce.check_windows(exp, FOLD, predictions)
    rows = predictions["chb06_04.edf"]
    if change == "drop":
        rows.pop()
    elif change == "relabel":
        rows[0]["label"] = 1
    elif change == "shift":
        rows[0]["start_seconds"] += 1
    else:
        del predictions["chb06_03.edf"]
    with pytest.raises(RuntimeError, match="held-out windows differ"):
        ce.check_windows(exp, FOLD, predictions)


# --- metrics ---------------------------------------------------------------------
def test_metrics_of_a_hand_checked_example():
    """Two recordings of 60 s; one seizure at 20-40 s in the first."""
    def rows(labels, scores):
        return [{"start_seconds": 10.0 * i, "label": y, "probability": p}
                for i, (y, p) in enumerate(zip(labels, scores))]

    first = summarize(rows([0, 0, 1, 1, 0, -1], [.6, .1, .7, .2, .3, .9]),
                      [(20, 40)], 60.0, 0.5)
    second = summarize(rows([0] * 6, [.1, .8, .8, .1, .1, .1]), [], 60.0, 0.5)
    m = ce.combine([first, second])
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (6, 3, 1, 1)
    assert m["accuracy"] == pytest.approx(7 / 11)
    assert m["precision"] == pytest.approx(1 / 4)
    assert m["recall"] == pytest.approx(1 / 2)
    assert m["specificity"] == pytest.approx(6 / 9)
    assert m["f1"] == pytest.approx(2 / 6)
    assert m["roc_auc"] == pytest.approx(4 / 6)      # first recording only
    # Alarms: 0-10, 20-30 (hit) and 50-60 in the first, 10-30 in the second.
    assert m["false_alarms_per_hour"] == pytest.approx(3 / (120 / 3600))
    assert m["alarm_time_fraction"] == pytest.approx(50 / 120)
    assert (m["seizures_detected"], m["seizures_total"]) == (1, 1)


def test_margin_needs_every_seed():
    assert ce.margin_met([0.02, -0.05, -0.01])
    assert not ce.margin_met([0.10, 0.10, -0.051])
    assert not ce.margin_met([0.1, 0.1, float("nan")])


# --- output isolation and integrity ---------------------------------------------
def test_jobs_write_only_to_their_own_folders(project):
    exp, work = project
    job = (44, FOLD, 5)

    def files():
        return {p.relative_to(exp.root).as_posix(): p.read_bytes()
                for p in exp.root.rglob("*") if p.is_file()}

    before = files()
    ce.run_job(exp, job, work, ce.untrained_model, SAME)
    after = files()
    assert {n: after[n] for n in before} == before
    own = f"{ce.NAME}/seed_44/{FOLD}/channels_05/"
    assert all(n.startswith((f"models/{own}", f"results/{own}"))
               for n in after.keys() - before.keys())


@pytest.mark.parametrize("damage", ["change", "delete"])
def test_changed_earlier_output_stops_everything(project, damage):
    exp, work = project
    path = exp.reference / FOLD / "metrics.json"
    path.write_text("{}") if damage == "change" else path.unlink()
    for step in (lambda: ce.select(exp, work), lambda: ce.train_all(exp, work),
                 lambda: ce.analyze(exp), lambda: ce.plan(exp)):
        with pytest.raises(RuntimeError, match="missing or changed"):
            step()


def test_attribution_check_ignores_the_new_folder(project, monkeypatch):
    exp, _ = project
    monkeypatch.setattr(ae, "PROJECT_ROOT", exp.root)
    monkeypatch.setattr(ae.config, "MODEL_DIR", exp.root / "models")
    monkeypatch.setattr(ae.config, "RESULTS_DIR", exp.root / "results")
    listed = ae.existing_outputs()
    assert listed and not any(ce.NAME in name for name in listed)


def test_damaged_checkpoint_is_detected(project):
    exp, work = project
    job = (42, FOLD, 4)
    ce.run_job(exp, job, work, ce.untrained_model, SAME)
    assert ce.job_problems(exp, job) == []
    folder = ce.job_folder(exp.models, job)
    model = folder / "cnn_bilstm_4.keras"
    model.write_bytes(model.read_bytes()[:-1] + b"x")
    assert "damaged" in ce.job_problems(exp, job)[0]
    with pytest.raises(RuntimeError, match="damaged"):
        ce.run_job(exp, job, work, ce.untrained_model, SAME)
    reseal(folder)                       # the model's own checksum still fails
    assert ce.job_problems(exp, job) == ["model file does not match its metadata"]


def test_contradictions_behind_valid_checksums_are_detected(project):
    exp, work = project
    job = (42, FOLD, 5)
    ce.run_job(exp, job, work, ce.untrained_model, SAME)
    models, results = ce.job_folder(exp.models, job), ce.job_folder(exp.results, job)

    def problems_after(path, edit):
        original = path.read_bytes()
        content = json.loads(original)
        edit(content)
        path.write_text(json.dumps(content))
        reseal(path.parent)
        found = ce.job_problems(exp, job)
        path.write_bytes(original)
        reseal(path.parent)
        return found

    meta = models / "cnn_bilstm_5.json"
    for edit, text in (
            (lambda m: m["training"].update(seed=43), "training settings"),
            (lambda m: m["training"].update(epochs=11), "training settings"),
            (lambda m: m.update(threshold=0.4), "threshold"),
            (lambda m: m["channels"].reverse(), "channels differ"),
            (lambda m: m["mean"].__setitem__(0, 1.0), "normalization")):
        assert any(text in p for p in problems_after(meta, edit)), text
    found = problems_after(
        results / "metrics.json", lambda m: m["chb06_04.edf"].update(recall=1.0))
    assert found == ["chb06_04.edf: metrics do not match the predictions"]
    assert ce.job_problems(exp, job) == []


# --- resume -----------------------------------------------------------------------
def test_interrupted_job_is_resumed(project):
    exp, work = project
    job, calls = (42, "val_chb06_09", 5), []

    def fit(X, y, seed):
        calls.append("fit")
        return ce.untrained_model(X, y, seed)

    def stop(*args):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ce.run_job(exp, job, work, stop, SAME)
    assert not ce.job_folder(exp.models, job).exists()
    with pytest.raises(KeyboardInterrupt):
        ce.run_job(exp, job, work, fit, stop)
    assert ce.job_folder(exp.models, job).exists()      # the model is kept
    assert not ce.job_folder(exp.results, job).exists()
    assert ce.run_job(exp, job, work, fit, SAME) == "scored"
    assert ce.run_job(exp, job, work, fit, SAME) == "skipped"
    assert calls == ["fit"]


def test_lost_or_damaged_training_windows_are_rebuilt(prepared, tmp_path):
    exp, work = prepared
    X, y = ce.fold_windows(exp, FOLD, tmp_path)           # nothing stored yet
    expected = np.array(ce.fold_windows(exp, FOLD, work)[0])
    np.testing.assert_array_equal(X, expected)
    del X
    damaged = np.load(tmp_path / f"{FOLD}.npy", mmap_mode="r+")
    damaged[0, 0, 0] += 1
    damaged.flush()
    del damaged
    np.testing.assert_array_equal(
        ce.fold_windows(exp, FOLD, tmp_path)[0], expected)


def test_train_runs_only_unfinished_jobs_in_child_processes(project, monkeypatch):
    exp, work = project
    done = (43, FOLD, 22)
    ce.run_job(exp, done, work, ce.untrained_model, SAME)
    monkeypatch.setattr(ae, "keep_awake", lambda: None)
    monkeypatch.setattr(ae, "resource_problem", lambda folder: None)
    started, codes = [], iter([0] * 10 + [7])

    def run(command):
        assert command[3] == "job" and command[4:6] == ["--work-dir", str(work)]
        started.append(tuple(command[-3:]))
        return mock.Mock(returncode=next(codes))

    monkeypatch.setattr(ce.subprocess, "run", run)
    assert ce.train_all(exp, work, [43]) == 7             # stops at a failure
    expected = [tuple(map(str, j)) for j in ce.jobs([43]) if j != done]
    assert started == expected and len(started) == 11

    monkeypatch.setattr(ae, "resource_problem", lambda folder: "no memory")
    assert ce.train_all(exp, work) == 3 and len(started) == 11


def test_training_needs_a_channel_selection(project, monkeypatch):
    exp, work = project
    shutil.rmtree(ce.selection_folder(exp, FOLD))
    monkeypatch.setattr(ce.subprocess, "run", lambda *a: pytest.fail("started"))
    with pytest.raises(RuntimeError, match="Run select first"):
        ce.train_all(exp, work)


# --- final test recordings ------------------------------------------------------
@pytest.mark.parametrize("name", ["chb06_13.edf", "CHB06_24.EDF", "chb06_16.edf.gz"])
def test_final_test_recordings_are_always_refused(tmp_path, name):
    stand_in = tmp_path / name             # not the real recording
    stand_in.write_bytes(b"0")
    with pytest.raises(PermissionError, match="final test"):
        with ce.only_recordings([stand_in]):
            pass
    with ce.only_recordings(), pytest.raises(PermissionError, match="final test"):
        open(stand_in, "rb")


def test_final_test_recordings_are_never_part_of_the_experiment(monkeypatch, tmp_path):
    names = [*ce.DEVELOPMENT, *ds.FINAL_TEST_RECORDINGS]
    monkeypatch.setattr(ce.ep, "discover_edf_files",
                        lambda root=None: [tmp_path / n for n in names])
    assert sorted(ce.real_experiment().recordings) == list(ce.DEVELOPMENT)


def test_every_command_starts_with_all_recordings_blocked(monkeypatch, tmp_path):
    stand_in = tmp_path / "chb06_01.edf"
    stand_in.write_bytes(b"0")
    monkeypatch.setattr(ce, "real_experiment", lambda: None)
    for step in ("plan", "validate", "analyze"):
        monkeypatch.setattr(ce, step, lambda exp: open(stand_in, "rb"))
        with pytest.raises(PermissionError, match="may not be read"):
            ce.main([step])
    open(stand_in, "rb").close()           # the guard ends with the command


# --- tables ----------------------------------------------------------------------
def table(exp, name):
    with open(exp.results / f"{name}.csv", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_tables_need_36_valid_results_and_hold_known_values(project, tmp_path):
    exp, shared = project
    # Windows cannot overwrite job files that this process has mapped before.
    work = tmp_path / "work"
    work.mkdir()
    for path in shared.glob("val_*.npy"):
        shutil.copy(path, work)
    levels = {22: 0.9, 5: 0.88, 4: 0.6}
    score = fake_score(levels)
    for job in ce.jobs():
        if job != (44, FOLD, 4):
            ce.run_job(exp, job, work, ce.untrained_model, score)
    with pytest.raises(RuntimeError, match="1 results are missing or invalid"):
        ce.analyze(exp)
    assert not list(exp.results.glob("*.csv"))

    ce.run_job(exp, (44, FOLD, 4), work, ce.untrained_model, score)
    ce.analyze(exp)
    assert len(table(exp, "metrics_by_recording")) == 9 * 9
    assert len(table(exp, "metrics_by_fold")) == 36
    by_seed = table(exp, "metrics_by_seed")
    assert len(by_seed) == 9 and {r["seizures_total"] for r in by_seed} == {"7"}

    summary = {(r["channels"], r["metric"]): r for r in table(exp, "summary")}
    assert len(summary) == 3 * len(ce.METRICS)
    for count, level in levels.items():
        row = summary[str(count), "roc_auc"]
        assert float(row["mean"]) == pytest.approx(level, abs=0.02)
        assert float(row["sd"]) == pytest.approx(0)
    change = {(r["channels"], r["scope"]): r
              for r in table(exp, "roc_auc_vs_22_channels")}
    assert len(change) == 2 * 5
    for count, met in (("5", "True"), ("4", "False")):
        row = change[count, "all"]
        assert row["margin_met_in_every_seed"] == met
        assert float(row["mean"]) == pytest.approx(
            float(summary[count, "roc_auc"]["mean"])
            - float(summary["22", "roc_auc"]["mean"]))
    selected = table(exp, "selected_channels")
    assert len(selected) == 8
    assert all(len(r["selected"].split()) == int(r["channels"]) for r in selected)
    assert len(table(exp, "reproduction_check")) == 9
