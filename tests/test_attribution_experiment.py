"""Attribution experiment: design, leakage, step counting, resume, analysis.

No model is trained here. A stub replaces the CNN-BiLSTM where a training run
is needed, and candidate windows are made-up start times.
"""

import hashlib
import itertools
import json
import subprocess
import sys

import numpy as np
import pytest

import dataset as ds
import run_attribution_experiment as ae

SEIZURE_EVENTS = {"chb06_01.edf": [15, 16, 16], "chb06_04.edf": [21, 21],
                  "chb06_09.edf": [17], "chb06_10.edf": [13]}


def candidates(name):
    seizure, start = [], 1001
    for count in SEIZURE_EVENTS.get(name, []):
        seizure.append(list(range(start, start + count)))
        start += 1000
    return {"background": list(range(10000, 10000 + 5 * 2639, 5)),
            "seizure": seizure}


def chosen(set_name, seed=42):
    sets = ae.training_sets()
    return ae.select_windows({n: candidates(n) for n in sets[set_name]["train"]},
                             seed, list(sets).index(set_name))


# --- design ---------------------------------------------------------------
def test_eight_conditions_and_twelve_jobs_per_seed():
    assert len(set(ae.CONDITIONS.values())) == 8
    assert ae.CONDITIONS["C1"] == ("single", 840, 1050)
    assert ae.CONDITIONS["C8"] == ("multi", 2520, 3150)
    assert len(ae.jobs()) == 36 and len(ae.jobs([42])) == 12


def test_no_training_set_contains_its_validation_or_final_test_recordings():
    for item in ae.training_sets().values():
        train, validation = set(item["train"]), set(item["validation"])
        assert not train & validation
        assert not (train | validation) & set(ds.FINAL_TEST_RECORDINGS)


def test_every_prediction_set_scores_each_recording_once_without_leakage():
    sets = ae.training_sets()
    for diversity, count in (("single", 2), ("multi", 1)):
        options = ae.prediction_sets(diversity)
        assert len(options) == count
        for source in options.values():
            scored = []
            for fold, name in source.items():
                assert fold in sets[name]["folds"]
                assert not set(ds.DEVELOPMENT_FOLDS[fold]) & set(sets[name]["train"])
                scored += ds.DEVELOPMENT_FOLDS[fold]
            assert len(scored) == len(set(scored)) == 9


# --- sampling -------------------------------------------------------------
@pytest.mark.parametrize("set_name", list(ae.training_sets()))
def test_window_selection(set_name):
    item = ae.training_sets()[set_name]
    rows = chosen(set_name)
    small = [r for r in rows if r["in_840"]]
    ae.check_selection(rows, item, 2520)
    ae.check_selection(small, item, 840)

    for part, size in ((rows, 2520), (small, 840)):
        per_recording = [sum(r["recording"] == n for r in part)
                         for n in item["train"]]
        assert per_recording == [size // len(item["train"])] * len(item["train"])
        # Every available seizure is represented, as evenly as possible.
        events = {(n, e): 0 for n in item["train"]
                  for e in range(1, len(SEIZURE_EVENTS.get(n, [])) + 1)}
        for r in part:
            if r["label"]:
                events[(r["recording"], r["seizure_event"])] += 1
        assert min(events.values()) >= 1
        for n in item["train"]:
            counts = [v for k, v in events.items() if k[0] == n]
            assert not counts or max(counts) - min(counts) <= 1


def test_selection_repeats_for_a_seed_and_changes_between_seeds():
    assert chosen("multi_val_chb06_04") == chosen("multi_val_chb06_04")
    assert chosen("multi_val_chb06_04") != chosen("multi_val_chb06_04", seed=43)


def test_check_selection_refuses_leaks_and_duplicates():
    item = ae.training_sets()["multi_val_chb06_04"]
    rows = chosen("multi_val_chb06_04")
    leaked = [dict(r) for r in rows]
    for r in leaked:
        if r["recording"] == "chb06_02.edf":
            r["recording"] = "chb06_03.edf"     # validated in this fold
    with pytest.raises(ValueError):
        ae.check_selection(leaked, item, 2520)
    with pytest.raises(ValueError):
        ae.check_selection(rows[:-1] + rows[:1], item, 2520)


# --- training steps -------------------------------------------------------
@pytest.mark.parametrize("size, passes", [(840, 30), (2520, 10)])
def test_exact_number_of_full_batches(size, passes):
    batches = list(ae.batch_indices(size, 3150, 42))
    assert len(batches) == 3150 and {len(b) for b in batches} == {8}
    assert set(np.bincount(np.concatenate(batches))) == {passes}
    first_pass = np.concatenate(batches[:size // 8])
    assert sorted(first_pass) == list(range(size))
    # A 1,050-step run would see exactly the first 1,050 batches of this run.
    assert all(np.array_equal(a, b) for a, b in
               zip(ae.batch_indices(size, 1050, 42), batches))


class StubModel:
    def __init__(self):
        self.calls = []

    def train_on_batch(self, x, y, class_weight, return_dict):
        self.calls.append((len(x), len(y), class_weight))
        return {"loss": 0.5}

    def reset_metrics(self):
        pass


def test_both_checkpoints_come_from_one_uninterrupted_run():
    model, saved = StubModel(), []
    X, y = np.zeros((840, 2, 1), np.float32), np.zeros(840, np.int64)
    ae.train_steps(model, X, y, 42, {0: 0.5, 1: 30.0},
                   lambda step: saved.append((step, len(model.calls))))
    assert saved == [(1050, 1050), (3150, 3150)]
    assert len(model.calls) == 3150
    assert {c[:2] for c in model.calls} == {(8, 8)}
    assert all(c[2] == {0: 0.5, 1: 30.0} for c in model.calls)


def test_class_weights_are_equal_for_both_window_counts():
    from train import compute_class_weights

    weights = [compute_class_weights(np.r_[np.ones(p), np.zeros(n - p)])
               for n, p in ae.WINDOWS.items()]
    assert weights[0] == pytest.approx(weights[1])
    assert weights[0][1] == pytest.approx(30.0)


def test_seed_controls_first_weights_and_optimizer_is_fixed():
    a, b, c = (ae.new_model(s) for s in (42, 42, 43))
    assert all(np.array_equal(x, y) for x, y in zip(a.get_weights(), b.get_weights()))
    assert any(not np.array_equal(x, y)
               for x, y in zip(a.get_weights(), c.get_weights()))
    settings = a.optimizer.get_config()
    assert settings["name"] == "adam"
    assert settings["learning_rate"] == pytest.approx(1e-3)


# --- interruption and resume ----------------------------------------------
@pytest.fixture
def folders(monkeypatch, tmp_path):
    monkeypatch.setattr(ae, "MODELS", tmp_path / "models")
    monkeypatch.setattr(ae, "RESULTS", tmp_path / "results")
    return tmp_path


JOB = (42, "single_chb06_01", 840)


class Work:
    """Stub training and scoring that can be interrupted half-way."""

    def __init__(self):
        self.trained = self.scored = 0
        self.stop_training = self.stop_scoring = False

    def train(self, job, stage, work_dir):
        self.trained += 1
        (stage / "steps_1050.txt").write_text(f"run {self.trained}")
        if self.stop_training:
            raise KeyboardInterrupt
        (stage / "steps_3150.txt").write_text(f"run {self.trained}")
        return {"run_id": str(self.trained)}

    def score(self, job, models, stage):
        self.scored += 1
        (stage / "a.txt").write_text("a")
        if self.stop_scoring:
            raise KeyboardInterrupt
        (stage / "b.txt").write_text("b")
        return {}

    def run(self, tmp_path):
        return ae.run_job(JOB, tmp_path, self.train, self.score)


def test_interrupted_training_is_invisible_and_restarts_from_zero(folders):
    work = Work()
    work.stop_training = True
    with pytest.raises(KeyboardInterrupt):
        work.run(folders)
    assert not ae.is_complete(ae.job_folder(ae.MODELS, JOB))

    work.stop_training = False
    assert work.run(folders) == "trained"
    final = ae.job_folder(ae.MODELS, JOB)
    texts = {p.read_text() for p in final.glob("steps_*.txt")}
    assert texts == {"run 2"}                  # never mixes two runs


def test_interrupted_scoring_keeps_the_trained_models(folders):
    work = Work()
    work.stop_scoring = True
    with pytest.raises(KeyboardInterrupt):
        work.run(folders)
    work.stop_scoring = False
    assert work.run(folders) == "scored"
    assert work.run(folders) == "skipped"
    assert (work.trained, work.scored) == (1, 2)


def test_damaged_or_existing_output_is_never_replaced(folders):
    work = Work()
    work.run(folders)
    target = ae.job_folder(ae.RESULTS, JOB) / "a.txt"
    target.write_text("changed")
    with pytest.raises(RuntimeError, match="damaged"):
        work.run(folders)
    assert target.read_text() == "changed"

    stage = ae.staging_folder(ae.MODELS, JOB)
    with pytest.raises(FileExistsError):
        ae.commit(stage, ae.job_folder(ae.MODELS, JOB), {})


# --- checksums on every platform --------------------------------------------
WINDOWS_TEXT, LINUX_TEXT = b"a,b\r\n1,2\r\n", b"a,b\n1,2\n"


@pytest.mark.parametrize("hashed", [WINDOWS_TEXT, LINUX_TEXT])
def test_checksum_ignores_line_endings_but_not_content(tmp_path, hashed):
    digest = hashlib.sha256(hashed).hexdigest()
    path = tmp_path / "predictions.csv"
    for content, expected in (
            (WINDOWS_TEXT, True), (LINUX_TEXT, True),
            (b"a,b\n1,3\n", False), (b"a,b\r\n1,3\r\n", False),
            (b"a,b\n1,2", False), (b"a,b\n1,2 \n", False), (b"", False)):
        path.write_bytes(content)
        assert ae.matches_checksum(path, digest) is expected, content


def test_binary_files_must_match_exactly(tmp_path):
    path = tmp_path / "model.keras"
    path.write_bytes(WINDOWS_TEXT)
    digest = hashlib.sha256(WINDOWS_TEXT).hexdigest()
    assert ae.matches_checksum(path, digest)
    path.write_bytes(LINUX_TEXT)
    assert not ae.matches_checksum(path, digest)


def test_changed_added_or_missing_earlier_output_is_refused(monkeypatch, tmp_path):
    models, results = tmp_path / "models", tmp_path / "results"
    (results / ae.NAME).mkdir(parents=True)
    models.mkdir()
    monkeypatch.setattr(ae, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ae, "RESULTS", results / ae.NAME)
    monkeypatch.setattr(ae.config, "MODEL_DIR", models)
    monkeypatch.setattr(ae.config, "RESULTS_DIR", results)
    table = results / "old.csv"
    table.write_bytes(WINDOWS_TEXT)
    (results / ae.NAME / "existing_outputs.json").write_text(
        json.dumps(ae.existing_outputs()))

    table.write_bytes(LINUX_TEXT)              # same file in a Linux checkout
    assert ae.verify_existing_outputs() == 1
    (models / "new.json").write_text("{}")
    with pytest.raises(RuntimeError, match="changed"):
        ae.verify_existing_outputs()
    (models / "new.json").unlink()
    table.write_bytes(b"a,b\n1,3\n")
    with pytest.raises(RuntimeError, match="changed"):
        ae.verify_existing_outputs()
    table.unlink()
    with pytest.raises(RuntimeError, match="changed"):
        ae.verify_existing_outputs()


def test_saved_outputs_match_their_checksums():
    """The real files in the repository: CRLF on Windows, LF on Linux (CI)."""
    for root in (ae.MODELS, ae.RESULTS):
        assert all(ae.is_complete(ae.job_folder(root, job)) for job in ae.jobs())
    earlier = json.loads((ae.RESULTS / "existing_outputs.json").read_text("utf-8"))
    changed = [name for name, digest in earlier.items()
               if not ae.matches_checksum(ae.PROJECT_ROOT / name, digest)]
    assert len(earlier) == 102 and not changed


def test_planning_files_are_never_replaced(tmp_path):
    ae.write_once(tmp_path / "x.json", "1")
    ae.write_once(tmp_path / "x.json", "1")
    with pytest.raises(RuntimeError):
        ae.write_once(tmp_path / "x.json", "2")


def test_low_memory_stops_before_a_job(monkeypatch, tmp_path):
    monkeypatch.setattr(ae, "memory_mb", lambda: {"free": 700, "commit_free": 9000})
    assert "700 MB of RAM free" in ae.resource_problem(tmp_path)
    monkeypatch.setattr(ae, "memory_mb", lambda: {"free": 9000, "commit_free": 2000})
    assert "page file" in ae.resource_problem(tmp_path)
    monkeypatch.setattr(ae, "memory_mb", lambda: {"free": 9000, "commit_free": 9000})
    assert ae.resource_problem(tmp_path) is None


# --- final test recordings --------------------------------------------------
def test_final_test_recordings_cannot_be_opened(tmp_path):
    """Run in a child process, because an audit hook cannot be removed."""
    fake = tmp_path / ds.FINAL_TEST_RECORDINGS[0]   # not the real recording
    fake.write_bytes(b"0")
    allowed = tmp_path / "chb06_01.edf"
    allowed.write_bytes(b"0")
    code = (
        "import sys; sys.path[:0] = sys.argv[3:]\n"
        "import run_attribution_experiment as ae\n"
        "sys.addaudithook(ae.block_final_test)\n"
        "open(sys.argv[2], 'rb').close()\n"
        "try: open(sys.argv[1], 'rb')\n"
        "except PermissionError: print('blocked')\n")
    root = ae.PROJECT_ROOT
    out = subprocess.run(
        [sys.executable, "-c", code, str(fake), str(allowed),
         str(root / "scripts"), str(root / "src")],
        capture_output=True, text=True, check=True)
    assert out.stdout.strip().endswith("blocked")


# --- analysis ---------------------------------------------------------------
def test_effects_recover_known_values():
    levels = list(itertools.product(range(2), repeat=3))
    additive = {(d, w, s): 0.5 + 0.2 * d + 0.1 * w + 0.05 * s for d, w, s in levels}
    out = ae.factorial_effects(additive)
    for factor, size in (("diversity", 0.2), ("windows", 0.1), ("steps", 0.05)):
        assert out[f"main_{factor}"] == pytest.approx(size)
        assert out[f"contribution_{factor}"] == pytest.approx(size)
    assert all(out[k] == pytest.approx(0) for k in out if k.startswith("interaction"))

    both = {(d, w, s): 0.4 * d * w for d, w, s in levels}
    out = ae.factorial_effects(both)
    assert out["interaction_diversity_x_windows"] == pytest.approx(0.4)
    assert out["main_diversity"] == pytest.approx(0.2)

    rng = np.random.default_rng(0)
    out = ae.factorial_effects({k: rng.random() for k in levels})
    assert sum(out[f"contribution_{f}"] for f in ae.FACTORS) == pytest.approx(
        out["total_C8_minus_C1"])


def test_analysis_end_to_end_on_made_up_metrics(folders, monkeypatch):
    """Made-up scores: ROC-AUC is 0.6, plus 0.3 for multi-recording training."""
    import csv

    monkeypatch.setattr(ae, "verify_existing_outputs", lambda: 0)

    def score(job, models, stage):
        item = ae.training_sets()[job[1]]
        for step in ae.STEPS:
            (stage / f"steps_{step}").mkdir()
            metrics = {}
            for name in item["validation"]:
                events = len(SEIZURE_EVENTS.get(name, []))
                metrics[name] = {
                    "confusion_matrix": {"tn": 90, "fp": 10, "fn": events,
                                         "tp": events},
                    "hours": 4.0, "false_alarms": 8, "alarm_seconds": 144.0,
                    "seizures_detected": events, "seizures_total": events,
                    "roc_auc": (0.9 if item["diversity"] == "multi" else 0.6)
                    if events else None,
                }
            (stage / f"steps_{step}" / "metrics.json").write_text(json.dumps(metrics))
        return {}

    with pytest.raises(RuntimeError, match="not finished"):
        ae.analyze()
    for job in ae.jobs():
        ae.run_job(job, folders, lambda *a: {}, score)
    ae.analyze()

    with open(ae.RESULTS / "effects.csv", encoding="utf-8") as file:
        effects = {(r["scope"], r["metric"], r["effect"]): r
                   for r in csv.DictReader(file)}
    for scope in ("all", *ds.DEVELOPMENT_FOLDS):
        row = effects[(scope, "roc_auc", "main_diversity")]
        assert float(row["mean"]) == pytest.approx(0.3)
        assert float(row["sd"]) == pytest.approx(0)
        assert all(float(row[f"seed_{s}"]) == pytest.approx(0.3) for s in ae.SEEDS)
    with open(ae.RESULTS / "metrics_by_condition.csv", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["scope"] == "all"]
    assert len(rows) == 3 * (4 * 2 + 4)
    assert {r["seizures_total"] for r in rows} == {"7"}
    assert {float(r["false_alarms_per_hour"]) for r in rows} == {2.0}
