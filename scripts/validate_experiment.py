"""NeuroSelect Phase 7: independent re-check of the Phase 6 experiment.

Usage:
    python scripts/validate_experiment.py

Nothing is trained and nothing is assumed "by design". Each check recomputes
a value from the raw EDF files or the saved per-window predictions:

    data          SHA-256 of every recording vs PhysioNet
    folds         held-out recordings never appear in training
    labels        saved labels equal labels derived again from the summary file
    metrics       saved metrics equal metrics recomputed from predictions
    normalization saved mean/std equal statistics of the training recording
    selection     re-running the ranking on the training recording gives the
                  saved top 5 / top 4, and the models use those channels
    models        model files match their metadata

Writes results/chb06_detection/validation.json.
Exit codes: 0 all checks pass, 1 nothing to validate, 2 at least one failure.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from run_experiment import PROJECT_ROOT, read_predictions, summarize

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config  # noqa: E402
import dataset as ds  # noqa: E402
import eeg_pipeline as ep  # noqa: E402
import inference as inf  # noqa: E402
import validation as v  # noqa: E402

RESULTS = config.EXPERIMENT_RESULTS_DIR
MODELS = config.EXPERIMENT_MODEL_DIR


def same_metrics(a: dict, b: dict) -> bool:
    """Compare two metric dictionaries after a JSON round trip."""
    def close(x, y):
        if isinstance(x, dict):
            return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
        if isinstance(x, list):
            return len(x) == len(y) and all(map(close, x, y))
        if isinstance(x, float) and isinstance(y, (int, float)):
            return abs(x - y) < 1e-9
        return x == y
    return close(json.loads(json.dumps(a)), json.loads(json.dumps(b)))


def main() -> int:
    stored_config = v.load_json(RESULTS / "experiment_config.json")
    stored_metrics = v.load_json(RESULTS / "metrics.json")
    if stored_config is None or stored_metrics is None:
        print(f"Nothing to validate in {RESULTS}. Run run_experiment.py first.")
        return 1

    checks: dict[str, bool] = {}

    def check(name, passed):
        checks[name] = bool(passed)
        print(f"  {'PASS' if passed else 'FAIL'}  {name}", flush=True)

    files = ds.discover_dataset()
    for path in files:
        check(f"data: {path.name} matches PhysioNet",
              inf.sha256_file(path) == ds.PHYSIONET_SHA256.get(path.name))

    folds = ds.build_evaluation_folds(files)
    check("folds: stored folds equal the current folds",
          [f["name"] for f in folds] == [f["name"] for f in stored_config["folds"]])

    recordings = {}
    for path in files:
        raw = ep.load_edf(path)
        sfreq = float(raw.info["sfreq"])
        starts = ds.window_starts(raw.n_times, sfreq)
        recordings[path.name] = {
            "starts": starts / sfreq,
            "labels": ds.label_starts(starts, sfreq, ds._get_intervals(raw, path)),
            "duration": raw.n_times / sfreq,
        }
        raw.close()

    for fold in folds:
        name = fold["name"]
        held_out = [fold["test"], *fold["background_test"]]
        overlap = v.check_split_overlap(
            [f.name for f in fold["train"]], [], [f.name for f in held_out]
        )
        check(f"{name}: no recording is both trained on and tested",
              overlap["status"] == "PASS")

        selection = v.load_json(RESULTS / name / "selected_channels.json")
        with tempfile.TemporaryDirectory() as directory:
            _, top5, top4 = ds.calculate_training_channel_ranking(
                fold["train"], ds.EXPECTED_BIPOLAR_CHANNELS, directory
            )
        check(f"{name}: selection is reproduced from training data only",
              (top5, top4) == (selection["top_5"], selection["top_4"]))

        mean, std, _ = ds.compute_training_stats(
            fold["train"], ds.EXPECTED_BIPOLAR_CHANNELS
        )
        position = {c: i for i, c in enumerate(ds.EXPECTED_BIPOLAR_CHANNELS)}

        expected = {"22": ds.EXPECTED_BIPOLAR_CHANNELS, "5": top5, "4": top4}
        for config_id, channels in expected.items():
            label = f"{name} {config_id} ch"
            _, meta = inf.load_bundle(MODELS / name, config_id)
            index = [position[c] for c in meta["channels"]]
            check(f"{label}: model uses the selected channels in order",
                  meta["channels"] == list(channels))
            check(f"{label}: normalization equals training statistics",
                  np.allclose(meta["mean"], mean[index], rtol=1e-9, atol=1e-18)
                  and np.allclose(meta["std"], std[index], rtol=1e-9))
            check(f"{label}: bundle records the training recordings",
                  meta["training"]["recordings"] == [f.name for f in fold["train"]])

            predictions = read_predictions(
                RESULTS / name / f"predictions_{config_id}.csv"
            )
            check(f"{label}: every held-out window was scored once",
                  set(predictions) == {f.name for f in held_out} and all(
                      np.array_equal([r["start_seconds"] for r in rows],
                                     recordings[rec]["starts"])
                      for rec, rows in predictions.items()))
            check(f"{label}: labels match the CHB-MIT summary", all(
                np.array_equal([r["label"] for r in rows],
                               recordings[rec]["labels"])
                for rec, rows in predictions.items()))
            check(f"{label}: metrics are reproduced from predictions", all(
                same_metrics(
                    summarize(rows, fold["seizures"][rec],
                              recordings[rec]["duration"], meta["threshold"]),
                    stored_metrics[config_id][name][rec])
                for rec, rows in predictions.items()))

    passed = sum(checks.values())
    (RESULTS / "validation.json").write_text(json.dumps({
        "passed": passed, "total": len(checks), "checks": checks,
        "not_covered": [
            "subject-independent generalization (one subject only)",
            "clinical validity of unannotated periods used as background",
        ],
    }, indent=2), encoding="utf-8")
    print(f"\n{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 2


if __name__ == "__main__":
    sys.exit(main())
