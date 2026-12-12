"""NeuroSelect Phase 4 channel selection, one run per evaluation fold.

Usage:
    python scripts/select_electrodes.py [--overwrite]

For every fold from dataset.build_evaluation_folds(), channels are ranked on
that fold's TRAINING recordings only, using the same filtered and normalized
windows the model is trained on. The held-out recordings are never read.

Labels come from the CHB-MIT summary file. Unannotated periods are treated as
background: a weak-labeling assumption, not clinically verified normal EEG.

Writes results/chb06_detection/<fold>/:
    selected_channels.json, electrode_ranking.csv, electrode_importance.png
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config  # noqa: E402
import dataset as ds  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="NeuroSelect channel selection")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing selection of this experiment")
    args = parser.parse_args()

    edf_files = ds.discover_dataset()
    if not edf_files:
        print(f"NO REAL EDF DATASET FOUND under {config.RAW_DATA_DIR}")
        return 1

    channels = ds.common_channels_across(edf_files)
    if len(channels) != 22:
        print(f"Expected 22 common bipolar derivations, found {len(channels)}.")
        return 2

    folds = ds.build_evaluation_folds(edf_files)
    outputs = [config.EXPERIMENT_RESULTS_DIR / f["name"] for f in folds]

    existing = [o for o in outputs if (o / "selected_channels.json").is_file()]
    if existing and not args.overwrite:
        print(f"Selection already exists in {existing[0]}. "
              "Use --overwrite to replace it.")
        return 3

    for fold, out_dir in zip(folds, outputs):
        print(f"\nFOLD {fold['name']}")
        print(f"  training recordings : {[f.name for f in fold['train']]}")
        print(f"  held out (not read) : "
              f"{[fold['test'].name] + [f.name for f in fold['background_test']]}")
        ranked, top5, top4 = ds.calculate_training_channel_ranking(
            fold["train"], channels, out_dir
        )
        for rank, (name, score) in enumerate(ranked, start=1):
            print(f"  {rank:>2}. {name:<9} {score:.4f}"
                  f"{'  <- top 5' if name in top5 else ''}")
        print(f"  TOP 5: {top5}\n  TOP 4: {top4}")
        print(f"  saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
