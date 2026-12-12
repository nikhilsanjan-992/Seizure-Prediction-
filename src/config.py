"""NeuroSelect project configuration."""

from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset paths (preserve exact folder casing)
DATA_DIR = PROJECT_ROOT / "Data"
RAW_DATA_DIR = DATA_DIR / "Raw"
PROCESSED_DATA_DIR = DATA_DIR / "Processed"

MODEL_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
METRICS_DIR = RESULTS_DIR / "metrics"

# Outputs of the CHB06 seizure-DETECTION experiment. They are kept apart from
# results/metrics, results/plots and models/*.keras, whose provenance is
# synthetic (see results/LEGACY_ARTIFACTS.md).
EXPERIMENT_NAME = "chb06_detection"
EXPERIMENT_MODEL_DIR = MODEL_DIR / EXPERIMENT_NAME
EXPERIMENT_RESULTS_DIR = RESULTS_DIR / EXPERIMENT_NAME

# Outputs of the follow-up experiment on more chb06 recordings.
IMPROVED_MODEL_DIR = MODEL_DIR / "chb06_improved"
IMPROVED_RESULTS_DIR = RESULTS_DIR / "chb06_improved"

BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

REQUIRED_DIRS = [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    PLOTS_DIR,
    METRICS_DIR,
]

# Create output directories if they do not exist.
for directory in REQUIRED_DIRS:
    directory.mkdir(parents=True, exist_ok=True)
