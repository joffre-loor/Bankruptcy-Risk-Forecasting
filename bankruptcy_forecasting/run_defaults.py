from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data/american_bankruptcy.csv"
DEFAULT_RANDOM_STATE = 439

MAIN_RUN_NAME = "early_warning_current"
DISTRESS_RUN_NAME = "temporal_balanced_companies_ratio002_practical"
REPORT_DIR = PROJECT_ROOT / "artifacts/report"
DIAGNOSTIC_DIR = PROJECT_ROOT / "artifacts/predictor_diagnostics"


@dataclass(frozen=True)
class RunPaths:
    output_dir: Path
    model_dir: Path
    processed_dir: Path


def default_run_paths(run_name: str) -> RunPaths:
    return RunPaths(
        output_dir=PROJECT_ROOT / "artifacts/runs" / run_name / "outputs",
        model_dir=PROJECT_ROOT / "artifacts/runs" / run_name / "models",
        processed_dir=PROJECT_ROOT / f"data/processed_{run_name}",
    )
