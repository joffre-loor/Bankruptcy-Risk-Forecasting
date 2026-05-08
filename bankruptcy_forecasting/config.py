from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    data_path: Path
    output_dir: Path = Path("artifacts/runs/latest/outputs")
    model_dir: Path = Path("artifacts/runs/latest/models")
    processed_dir: Path = Path("data/processed")
    window_size: int = 5
    n_clusters: int = 4
    split_strategy: str = "temporal"
    train_end_year: int = 2011
    validation_end_year: int = 2014
    test_size: float = 0.2
    validation_size: float = 0.2
    random_state: int = 439
    top_features: int = 12
    feature_selection_method: str = "ensemble"
    correlation_threshold: float | None = None
    train_negative_ratio: float | None = None
    train_negative_company_cap: int | None = None
    alive_company_ratio: float | None = None
    bagging_estimators: int = 7
    bagging_negative_ratio: float = 3.0
    max_companies: int | None = None
