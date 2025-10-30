from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from ingestion.utils import ensure_directory
from models.features import TARGET_COLUMN, assemble_nowcast_features
from models.pipelines import (
    BaselinePersistenceModel,
    NowcastResult,
    train_random_forest_nowcast,
    train_ridge_nowcast,
)

logger = logging.getLogger(__name__)


def _latest_file(directory: Path, pattern: str = "*.parquet") -> Optional[Path]:
    files = sorted(directory.glob(pattern))
    if not files:
        return None
    return files[-1]


def _load_parquet(path: Path) -> pd.DataFrame:
    if not path or not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    return pd.read_parquet(path)


def run_nowcast_training(
    raw_root: Path = Path("data/raw"),
    processed_root: Path = Path("data/processed"),
    meta_root: Path = Path("data/meta"),
) -> None:
    """
    Assemble features from the freshest raw data and train baseline / ML nowcast models.
    """
    flutracking_path = _latest_file(raw_root / "flutracking")
    trends_path = _latest_file(raw_root / "google_trends")

    if not flutracking_path:
        raise RuntimeError("No FluTracking parquet file found. Run scripts/update_data.py first.")

    flutracking_df = _load_parquet(flutracking_path)
    trends_df = _load_parquet(trends_path) if trends_path else None

    features = assemble_nowcast_features(flutracking_df, trends_df)
    feature_cols = [col for col in features.columns if col not in {"date", TARGET_COLUMN}]

    baseline = BaselinePersistenceModel()
    baseline_preds = baseline.predict(features)
    baseline_metrics = {
        "mae": float((features.loc[baseline_preds.index, TARGET_COLUMN] - baseline_preds).abs().mean()),
    }

    ridge_result: NowcastResult = train_ridge_nowcast(features, feature_cols)
    rf_result: NowcastResult = train_random_forest_nowcast(features, feature_cols)

    ensure_directory(processed_root)
    processed_path = processed_root / "nowcast_features.parquet"
    features.to_parquet(processed_path, index=False)
    logger.info("Wrote features to %s", processed_path)

    results = {
        "baseline": baseline_metrics,
        ridge_result.model_name: ridge_result.metrics,
        rf_result.model_name: rf_result.metrics,
    }

    ensure_directory(meta_root)
    metrics_path = meta_root / "nowcast_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Stored evaluation metrics at %s", metrics_path)
