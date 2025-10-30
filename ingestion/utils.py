from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import pandas as pd


logger = logging.getLogger(__name__)


def ensure_directory(path: Path | str) -> Path:
    """
    Ensure the target directory exists and return it as a Path.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_parquet(df: pd.DataFrame, filepath: Path | str) -> Path:
    """
    Persist a dataframe to parquet, creating parent directories as needed.
    """
    path = Path(filepath)
    if df.empty:
        logger.warning("Attempting to write empty DataFrame to %s; skipping.", path)
        return path
    ensure_directory(path.parent)
    df.to_parquet(path, index=False)
    logger.info("Wrote %s rows to %s", len(df), path)
    return path


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise column names to snake_case for downstream compatibility.
    """
    df = df.copy()
    df.columns = [
        (
            column.strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("/", "_")
        )
        for column in df.columns
    ]
    return df


def explode_multiindex(
    df: pd.DataFrame, index_names: Iterable[str] | None = None
) -> pd.DataFrame:
    """
    Reset multi-index columns that appear in some TrendReq responses.
    """
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    df = df.copy()
    index_names = list(index_names or [])
    df.columns = ["_".join(filter(None, map(str, col))).strip("_") for col in df.columns]
    if index_names:
        df = df.reset_index(names=index_names)
    return df
