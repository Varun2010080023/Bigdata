from __future__ import annotations

import io
import logging
from datetime import datetime
from typing import Optional

import pandas as pd
import requests

from ingestion.utils import clean_columns, write_parquet

logger = logging.getLogger(__name__)

DEFAULT_WEEKLY_URL = (
    "https://www.flutracking.net/services/gbd/v1/weekly/ili%20-%20all%20participants.csv"
)


def fetch_weekly_ili(url: str = DEFAULT_WEEKLY_URL, save_path: Optional[str] = None) -> pd.DataFrame:
    """
    Download FluTracking weekly influenza-like illness (ILI) percentages.
    """
    logger.info("Fetching FluTracking weekly ILI data from %s", url)
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    buffer = io.StringIO(response.text)
    df = pd.read_csv(buffer)
    df = clean_columns(df)

    date_columns = [col for col in df.columns if "week" in col or "date" in col]
    for column in date_columns:
        try:
            df[column] = pd.to_datetime(df[column])
        except (ValueError, TypeError):
            logger.debug("Skipped datetime conversion for column %s", column)

    numeric_cols = df.select_dtypes(include="number").columns
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    df["downloaded_at"] = datetime.utcnow()

    if save_path:
        write_parquet(df, save_path)
    return df
