from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from ingestion.utils import clean_columns, write_parquet

logger = logging.getLogger(__name__)


def load_weekly_report(csv_path: str | Path, save_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load NSW Health respiratory surveillance data from a pre-processed CSV export.

    NSW Health reports are typically distributed as PDFs. Converting them to CSV is out
    of scope for this stub and should be performed manually or via a dedicated parser.
    """
    path = Path(csv_path)
    if not path.exists():
        logger.warning("NSW Health CSV not found at %s; returning empty DataFrame.", path)
        return pd.DataFrame()

    df = pd.read_csv(path)
    df = clean_columns(df)

    date_columns = [col for col in df.columns if "week" in col or "date" in col]
    for column in date_columns:
        df[column] = pd.to_datetime(df[column], errors="coerce")

    if save_path:
        write_parquet(df, save_path)
    return df
