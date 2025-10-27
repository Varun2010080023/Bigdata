from __future__ import annotations

from typing import Optional

import pandas as pd

TARGET_COLUMN = "ili_percent"


def assemble_nowcast_features(
    flutracking_df: pd.DataFrame,
    trends_df: Optional[pd.DataFrame] = None,
    lags: int = 2,
) -> pd.DataFrame:
    """
    Merge FluTracking ILI metrics with Google Trends signals and create lag features.
    """
    if flutracking_df.empty:
        raise ValueError("FluTracking dataframe cannot be empty.")

    df = flutracking_df.copy()
    df = df.rename(columns={"week": "date"})
    df = df.sort_values("date")

    if trends_df is not None and not trends_df.empty:
        trends_df = trends_df.rename(columns={"week": "date"})
        df = df.merge(trends_df, on="date", how="left")

    for lag in range(1, lags + 1):
        df[f"{TARGET_COLUMN}_lag_{lag}"] = df[TARGET_COLUMN].shift(lag)

    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["year"] = df["date"].dt.year

    df = df.dropna(subset=[f"{TARGET_COLUMN}_lag_{lag}" for lag in range(1, lags + 1)])
    return df
