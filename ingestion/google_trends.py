from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd
from pytrends.request import TrendReq

from ingestion.utils import clean_columns, explode_multiindex, write_parquet

logger = logging.getLogger(__name__)


@dataclass
class GoogleTrendsConfig:
    keywords: Iterable[str]
    geo: str = "AU-NSW"
    timeframe: str = "today 12-m"
    gprop: str = ""
    tz: int = 600  # UTC+10
    save_path: Optional[str] = None


def _build_trend_request(tz: int) -> TrendReq:
    username = os.getenv("PYTRENDS_USERNAME")
    password = os.getenv("PYTRENDS_PASSWORD")
    logger.debug("Initialising TrendReq (authenticated=%s)", bool(username and password))
    trend = TrendReq(
        hl="en-US",
        tz=tz,
        username=username,
        password=password,
        retries=3,
        backoff_factor=0.4,
    )
    proxy = os.getenv("PYTRENDS_PROXY")
    if proxy:
        logger.debug("Setting proxy for TrendReq.")
        trend.proxies = [proxy]
    return trend


def fetch_interest_over_time(config: GoogleTrendsConfig) -> pd.DataFrame:
    """
    Retrieve Google Trends interest over time for the configured keywords.
    """
    trend = _build_trend_request(config.tz)
    keywords = list(config.keywords)
    if not keywords:
        raise ValueError("GoogleTrendsConfig.keywords must contain at least one term.")

    logger.info(
        "Requesting Google Trends data for %s (geo=%s, timeframe=%s)",
        keywords,
        config.geo,
        config.timeframe,
    )
    trend.build_payload(
        kw_list=keywords,
        timeframe=config.timeframe,
        geo=config.geo,
        gprop=config.gprop,
    )

    for attempt in range(3):
        try:
            df = trend.interest_over_time()
            break
        except Exception as exc:  # pragma: no cover - network error handling
            wait_time = 2**attempt
            logger.warning("TrendReq attempt %s failed: %s. Retrying in %ss.", attempt + 1, exc, wait_time)
            time.sleep(wait_time)
    else:
        raise RuntimeError("Failed to fetch Google Trends data after retries.")

    df = df.drop(columns=[col for col in ["isPartial", "is_partial"] if col in df.columns], errors="ignore")
    df = df.reset_index().rename(columns={"date": "week"})
    df = explode_multiindex(df, index_names=["week"])
    df = clean_columns(df)

    if config.save_path:
        write_parquet(df, config.save_path)
    return df
