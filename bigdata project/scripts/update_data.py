from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import typer
import yaml
from dotenv import load_dotenv

from ingestion.flu_tracking import fetch_weekly_ili
from ingestion.google_trends import GoogleTrendsConfig, fetch_interest_over_time
from ingestion.nsw_health import load_weekly_report
from ingestion.utils import ensure_directory

app = typer.Typer(help="Respirisk NSW data refresh utility.")
logger = logging.getLogger("respirisk.update")


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def load_settings(settings_path: Path) -> Dict[str, Any]:
    with settings_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


@app.command()
def refresh(settings: Path = typer.Option(Path("config/settings.yaml"), exists=True)) -> None:
    """
    Refresh all configured data sources and write outputs to the data directory.
    """
    load_dotenv()
    cfg = load_settings(settings)
    data_cfg = cfg["data"]
    trends_cfg = cfg["google_trends"]

    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

    out_root = Path(data_cfg["raw_dir"])
    ensure_directory(out_root)

    # Google Trends
    trends_out = out_root / "google_trends" / f"interest_over_time_{timestamp}.parquet"
    ensure_directory(trends_out.parent)
    trends_config = GoogleTrendsConfig(
        keywords=trends_cfg["keywords"],
        geo=trends_cfg.get("geo", "AU-NSW"),
        timeframe=trends_cfg.get("timeframe", "today 12-m"),
        gprop=trends_cfg.get("gprop", ""),
        tz=trends_cfg.get("tz", 600),
        save_path=str(trends_out),
    )
    try:
        trends_df = fetch_interest_over_time(trends_config)
        logger.info("Fetched %s Google Trends records.", len(trends_df))
    except Exception as exc:
        logger.exception("Google Trends refresh failed: %s", exc)

    # FluTracking
    flu_out = out_root / "flutracking" / f"weekly_ili_{timestamp}.parquet"
    ensure_directory(flu_out.parent)
    try:
        flu_df = fetch_weekly_ili(save_path=str(flu_out))
        logger.info("Fetched %s FluTracking rows.", len(flu_df))
    except Exception as exc:
        logger.exception("FluTracking refresh failed: %s", exc)

    # NSW Health (optional local CSV)
    surveillance_path = cfg.get("nsw_health", {}).get("csv_path")
    if surveillance_path:
        nsw_out = out_root / "nsw_health" / f"weekly_report_{timestamp}.parquet"
        ensure_directory(nsw_out.parent)
        try:
            nsw_df = load_weekly_report(surveillance_path, save_path=str(nsw_out))
            logger.info("Loaded %s NSW Health observations.", len(nsw_df))
        except Exception as exc:
            logger.exception("NSW Health refresh failed: %s", exc)
    else:
        logger.info("No NSW Health CSV configured; skipping.")

    meta_dir = Path(data_cfg.get("meta_dir", "data/meta"))
    ensure_directory(meta_dir)
    metadata = {
        "refreshed_at": timestamp,
        "google_trends": str(trends_out),
        "flutracking": str(flu_out),
        "nsw_health": surveillance_path,
    }
    meta_path = meta_dir / f"refresh_log_{timestamp}.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Wrote refresh metadata to %s", meta_path)


if __name__ == "__main__":
    configure_logging()
    app()
