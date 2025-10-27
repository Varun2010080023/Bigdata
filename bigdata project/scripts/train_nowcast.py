from __future__ import annotations

import logging
from pathlib import Path

import typer

from models.training import run_nowcast_training

app = typer.Typer(help="Train nowcast models using the latest ingested datasets.")
logger = logging.getLogger("respirisk.train")


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


@app.command()
def nowcast(
    raw_root: Path = typer.Option(Path("data/raw"), exists=True, help="Root directory for raw data"),
    processed_root: Path = typer.Option(Path("data/processed"), help="Destination for processed features"),
    meta_root: Path = typer.Option(Path("data/meta"), help="Destination for metrics artefacts"),
) -> None:
    run_nowcast_training(raw_root=raw_root, processed_root=processed_root, meta_root=meta_root)


if __name__ == "__main__":
    configure_logging()
    app()
