"""Shared paths and settings. Override any of them with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = os.environ.get("NFL_DATA", str(ROOT / "data"))            # nflverse parquet files (download_data.py)
OUT = os.environ.get("NFL_OUT", str(ROOT / "out"))               # every table, CSV and HTML the scripts write
BDB2020 = os.environ.get("BDB2020_DIR", str(ROOT / "data" / "bdb2020"))  # Big Data Bowl 2020 train.csv (Kaggle)
# The published results use 2026 games played through this date. Set NFL_LAST_GAME_DATE="" to use every game in the files.
LAST_GAME_DATE_2026 = os.environ.get("NFL_LAST_GAME_DATE", "2026-11-26")
