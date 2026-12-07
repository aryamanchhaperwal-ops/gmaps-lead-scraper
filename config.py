"""Central configuration, schema definitions, paths, and logging setup."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

LOCATIONS_FILE = DATA_DIR / "locations.csv"
MASTER_CSV_FILE = OUTPUT_DIR / "master_leads.csv"
CHECKPOINT_FILE = OUTPUT_DIR / "completed_cities.txt"
LOG_FILE = OUTPUT_DIR / "pipeline.log"

MASTER_CSV_COLUMNS: tuple[str, ...] = (
    "Keyword",
    "Country",
    "City",
    "Business Name",
    "Category",
    "Phone",
    "Email",
    "Website",
    "Rating",
    "Reviews",
    "Lead Score",
    "Maps URL",
)

DEFAULT_KEYWORD = os.getenv("LEAD_SCRAPER_KEYWORD", "Decor Exporter")
SUPPORTED_SOURCES: tuple[str, ...] = ("google_maps", "osm_overpass")
DEFAULT_SOURCE = os.getenv("LEAD_SCRAPER_SOURCE", "google_maps")

ENRICHMENT_PATHS: tuple[str, ...] = (
    "",
    "/contact",
    "/contact-us",
    "/about",
    "/about-us",
)

HTTP_USER_AGENT = os.getenv(
    "LEAD_SCRAPER_USER_AGENT",
    "GlobalLeadResearchBot/1.0 (+public-business-enrichment)",
)


@dataclass(slots=True)
class AppConfig:
    """Runtime configuration container for the lead discovery and enrichment pipeline."""

    keyword: str = DEFAULT_KEYWORD
    source: str = DEFAULT_SOURCE
    allow_fallback: bool = True
    locations_file: Path = LOCATIONS_FILE
    output_csv: Path = MASTER_CSV_FILE
    checkpoint_file: Path = CHECKPOINT_FILE
    log_file: Optional[Path] = LOG_FILE
    log_level: str = os.getenv("LEAD_SCRAPER_LOG_LEVEL", "INFO")

    # Conservative browser scraping parameters
    headless: bool = True
    browser_timeout_ms: int = 30_000
    navigation_wait_ms: int = 3_000
    scroll_pause_seconds: float = 1.5
    max_scroll_attempts: int = 8
    detail_delay_seconds: float = 1.0
    max_results_per_city: int = 20
    browser_concurrency: int = 1

    # HTTP website enrichment parameters
    http_timeout_seconds: float = 10.0
    http_max_concurrency: int = 4
    respect_robots_txt: bool = True
    enrichment_paths: tuple[str, ...] = ENRICHMENT_PATHS
    user_agent: str = HTTP_USER_AGENT

    # Lead scoring parameters
    high_score_threshold: int = 70
    medium_score_threshold: int = 40
    enable_ml_scoring: bool = True


def configure_logging(
    level: str = "INFO",
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """Configure structured pipeline logging to stdout and an optional UTF-8 log file."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger("gmaps_lead_scraper")
    root_logger.setLevel(numeric_level)
    root_logger.handlers.clear()
    root_logger.propagate = False

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    return root_logger
