"""CLI orchestrator for the Global Google Maps Lead Scraper & Enrichment System."""

from __future__ import annotations

import argparse
import asyncio
import csv
import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd

import config
from config import AppConfig, MASTER_CSV_COLUMNS, configure_logging
from src.cleaner_scorer import process_leads
from src.email_enricher import EmailEnricher
from src.maps_scraper import GoogleMapsScraper


def load_locations(locations_path: Path) -> list[dict[str, str]]:
    """Load and validate target (Country, City) pairs from a CSV file."""
    path = Path(locations_path)
    if not path.exists():
        raise FileNotFoundError(f"Locations file not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Locations CSV has no header row: {path}")
        fieldnames = {name.strip() for name in reader.fieldnames if name}
        if not {"Country", "City"}.issubset(fieldnames):
            raise ValueError(
                f"Locations CSV must contain 'Country' and 'City' columns; found {sorted(fieldnames)}"
            )

        locations: list[dict[str, str]] = []
        for row in reader:
            country = (row.get("Country") or "").strip()
            city = (row.get("City") or "").strip()
            if country and city:
                locations.append({"Country": country, "City": city})

    if not locations:
        raise ValueError(f"Locations CSV contains no valid locations: {path}")
    return locations


class CheckpointManager:
    """Fault-tolerant atomic progress tracker persisted in completed_cities.txt."""

    def __init__(self, checkpoint_file: Path) -> None:
        self.checkpoint_file = Path(checkpoint_file)

    @staticmethod
    def format_key(city: str, country: str) -> str:
        return f"{city.strip()}, {country.strip()}"

    def _read_lines(self) -> list[str]:
        if not self.checkpoint_file.exists():
            return []
        raw_text = self.checkpoint_file.read_text(encoding="utf-8")
        return [line.strip() for line in raw_text.splitlines() if line.strip()]

    def load_completed(self) -> set[str]:
        """Return lowercase normalized completed city keys."""
        return {line.lower() for line in self._read_lines()}

    def is_completed(self, city: str, country: str) -> bool:
        """Check whether a city/country pair has already completed."""
        return self.format_key(city, country).lower() in self.load_completed()

    def mark_completed(self, city: str, country: str) -> None:
        """Atomically record a completed city/country pair without duplicates."""
        canonical = self.format_key(city, country)
        existing_lines = self._read_lines()
        existing_lower = {line.lower() for line in existing_lines}
        if canonical.lower() in existing_lower:
            return

        updated_lines = [*existing_lines, canonical]
        self.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.checkpoint_file.with_name(f"{self.checkpoint_file.name}.tmp")
        tmp_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.checkpoint_file)

    def reset(self) -> None:
        """Remove checkpoint file so all locations can be reprocessed."""
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()


def load_existing_leads(csv_path: Path) -> pd.DataFrame:
    """Load an existing master CSV safely, preserving string phone formats."""
    path = Path(csv_path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=list(MASTER_CSV_COLUMNS))

    df = pd.read_csv(path, dtype={"Phone": str, "Email": str, "Website": str}, encoding="utf-8")
    for col in MASTER_CSV_COLUMNS:
        if col not in df.columns:
            df[col] = None
    if "Reviews" in df.columns:
        df["Reviews"] = pd.to_numeric(df["Reviews"], errors="coerce").astype("Int64")
    return df[list(MASTER_CSV_COLUMNS)]


def save_master_csv_atomic(df: pd.DataFrame, csv_path: Path) -> None:
    """Persist the master leads DataFrame atomically to prevent file corruption."""
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    export_df = df.copy()
    for col in MASTER_CSV_COLUMNS:
        if col not in export_df.columns:
            export_df[col] = None
    export_df = export_df[list(MASTER_CSV_COLUMNS)]
    if "Reviews" in export_df.columns:
        export_df["Reviews"] = pd.to_numeric(export_df["Reviews"], errors="coerce").astype("Int64")

    tmp_path = target.with_name(f"{target.name}.tmp")
    export_df.to_csv(tmp_path, index=False, encoding="utf-8")
    os.replace(tmp_path, target)


def _filter_locations(
    locations: list[dict[str, str]],
    city_filter: Optional[str],
    country_filter: Optional[str],
) -> list[dict[str, str]]:
    if not city_filter and not country_filter:
        return locations

    target_city = city_filter.strip().lower() if city_filter else None
    target_country = country_filter.strip().lower() if country_filter else None

    # Allow passing "New York, USA" directly in --city.
    if target_city and "," in target_city and target_country is None:
        city_part, country_part = [p.strip() for p in target_city.split(",", 1)]
        target_city = city_part
        target_country = country_part

    matched = [
        loc
        for loc in locations
        if (target_city is None or loc["City"].lower() == target_city)
        and (target_country is None or loc["Country"].lower() == target_country)
    ]
    if matched:
        return matched

    if city_filter and country_filter:
        return [{"City": city_filter.strip(), "Country": country_filter.strip()}]
    if city_filter and "," in city_filter:
        city_part, country_part = [p.strip() for p in city_filter.split(",", 1)]
        return [{"City": city_part, "Country": country_part}]

    raise ValueError(
        f"No matching location found for city={city_filter!r}, country={country_filter!r} in locations CSV."
    )


async def run_pipeline(
    cfg: AppConfig,
    city_filter: Optional[str] = None,
    country_filter: Optional[str] = None,
    skip_enrichment: bool = False,
    reset_checkpoint: bool = False,
) -> pd.DataFrame:
    """Execute the end-to-end discovery, enrichment, cleaning, scoring, and checkpoint pipeline."""
    logger = configure_logging(level=cfg.log_level, log_file=cfg.log_file)
    logger.info(
        "Initializing pipeline | keyword=%r | source=%s | max_results_per_city=%d",
        cfg.keyword,
        cfg.source,
        cfg.max_results_per_city,
    )

    locations = load_locations(cfg.locations_file)
    target_locations = _filter_locations(locations, city_filter, country_filter)
    logger.info("Loaded %d target location(s)", len(target_locations))

    checkpoint = CheckpointManager(cfg.checkpoint_file)
    if reset_checkpoint:
        checkpoint.reset()
        logger.info("Checkpoint file reset: %s", cfg.checkpoint_file)

    scraper = GoogleMapsScraper(
        source=cfg.source,
        allow_fallback=cfg.allow_fallback,
        headless=cfg.headless,
        timeout_ms=cfg.browser_timeout_ms,
        navigation_wait_ms=cfg.navigation_wait_ms,
        scroll_pause_seconds=cfg.scroll_pause_seconds,
        max_scroll_attempts=cfg.max_scroll_attempts,
        detail_delay_seconds=cfg.detail_delay_seconds,
        max_results_per_city=cfg.max_results_per_city,
    )
    enricher = EmailEnricher(
        timeout=cfg.http_timeout_seconds,
        max_concurrency=cfg.http_max_concurrency,
        paths=cfg.enrichment_paths,
        respect_robots_txt=cfg.respect_robots_txt,
        user_agent=cfg.user_agent,
    )

    master_df = load_existing_leads(cfg.output_csv)

    for loc in target_locations:
        city = loc["City"]
        country = loc["Country"]
        if checkpoint.is_completed(city, country):
            logger.info("Skipping already completed city: %s, %s", city, country)
            continue

        logger.info("Processing city: %s, %s", city, country)
        try:
            raw_records: list[dict[str, Any]] = await scraper.scrape_city(
                keyword=cfg.keyword,
                city=city,
                country=country,
            )
            logger.info(
                "Extracted %d raw records for %s, %s via %s",
                len(raw_records),
                city,
                country,
                scraper.last_source_used,
            )

            if raw_records and not skip_enrichment:
                logger.info("Enriching %d records for %s, %s", len(raw_records), city, country)
                enriched_records = await enricher.enrich_records(raw_records)
            else:
                enriched_records = raw_records

            if enriched_records:
                combined_records = (
                    enriched_records
                    if master_df.empty
                    else master_df.to_dict("records") + enriched_records
                )
                combined_df = pd.DataFrame(combined_records)
            else:
                combined_df = master_df

            if not combined_df.empty:
                logger.info("Cleaning, deduplicating, and scoring %d combined rows", len(combined_df))
                master_df = process_leads(
                    combined_df,
                    keyword=cfg.keyword,
                    use_ml=cfg.enable_ml_scoring,
                )
            else:
                master_df = pd.DataFrame(columns=list(MASTER_CSV_COLUMNS))

            save_master_csv_atomic(master_df, cfg.output_csv)
            checkpoint.mark_completed(city, country)
            logger.info(
                "Checkpoint updated for %s, %s | master_leads=%d",
                city,
                country,
                len(master_df),
            )
        except Exception as exc:
            logger.error(
                "City processing failed for %s, %s (checkpoint NOT marked): %s",
                city,
                country,
                exc,
                exc_info=True,
            )

    if not master_df.empty:
        tier_counts = master_df["Lead Score"].value_counts().to_dict()
        logger.info(
            "Pipeline completed | total_unique_leads=%d | scores=%s | output=%s",
            len(master_df),
            tier_counts,
            cfg.output_csv,
        )
    else:
        logger.info("Pipeline completed with 0 collected leads | output=%s", cfg.output_csv)

    return master_df


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for running single cities or full location lists."""
    parser = argparse.ArgumentParser(
        description="Global Google Maps Lead Scraper & Enrichment System",
    )
    parser.add_argument(
        "--keyword",
        default=config.DEFAULT_KEYWORD,
        help=f"Business search keyword (default: {config.DEFAULT_KEYWORD!r})",
    )
    parser.add_argument(
        "--locations",
        type=Path,
        default=config.LOCATIONS_FILE,
        help="Path to input locations CSV (columns: Country,City)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.MASTER_CSV_FILE,
        help="Path to output master CSV",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.CHECKPOINT_FILE,
        help="Path to completed_cities.txt checkpoint file",
    )
    parser.add_argument(
        "--city",
        default=None,
        help="Run only a specific city (e.g. 'New York' or 'New York, USA')",
    )
    parser.add_argument(
        "--country",
        default=None,
        help="Optional country paired with --city",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=20,
        help="Maximum candidate listings to collect per city (default: 20)",
    )
    parser.add_argument(
        "--source",
        choices=config.SUPPORTED_SOURCES,
        default=config.DEFAULT_SOURCE,
        help="Discovery adapter: 'google_maps' (Playwright) or 'osm_overpass'",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Disable fallback to OpenStreetMap Overpass when Google Maps blocks access",
    )
    parser.add_argument(
        "--skip-enrichment",
        action="store_true",
        help="Skip HTTP website email/social enrichment",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset completed_cities.txt before running",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Run Playwright Chromium with a visible browser window",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity level",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = AppConfig(
        keyword=args.keyword,
        source=args.source,
        allow_fallback=not args.no_fallback,
        locations_file=args.locations,
        output_csv=args.output,
        checkpoint_file=args.checkpoint,
        headless=not args.headed,
        max_results_per_city=max(1, args.max_results),
        log_level=args.log_level,
    )

    asyncio.run(
        run_pipeline(
            cfg,
            city_filter=args.city,
            country_filter=args.country,
            skip_enrichment=args.skip_enrichment,
            reset_checkpoint=args.reset,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
