"""Tests for CSV schema consistency, locations loading, record validation, and module imports."""

from __future__ import annotations

import csv
import importlib
from pathlib import Path

import pandas as pd
import pytest


EXPECTED_COLUMNS = [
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
]


def test_required_modules_are_importable() -> None:
    """All core modules and entrypoints should import cleanly from this repository."""
    repo_root = Path(__file__).resolve().parent.parent
    for module_name in (
        "config",
        "src",
        "src.maps_scraper",
        "src.email_enricher",
        "src.cleaner_scorer",
        "main",
    ):
        module = importlib.import_module(module_name)
        assert module is not None
        assert repo_root in Path(module.__file__).resolve().parents


def test_master_csv_schema_matches_specification() -> None:
    """Central schema definition must match the exact 12 columns in order."""
    import config
    from src.cleaner_scorer import MASTER_COLUMNS

    assert list(config.MASTER_CSV_COLUMNS) == EXPECTED_COLUMNS
    assert list(MASTER_COLUMNS) == EXPECTED_COLUMNS


def test_locations_csv_exists_and_contains_five_target_cities() -> None:
    """data/locations.csv must be readable and contain the five milestone cities."""
    import config
    from main import load_locations

    locations_path = Path(config.LOCATIONS_FILE)
    assert locations_path.exists()

    locations = load_locations(locations_path)
    assert len(locations) == 5

    city_country_pairs = {(loc["City"], loc["Country"]) for loc in locations}
    assert city_country_pairs == {
        ("New York", "USA"),
        ("London", "UK"),
        ("Dubai", "UAE"),
        ("Hamburg", "Germany"),
        ("Sydney", "Australia"),
    }


def test_load_locations_raises_on_missing_or_malformed_file(tmp_path: Path) -> None:
    """load_locations should fail loudly when file is missing or lacks Country/City columns."""
    from main import load_locations

    with pytest.raises(FileNotFoundError):
        load_locations(tmp_path / "does_not_exist.csv")

    bad_csv = tmp_path / "bad_locations.csv"
    bad_csv.write_text("Name,Region\nFoo,Bar\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Country"):
        load_locations(bad_csv)


def test_business_record_validation_and_csv_export_columns(tmp_path: Path) -> None:
    """Processed records must conform to the exact 12-column Master CSV schema."""
    from src.cleaner_scorer import MASTER_COLUMNS, process_leads

    synthetic_records = [
        {
            "Keyword": "Decor Exporter",
            "Country": "USA",
            "City": "New York",
            "Business Name": "Atlas Home Decor Exports LLC",
            "Category": "Import export company",
            "Phone": "+1 212-555-0140",
            "Email": "sales@atlashomedecor.example",
            "Website": "https://atlashomedecor.example/contact?utm_source=maps",
            "Rating": "4.6",
            "Reviews": "28",
            "Maps URL": "https://www.google.com/maps/place/Atlas+Home+Decor",
        }
    ]

    df = process_leads(synthetic_records, keyword="Decor Exporter", use_ml=True)
    assert list(df.columns) == list(MASTER_COLUMNS)
    assert len(df) == 1

    out_csv = tmp_path / "validated.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8")
    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == EXPECTED_COLUMNS
        rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["Business Name"] == "Atlas Home Decor Exports LLC"
        assert rows[0]["Lead Score"] in {"HIGH", "MEDIUM", "LOW"}
        assert not pd.isna(rows[0]["Website"])
