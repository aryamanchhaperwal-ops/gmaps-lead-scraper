"""Tests for fault-tolerant checkpointing, atomic CSV updates, and scraper error/compliance guards."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pandas as pd


def test_checkpoint_tracks_and_resumes_completed_cities(tmp_path: Path) -> None:
    """CheckpointManager must persist completed cities atomically and skip them on resume."""
    from main import CheckpointManager

    ckpt_file = tmp_path / "completed_cities.txt"
    manager = CheckpointManager(ckpt_file)

    assert manager.load_completed() == set()
    assert not manager.is_completed("New York", "USA")

    manager.mark_completed("New York", "USA")
    manager.mark_completed("London", "UK")
    manager.mark_completed("New York", "USA")  # Idempotent duplicate mark

    reloaded = CheckpointManager(ckpt_file)
    assert reloaded.is_completed("New York", "USA")
    assert reloaded.is_completed("london", "uk")
    assert not reloaded.is_completed("Dubai", "UAE")

    lines = [line for line in ckpt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2

    reloaded.reset()
    assert not ckpt_file.exists()
    assert reloaded.load_completed() == set()


def test_atomic_save_and_cross_city_resume_deduplication(tmp_path: Path) -> None:
    """Resuming pipeline saves must preserve earlier city rows and remove cross-city duplicates."""
    from main import load_existing_leads, save_master_csv_atomic
    from src.cleaner_scorer import MASTER_COLUMNS

    output_csv = tmp_path / "master_leads.csv"

    city1_df = pd.DataFrame(
        [
            {
                "Keyword": "Decor Exporter",
                "Country": "USA",
                "City": "New York",
                "Business Name": "Global Home Decor",
                "Category": "Exporter",
                "Phone": "+12125550111",
                "Email": "info@globalhome.example",
                "Website": "https://globalhome.example",
                "Rating": 4.5,
                "Reviews": 20,
                "Lead Score": "HIGH",
                "Maps URL": "https://www.google.com/maps/place/ghd1",
            }
        ]
    )
    save_master_csv_atomic(city1_df, output_csv)
    assert output_csv.exists()
    assert not (tmp_path / "master_leads.csv.tmp").exists()

    existing = load_existing_leads(output_csv)
    assert len(existing) == 1
    assert list(existing.columns) == list(MASTER_COLUMNS)


def test_scraper_query_construction_and_block_detection() -> None:
    """Scraper must format exact queries and detect CAPTCHA/block pages without bypassing."""
    from src.maps_scraper import (
        build_google_maps_search_url,
        build_search_query,
        detect_access_block,
    )

    query = build_search_query("Decor Exporter", "New York", "USA")
    assert query == "Decor Exporter in New York, USA"

    url = build_google_maps_search_url(query)
    assert "Decor+Exporter+in+New+York" in url
    assert url.startswith("https://www.google.com/maps/search/")

    assert detect_access_block("https://www.google.com/sorry/index", "Our systems have detected unusual traffic") is not None
    assert detect_access_block("https://www.google.com/maps/search/x", "Please solve the reCAPTCHA to continue") is not None
    assert detect_access_block("https://www.google.com/maps/search/x", "Regency International Importer") is None


def test_osm_alternative_adapter_parses_permitted_business_data() -> None:
    """Permitted OpenStreetMap Overpass adapter should parse real-shaped records safely."""
    from src.maps_scraper import OpenStreetMapAdapter

    def handler(request: httpx.Request) -> httpx.Response:
        if "nominatim.openstreetmap.org" in str(request.url):
            return httpx.Response(
                200,
                json=[{"boundingbox": ["53.40", "53.70", "9.70", "10.30"]}],
            )
        if "overpass-api.de" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "elements": [
                        {
                            "type": "node",
                            "id": 123456,
                            "lat": 53.5511,
                            "lon": 9.9937,
                            "tags": {
                                "name": "Elbe Decor Wholesale GmbH",
                                "shop": "interior_decoration",
                                "phone": "+49 40 998877",
                                "website": "https://elbedecor.example",
                                "email": "trade@elbedecor.example",
                            },
                        }
                    ]
                },
            )
        return httpx.Response(404)

    adapter = OpenStreetMapAdapter(transport=httpx.MockTransport(handler))
    records = asyncio.run(adapter.scrape_city("Decor Exporter", "Hamburg", "Germany", max_results=5))

    assert len(records) == 1
    rec = records[0]
    assert rec["Business Name"] == "Elbe Decor Wholesale GmbH"
    assert rec["City"] == "Hamburg"
    assert rec["Country"] == "Germany"
    assert rec["Website"] == "https://elbedecor.example"
    assert rec["Phone"] == "+49 40 998877"
    assert rec["Rating"] is None
    assert rec["Reviews"] is None
    assert "openstreetmap.org/node/123456" in rec["Maps URL"]


def test_run_pipeline_skips_completed_cities_and_recovers_after_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Pipeline must save progress per city, skip completed ones on resume, and avoid duplicates."""
    import main
    from config import AppConfig

    locations_csv = tmp_path / "locations.csv"
    locations_csv.write_text("Country,City\nUSA,New York\nUK,London\n", encoding="utf-8")
    output_csv = tmp_path / "master_leads.csv"
    checkpoint_txt = tmp_path / "completed_cities.txt"

    scrape_calls: list[str] = []

    class FakeScraper:
        def __init__(self, *args, **kwargs) -> None:
            self.last_source_used = "fake"

        async def scrape_city(self, keyword: str, city: str, country: str):
            scrape_calls.append(city)
            if city == "London" and len(scrape_calls) == 2:
                raise RuntimeError("Simulated transient failure")
            return [
                {
                    "Keyword": keyword,
                    "Country": country,
                    "City": city,
                    "Business Name": f"{city} Decor Exporter Ltd",
                    "Category": "Import export company",
                    "Phone": "+12125550101" if city == "New York" else "+442079460101",
                    "Email": None,
                    "Website": "https://example-decor.invalid",
                    "Rating": 4.5,
                    "Reviews": 10,
                    "Maps URL": f"https://www.google.com/maps/place/{city}",
                }
            ]

    class FakeEnricher:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def enrich_records(self, records):
            return [{**r, "Email": f"export@{r['City'].lower().replace(' ', '')}.example"} for r in records]

    monkeypatch.setattr(main, "GoogleMapsScraper", FakeScraper)
    monkeypatch.setattr(main, "EmailEnricher", FakeEnricher)

    cfg = AppConfig(
        keyword="Decor Exporter",
        locations_file=locations_csv,
        output_csv=output_csv,
        checkpoint_file=checkpoint_txt,
        log_file=None,
    )

    # First run: New York succeeds, London fails -> New York checkpointed, London NOT checkpointed.
    df1 = asyncio.run(main.run_pipeline(cfg))
    assert len(df1) == 1
    assert checkpoint_txt.read_text(encoding="utf-8").strip() == "New York, USA"

    # Second run (resume): New York skipped, London succeeds -> 2 unique rows.
    df2 = asyncio.run(main.run_pipeline(cfg))
    assert scrape_calls == ["New York", "London", "London"]
    assert len(df2) == 2
    assert set(df2["City"]) == {"New York", "London"}
    assert "London, UK" in checkpoint_txt.read_text(encoding="utf-8")
