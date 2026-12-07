"""Tests for cleaning, normalization, email enrichment, deduplication, and lead scoring."""

from __future__ import annotations

import asyncio

import httpx
import pandas as pd

from tests import __init__ as _tests_pkg  # noqa: F401


def test_phone_normalization() -> None:
    """Phone cleaner should standardize valid numbers and reject malformed strings."""
    from src.cleaner_scorer import normalize_phone

    assert normalize_phone("tel:+1 (212) 555-0199") == "+12125550199"
    assert normalize_phone("  +44 20 7946 0958 ") == "+442079460958"
    assert normalize_phone("0049 40 1234567") == "+49401234567"
    assert normalize_phone("040 1234567") == "0401234567"
    assert normalize_phone("123") is None
    assert normalize_phone(None) is None
    assert normalize_phone("N/A") is None


def test_parse_reviews_handles_floats_and_repeated_cleaning_without_scaling() -> None:
    """parse_reviews must handle float representations like 76.0 without multiplying by 10."""
    from src.cleaner_scorer import parse_reviews, process_leads

    assert parse_reviews(76) == 76
    assert parse_reviews(76.0) == 76
    assert parse_reviews("76.0") == 76
    assert parse_reviews("1,250") == 1250
    assert parse_reviews(None) is None

    df = pd.DataFrame(
        [
            {
                "Keyword": "Decor Exporter",
                "Country": "USA",
                "City": "New York",
                "Business Name": "Stable Reviews Decor LLC",
                "Category": "Exporter",
                "Phone": "+12125550199",
                "Email": "info@stablereviews.example",
                "Website": "https://stablereviews.example",
                "Rating": 4.5,
                "Reviews": 76.0,
                "Maps URL": "https://www.google.com/maps/place/stable",
            }
        ]
    )
    once = process_leads(df, keyword="Decor Exporter", use_ml=False)
    twice = process_leads(once, keyword="Decor Exporter", use_ml=False)
    assert int(once.iloc[0]["Reviews"]) == 76
    assert int(twice.iloc[0]["Reviews"]) == 76


def test_url_normalization_and_domain_extraction() -> None:
    """URL cleaner should normalize schemes, strip tracking params, and reject junk links."""
    from src.cleaner_scorer import clean_website_url, extract_domain

    cleaned = clean_website_url("www.ExampleDecor.com/products/?utm_source=gmaps&fbclid=123")
    assert cleaned == "https://www.exampledecor.com/products/"
    assert extract_domain(cleaned) == "exampledecor.com"

    assert clean_website_url("https://www.google.com/url?q=https://trade-co.example/about&sa=U") == (
        "https://trade-co.example/about"
    )
    assert clean_website_url("mailto:sales@example.com") is None
    assert clean_website_url("not a valid url") is None
    assert clean_website_url("") is None


def test_missing_value_handling_and_malformed_record_removal() -> None:
    """Missing values should normalize cleanly and records without business names must drop."""
    from src.cleaner_scorer import clean_dataframe

    raw_df = pd.DataFrame(
        [
            {
                "Keyword": "Decor Exporter",
                "Country": "UK",
                "City": "London",
                "Business Name": "   \ue934  ",
                "Category": "nan",
                "Phone": "",
                "Email": None,
                "Website": "None",
                "Rating": "invalid",
                "Reviews": "",
                "Maps URL": "https://www.google.com/maps/place/Blank",
            },
            {
                "Keyword": "Decor Exporter",
                "Country": "UK",
                "City": "London",
                "Business Name": "Thames\u00a0Interiors Ltd\ue80b",
                "Category": "wholesale home decor",
                "Phone": None,
                "Email": None,
                "Website": None,
                "Rating": "4.3",
                "Reviews": "1,250",
                "Maps URL": "https://www.google.com/maps/place/Thames+Interiors",
            },
        ]
    )

    cleaned = clean_dataframe(raw_df)
    assert len(cleaned) == 1
    row = cleaned.iloc[0]
    assert row["Business Name"] == "Thames Interiors Ltd"
    assert row["Category"] == "Wholesale Home Decor"
    assert pd.isna(row["Phone"])
    assert pd.isna(row["Website"])
    assert row["Rating"] == 4.3
    assert row["Reviews"] == 1250


def test_deduplication_merges_true_duplicates_without_merging_unrelated_businesses() -> None:
    """Deduplication should merge phone/domain/name+geo matches while preserving distinct firms."""
    from src.cleaner_scorer import clean_dataframe, deduplicate_leads

    raw_df = pd.DataFrame(
        [
            # Pair 1: Same phone, slightly different formatting, same city -> merge & keep richer row
            {
                "Keyword": "Decor Exporter",
                "Country": "USA",
                "City": "New York",
                "Business Name": "Metro Decor Imports",
                "Category": "Importer",
                "Phone": "+1 212-555-0100",
                "Email": None,
                "Website": None,
                "Rating": 4.2,
                "Reviews": 12,
                "Maps URL": "https://www.google.com/maps/place/1",
            },
            {
                "Keyword": "Decor Exporter",
                "Country": "USA",
                "City": "New York",
                "Business Name": "Metro Decor Imports LLC",
                "Category": "Importer",
                "Phone": "+1 (212) 555-0100",
                "Email": "export@metrodecor.example",
                "Website": "https://metrodecor.example",
                "Rating": 4.2,
                "Reviews": 12,
                "Maps URL": "https://www.google.com/maps/place/1",
            },
            # Pair 2: Same custom business domain in same city -> merge
            {
                "Keyword": "Decor Exporter",
                "Country": "Germany",
                "City": "Hamburg",
                "Business Name": "Hanse Wohnkultur GmbH",
                "Category": "Furniture wholesaler",
                "Phone": None,
                "Email": None,
                "Website": "https://www.hansewohn.example/en",
                "Rating": 4.8,
                "Reviews": 40,
                "Maps URL": "https://www.google.com/maps/place/2",
            },
            {
                "Keyword": "Decor Exporter",
                "Country": "Germany",
                "City": "Hamburg",
                "Business Name": "Hanse Wohnkultur Export",
                "Category": "Exporter",
                "Phone": "+49 40 555019",
                "Email": "info@hansewohn.example",
                "Website": "https://hansewohn.example",
                "Rating": None,
                "Reviews": None,
                "Maps URL": "https://www.google.com/maps/place/2b",
            },
            # Unrelated: Two distinct businesses sharing generic social domain in same city -> DO NOT MERGE
            {
                "Keyword": "Decor Exporter",
                "Country": "UAE",
                "City": "Dubai",
                "Business Name": "Al Noor Handicrafts LLC",
                "Category": "Exporter",
                "Phone": "+971 4 555 0101",
                "Email": None,
                "Website": "https://www.instagram.com/alnoor",
                "Rating": 4.5,
                "Reviews": 10,
                "Maps URL": "https://www.google.com/maps/place/3",
            },
            {
                "Keyword": "Decor Exporter",
                "Country": "UAE",
                "City": "Dubai",
                "Business Name": "Crescent Brassware Trading",
                "Category": "Importer",
                "Phone": "+971 4 555 0202",
                "Email": None,
                "Website": "https://www.instagram.com/crescentbrass",
                "Rating": 4.1,
                "Reviews": 5,
                "Maps URL": "https://www.google.com/maps/place/4",
            },
            # Unrelated: Same business name in a different city -> DO NOT MERGE
            {
                "Keyword": "Decor Exporter",
                "Country": "Australia",
                "City": "Sydney",
                "Business Name": "Pacific Home Furnishings",
                "Category": "Wholesale",
                "Phone": "+61 2 5550 1111",
                "Email": None,
                "Website": "https://pacifichome-au.example",
                "Rating": 4.4,
                "Reviews": 18,
                "Maps URL": "https://www.google.com/maps/place/5",
            },
            {
                "Keyword": "Decor Exporter",
                "Country": "USA",
                "City": "New York",
                "Business Name": "Pacific Home Furnishings",
                "Category": "Wholesale",
                "Phone": "+1 212 555 0999",
                "Email": None,
                "Website": "https://pacifichome-us.example",
                "Rating": 4.4,
                "Reviews": 18,
                "Maps URL": "https://www.google.com/maps/place/6",
            },
        ]
    )

    cleaned = clean_dataframe(raw_df)
    deduped = deduplicate_leads(cleaned)

    assert len(deduped) == 6
    metro = deduped[deduped["Business Name"].str.contains("Metro Decor")].iloc[0]
    assert metro["Email"] == "export@metrodecor.example"
    assert metro["Website"] == "https://metrodecor.example"

    hanse = deduped[deduped["Business Name"].str.contains("Hanse")].iloc[0]
    assert hanse["Phone"] == "+4940555019"
    assert hanse["Email"] == "info@hansewohn.example"


def test_lead_scoring_distinguishes_b2b_high_medium_and_b2c_low() -> None:
    """Scoring must rank complete B2B exporters HIGH and irrelevant B2C retail LOW."""
    from src.cleaner_scorer import score_lead_with_breakdown

    high_b2b = {
        "Keyword": "Decor Exporter",
        "Country": "Germany",
        "City": "Hamburg",
        "Business Name": "Nordic Home Decor Export GmbH",
        "Category": "Import export company",
        "Phone": "+49405551234",
        "Email": "export@nordicdecor.example",
        "Website": "https://nordicdecor.example",
        "Rating": 4.7,
        "Reviews": 54,
        "Maps URL": "https://www.google.com/maps/place/nordic",
    }
    medium_partial = {
        "Keyword": "Decor Exporter",
        "Country": "UK",
        "City": "London",
        "Business Name": "Mayfair Interior Furnishings",
        "Category": "Home goods wholesaler",
        "Phone": "+442079460000",
        "Email": None,
        "Website": "https://mayfairfurnishings.example",
        "Rating": 4.1,
        "Reviews": 10,
        "Maps URL": "https://www.google.com/maps/place/mayfair",
    }
    low_b2c = {
        "Keyword": "Decor Exporter",
        "Country": "USA",
        "City": "New York",
        "Business Name": "Corner Thrift & Coffee Shop",
        "Category": "Thrift store",
        "Phone": None,
        "Email": None,
        "Website": None,
        "Rating": 3.2,
        "Reviews": 4,
        "Maps URL": "https://www.google.com/maps/place/thrift",
    }

    high_res = score_lead_with_breakdown(high_b2b, keyword="Decor Exporter", use_ml=True)
    med_res = score_lead_with_breakdown(medium_partial, keyword="Decor Exporter", use_ml=True)
    low_res = score_lead_with_breakdown(low_b2c, keyword="Decor Exporter", use_ml=True)

    assert high_res["tier"] == "HIGH"
    assert med_res["tier"] in {"MEDIUM", "HIGH"}
    assert high_res["score"] > med_res["score"] > low_res["score"]
    assert low_res["tier"] == "LOW"
    assert low_res["is_b2b_relevant"] is False
    assert high_res["is_b2b_relevant"] is True


def test_email_and_social_extraction_respects_robots_and_handles_http_errors() -> None:
    """Enricher must extract deduplicated emails/socials, respect robots.txt, and survive errors."""
    from src.email_enricher import EmailEnricher

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "blocked.example":
            if request.url.path == "/robots.txt":
                return httpx.Response(200, text="User-agent: *\nDisallow: /\n")
            return httpx.Response(200, text="<a href='mailto:secret@blocked.example'>mail</a>")

        if request.url.host == "decor-trade.example":
            if request.url.path == "/robots.txt":
                return httpx.Response(200, text="User-agent: *\nAllow: /\nDisallow: /private\n")
            if request.url.path in ("", "/"):
                html = """
                <html><body>
                  <a href="mailto:SALES@decor-trade.example">Email</a>
                  <p>Reach us at info@decor-trade.example or sales@decor-trade.example</p>
                  <a href="mailto:%20exportdesk@decor-trade.example">Encoded Mailto</a>
                  <script>
                    window.__SENTRY__ = "https://2062d0a4929b45348643784b5cb39c36@sentry-next.wixpress.com/1";
                  </script>
                  <img src="logo@2x.png" />
                  <a href="https://www.linkedin.com/company/decor-trade?trk=foo">LinkedIn</a>
                  <a href="https://instagram.com/decortrade/">Instagram</a>
                  <a href="https://www.facebook.com/sharer/sharer.php?u=x">Share</a>
                </body></html>
                """
                return httpx.Response(200, text=html)
            if request.url.path == "/contact":
                html = """
                <html><body>
                  <p>Export desk: export@decor-trade.example</p>
                  <a href="https://x.com/decortrade">X</a>
                  <a href="https://facebook.com/decortradeofficial">FB</a>
                </body></html>
                """
                return httpx.Response(200, text=html)
            return httpx.Response(404, text="Not found")

        if request.url.host == "timeout.example":
            raise httpx.ReadTimeout("Timed out", request=request)

        return httpx.Response(500, text="Server error")

    transport = httpx.MockTransport(handler)
    enricher = EmailEnricher(timeout=2.0, max_concurrency=2, transport=transport)

    records = [
        {"Business Name": "Decor Trade", "Website": "https://decor-trade.example"},
        {"Business Name": "Blocked Site", "Website": "https://blocked.example"},
        {"Business Name": "Slow Site", "Website": "https://timeout.example"},
        {"Business Name": "Bad URL", "Website": "not-a-url"},
    ]

    enriched = asyncio.run(enricher.enrich_records(records))
    assert len(enriched) == 4

    trade = enriched[0]
    emails = [e.strip() for e in trade["Email"].split(";")]
    assert "sales@decor-trade.example" in emails
    assert "info@decor-trade.example" in emails
    assert "export@decor-trade.example" in emails
    assert "exportdesk@decor-trade.example" in emails
    assert len(emails) == len(set(emails))
    assert all(not e.endswith(".png") for e in emails)
    assert all("wixpress.com" not in e and "sentry" not in e for e in emails)
    assert all(not e.startswith(("20", "%20")) for e in emails)

    socials = trade["Social Links"]
    assert socials["linkedin"] == ["https://www.linkedin.com/company/decor-trade"]
    assert socials["instagram"] == ["https://instagram.com/decortrade"]
    assert socials["facebook"] == ["https://facebook.com/decortradeofficial"]
    assert socials["x"] == ["https://x.com/decortrade"]

    assert enriched[1]["Email"] is None
    assert enriched[2]["Email"] is None
    assert enriched[3]["Email"] is None
