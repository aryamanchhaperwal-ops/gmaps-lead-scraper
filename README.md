# Global Google Maps Lead Scraper & Enrichment System

An asynchronous Python pipeline that discovers global B2B business leads by search keyword across target cities, enriches records from publicly accessible company websites, standardizes and deduplicates records, and assigns explainable B2B lead quality scores into a structured master CSV with fault-tolerant checkpointing.

---

## Problem Statement & Objectives

Export-oriented B2B teams need a repeatable, verifiable way to discover international trade prospects (such as `Decor Exporter`, `Home Decor Importer`, `Furniture Manufacturer`, and `Textile Exporter`) across multiple markets without brittle manual copying, duplicate entries, or unverified contacts.

This system implements an end-to-end discovery and enrichment workflow:

1. **Multi-city business discovery** via an asynchronous Playwright Google Maps adapter (with an OpenStreetMap Overpass/Nominatim fallback adapter for compliance resilience).
2. **Public website enrichment** via asynchronous HTTPX + BeautifulSoup4 crawls of permitted pages (`/`, `/contact`, `/contact-us`, `/about`, `/about-us`) respecting `robots.txt`.
3. **Standardization & deduplication** via Pandas across normalized phone numbers, business website domains, and canonical business name + geography keys.
4. **Explainable B2B lead scoring** (`HIGH`, `MEDIUM`, `LOW`) combining keyword/B2B rule signals with a trained Scikit-learn TF-IDF + Logistic Regression relevance classifier.
5. **Fault-tolerant execution** via atomic `completed_cities.txt` checkpoints and atomic temporary-file CSV replacement (`os.replace`).

---

## Technology Stack

- **Python 3.11+**
- **Playwright** (asynchronous browser automation)
- **HTTPX** (asynchronous HTTP client with connection pooling and timeouts)
- **BeautifulSoup4** (HTML parsing)
- **Pandas** (tabular data cleaning, deduplication, and CSV export)
- **Scikit-learn** (TF-IDF + Logistic Regression B2B relevance classification and cosine similarity)
- **Regular Expressions (`re`)**, **`asyncio`**, **`csv`**, **`logging`**, **`urllib.robotparser`**
- **Pytest** (unit and integration testing)

---

## Architecture Overview

```
data/locations.csv ──► main.py (CLI + CheckpointManager)
                           │
                           ├──► 1. src/maps_scraper.py (GoogleMapsScraper / OpenStreetMapAdapter)
                           │         └─► Raw business listings
                           ├──► 2. src/email_enricher.py (EmailEnricher + robots.txt check)
                           │         └─► Public emails & social links
                           └──► 3. src/cleaner_scorer.py (clean_dataframe + deduplicate_leads + score_leads)
                                     └─► Atomic write ► output/master_leads.csv
                                     └─► Atomic update ► output/completed_cities.txt
```

---

## Repository Structure

```text
.
├── data/
│   └── locations.csv          # Target Country,City configuration
├── output/
│   └── .gitkeep               # Runtime output & checkpoint directory
├── src/
│   ├── __init__.py
│   ├── maps_scraper.py        # Module 1: Playwright scraper + OSM Overpass adapter
│   ├── email_enricher.py      # Module 2: Async email & social profile enrichment
│   └── cleaner_scorer.py      # Module 3: Cleaning, deduplication & ML/rule lead scoring
├── tests/
│   ├── __init__.py
│   ├── test_cleaner_scorer.py # Normalization, enrichment, deduplication & scoring tests
│   ├── test_csv_schema.py     # Schema, locations CSV & module import tests
│   └── test_checkpoint.py     # Checkpoint, atomic CSV & scraper compliance tests
├── config.py                  # Centralized settings, schema & logging configuration
├── main.py                    # CLI orchestrator & checkpoint manager
├── requirements.txt           # Project dependencies
├── README.md
└── .gitignore
```

---

## Installation & Playwright Setup

1. Create and activate a Python 3.11+ virtual environment:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Install Chromium for Playwright:

```bash
playwright install chromium
```

---

## Configuration

Central runtime settings are defined in `config.py` (`AppConfig`) and `data/locations.csv`:

- **Default Keyword**: `Decor Exporter` (override via `--keyword` or `LEAD_SCRAPER_KEYWORD` env var).
- **Target Locations (`data/locations.csv`)**:
  - `New York, USA`
  - `London, UK`
  - `Dubai, UAE`
  - `Hamburg, Germany`
  - `Sydney, Australia`
- **Conservative Limits & Concurrency**:
  - `max_results_per_city = 20`
  - `browser_concurrency = 1`, `detail_delay_seconds = 1.0`
  - `http_max_concurrency = 4`, `http_timeout_seconds = 10.0`, `respect_robots_txt = True`
- **No Secrets Hardcoded**: No API keys or credentials are stored in source files.

---

## Execution Instructions

Run the complete five-city pipeline for `Decor Exporter`:

```bash
python main.py --keyword "Decor Exporter"
```

Run a single city:

```bash
python main.py --keyword "Decor Exporter" --city "New York" --country "USA"
```

Run with custom limits, visible browser, or alternative permitted OpenStreetMap source:

```bash
python main.py --keyword "Furniture Manufacturer" --max-results 15 --headed
python main.py --keyword "Decor Exporter" --source osm_overpass
```

Reset checkpoints and re-run from scratch:

```bash
python main.py --keyword "Decor Exporter" --reset
```

Inspect all CLI options:

```bash
python main.py --help
```

---

## Module Descriptions & Scoring Criteria

### 1. `src/maps_scraper.py`
- Builds queries in the form `"{keyword} in {city}, {country}"`.
- Provides modular helpers: `init_browser`, `navigate_to_search`, `discover_listing_cards`, `extract_business_details`, `handle_scraping_error`, and `close_browser`.
- Detects CAPTCHAs, `/sorry/` pages, or consent gates (`detect_access_block`) and halts gracefully without bypassing protections.
- Includes `OpenStreetMapAdapter` (Nominatim + Overpass API) as a documented, ODbL-permitted alternative data source.

### 2. `src/email_enricher.py`
- Normalizes URLs, checks `/robots.txt` per origin with `urllib.robotparser`, and inspects `/`, `/contact`, `/contact-us`, `/about`, and `/about-us`.
- Extracts deduplicated business emails (ranking domain-matching and B2B prefixes like `export@`, `sales@`, `info@` first) and LinkedIn, Instagram, Facebook, and X URLs.
- Never invents missing contact details.

### 3. `src/cleaner_scorer.py`
- **Cleaning**: Strips Unicode icons/PUA glyphs, standardizes phone numbers, cleans tracking parameters from URLs, normalizes categories, parses ratings/reviews, and drops malformed records missing a business name.
- **Deduplication**: Merges duplicates across normalized phone numbers, custom business domains (ignoring social/marketplace hosts like Instagram/Facebook/Etsy), and canonical name + city + country keys, coalescing missing fields without merging unrelated businesses across different cities.
- **Lead Scoring (0–100 points → `HIGH` ≥ 70, `MEDIUM` 40–69, `LOW` < 40)**:
  - **Category & B2B Trade Relevance (0–30 pts)**: Rewards `exporter`, `importer`, `manufacturer`, `wholesale`, `distributor`, `trading`; penalizes purely B2C categories (`thrift`, `cafe`, `salon`, `grocery`).
  - **Search Keyword Relevance (0–15 pts)**: Token overlap between search keyword and business profile.
  - **Scikit-learn NLP Extension (0–15 pts)**: Trained `TfidfVectorizer` + `LogisticRegression` probability score distinguishing B2B suppliers from B2C retail listings.
  - **Website Availability (0–15 pts)**: Full points for dedicated company domain; reduced points for social-only link.
  - **Public Email Availability (0–15 pts)**: Full points when at least one public email is extracted.
  - **Phone Availability (0–5 pts)**: Valid normalized phone number present.
  - **Reputation & Completeness (0–5 pts)**: Star rating and review count signals.

---

## Master CSV Schema

Every exported CSV in `output/master_leads.csv` uses these exact 12 columns:

1. `Keyword`
2. `Country`
3. `City`
4. `Business Name`
5. `Category`
6. `Phone`
7. `Email`
8. `Website`
9. `Rating`
10. `Reviews`
11. `Lead Score`
12. `Maps URL`

---

## Checkpoint and Resume Functionality

- Progress is persisted to `output/completed_cities.txt` atomically (`*.tmp` + `os.replace`) after each successfully processed city.
- Master CSV updates are likewise written via temporary file replacement so interrupted runs never corrupt existing records.
- Re-running `python main.py` automatically skips cities already listed in `output/completed_cities.txt`, processes remaining cities, and deduplicates newly discovered businesses against existing records in `output/master_leads.csv`.

---

## Testing

Run the full Pytest suite (uses synthetic fixtures and mocked HTTP transports; does not depend on live scraping):

```bash
pytest -v
```

---

## Compliance & Known Limitations

- **Respect for Access Controls & Terms**: This application does not bypass CAPTCHAs, authentication screens, regional consent gates, or rate limits. If Google Maps serves a verification challenge or limited/unauthenticated view (for example, omitting review counts in limited-view mode or presenting an EU consent redirect), the scraper records only available fields or stops cleanly and logs the limitation.
- **Alternative Data Source**: When `google_maps` is unavailable or blocked, `OpenStreetMapAdapter` queries public ODbL-licensed OSM business data (`Rating` and `Reviews` remain empty since OSM does not store Google Maps ratings).
- **Contact Extraction Accuracy**: Emails and social links are extracted strictly from publicly accessible pages permitted by `robots.txt`. JavaScript-obfuscated emails or contact forms without exposed email addresses will remain empty rather than guessed.

---

## Future Improvements

- Optional integration with official Google Places API (New) when an authorized API key is provisioned.
- Configurable multi-keyword batch execution from `data/keywords.txt`.
- MX-record DNS validation for extracted email domains.
- Expanded labeled B2B/B2C training data and evaluation metrics for the Scikit-learn relevance classifier.
