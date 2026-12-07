"""Asynchronous Playwright Google Maps business discovery with permitted OSM Overpass fallback.

Compliance note:
- Uses conservative request pacing and configurable result limits.
- Never bypasses CAPTCHAs, authentication gates, rate limits, or anti-bot controls.
- Detects access blocks or verification challenges and reports them honestly, optionally
  falling back to the OpenStreetMap Overpass/Nominatim adapter (ODbL-licensed public data).
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Optional
from urllib.parse import quote_plus

import httpx
from playwright.async_api import (
    Browser,
    BrowserContext,
    Error as PlaywrightError,
    Page,
    Playwright,
    TimeoutError as PlaywrightTimeoutError,
    async_playwright,
)

logger = logging.getLogger("gmaps_lead_scraper.maps_scraper")

# Centralized, maintainable semantic selectors for Google Maps web UI.
GMAPS_SELECTORS: dict[str, str] = {
    "feed": 'div[role="feed"]',
    "feed_cards": 'div[role="feed"] > div',
    "place_link": 'a[href*="/maps/place/"]',
    "detail_main": 'div[role="main"]',
    "detail_name": "h1",
    "detail_category": 'button[jsaction*="category"]',
    "detail_website": 'a[data-item-id="authority"]',
    "detail_phone": 'button[data-item-id^="phone:tel:"]',
    "rating_img": 'div.F7nice span[role="img"][aria-label*="star"]',
    "rating_numeric": 'div.F7nice span[aria-hidden="true"]',
    "reviews_aria": 'div.F7nice span[aria-label*="review"], div.F7nice span[aria-label*="Review"]',
    "rating_block": "div.F7nice",
}

BLOCK_URL_MARKERS: tuple[str, ...] = (
    "/sorry/",
    "consent.google.com",
    "accounts.google.com",
)

BLOCK_TEXT_MARKERS: tuple[str, ...] = (
    "unusual traffic",
    "verify you are human",
    "solve the recaptcha",
    "not a robot",
    "before you continue to google",
)

PUA_RE = re.compile(r"[\ue000-\uf8ff]")
RATING_RE = re.compile(r"([0-5](?:[.,]\d)?)")
REVIEWS_PAREN_RE = re.compile(r"\(([\d,]+)\)")
REVIEWS_TEXT_RE = re.compile(r"([\d,]+)\s+reviews?", re.IGNORECASE)
PHONE_FALLBACK_RE = re.compile(r"(\+?\d[\d\s().\-]{6,}\d)")


class AccessBlockedError(RuntimeError):
    """Raised when Google Maps presents a CAPTCHA, consent gate, or traffic block."""


def build_search_query(keyword: str, city: str, country: str) -> str:
    """Build the standardized Google Maps search query string."""
    return f"{keyword.strip()} in {city.strip()}, {country.strip()}"


def build_google_maps_search_url(query: str) -> str:
    """Construct the Google Maps search URL for a query string."""
    return f"https://www.google.com/maps/search/{quote_plus(query)}?hl=en"


def detect_access_block(page_url: str, page_text: str) -> Optional[str]:
    """Return a diagnostic reason if the page shows an anti-bot, CAPTCHA, or access gate."""
    lowered_url = (page_url or "").lower()
    for marker in BLOCK_URL_MARKERS:
        if marker in lowered_url:
            return f"Access gate detected in URL ({marker})"

    lowered_text = (page_text or "").lower()
    for marker in BLOCK_TEXT_MARKERS:
        if marker in lowered_text:
            return f"Verification or consent gate detected in page content ({marker})"
    return None


def parse_rating_value(raw_text: Optional[str]) -> Optional[float]:
    """Extract a valid numeric star rating in [0.0, 5.0] from text or aria-label."""
    if not raw_text:
        return None
    match = RATING_RE.search(raw_text)
    if not match:
        return None
    try:
        value = float(match.group(1).replace(",", "."))
    except ValueError:
        return None
    if 0.0 <= value <= 5.0:
        return round(value, 2)
    return None


def parse_reviews_count(raw_text: Optional[str]) -> Optional[int]:
    """Extract an integer review count from aria-labels or parenthesized counts."""
    if not raw_text or "write a review" in raw_text.lower():
        return None
    for pattern in (REVIEWS_TEXT_RE, REVIEWS_PAREN_RE):
        match = pattern.search(raw_text)
        if match:
            digits = match.group(1).replace(",", "")
            if digits.isdigit():
                return int(digits)
    cleaned = raw_text.strip().replace(",", "")
    return int(cleaned) if cleaned.isdigit() else None


def _strip_icons(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    cleaned = PUA_RE.sub(" ", value)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or None


def handle_scraping_error(
    context_label: str,
    error: Exception,
    log: logging.Logger = logger,
) -> None:
    """Log scraping timeouts, network failures, and DOM extraction errors consistently."""
    if isinstance(error, AccessBlockedError):
        log.warning("Compliance stop during %s: %s", context_label, error)
    elif isinstance(error, PlaywrightTimeoutError):
        log.warning("Timeout during %s: %s", context_label, error)
    elif isinstance(error, PlaywrightError):
        log.warning("Playwright error during %s: %s", context_label, error)
    else:
        log.error("Unexpected error during %s: %s", context_label, error)


async def init_browser(
    playwright: Playwright,
    headless: bool = True,
    timeout_ms: int = 30_000,
) -> tuple[Browser, BrowserContext, Page]:
    """Launch a clean Chromium browser, context, and page with configured timeouts."""
    browser = await playwright.chromium.launch(headless=headless)
    context = await browser.new_context(locale="en-US")
    page = await context.new_page()
    page.set_default_timeout(timeout_ms)
    return browser, context, page


async def close_browser(
    browser: Optional[Browser],
    context: Optional[BrowserContext] = None,
) -> None:
    """Safely close Playwright browser context and browser instance."""
    if context is not None:
        try:
            await context.close()
        except Exception as exc:  # pragma: no cover - defensive cleanup
            logger.debug("Ignoring context close error: %s", exc)
    if browser is not None:
        try:
            await browser.close()
        except Exception as exc:  # pragma: no cover - defensive cleanup
            logger.debug("Ignoring browser close error: %s", exc)


async def navigate_to_search(
    page: Page,
    query: str,
    timeout_ms: int = 30_000,
    navigation_wait_ms: int = 3_000,
) -> None:
    """Open Google Maps search results for the query and verify no access gate blocks it."""
    url = build_google_maps_search_url(query)
    logger.info("Navigating to Google Maps search: %s", query)
    await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
    await page.wait_for_timeout(navigation_wait_ms)

    body_text = await _safe_body_text(page)
    block_reason = detect_access_block(page.url, body_text)
    if block_reason:
        raise AccessBlockedError(block_reason)


async def _safe_body_text(page: Page) -> str:
    try:
        return await page.locator("body").inner_text(timeout=5_000)
    except Exception:
        return ""


def _parse_card_fallback(card_text: str, aria_name: Optional[str], place_url: str) -> dict[str, Any]:
    """Extract fallback metadata visible directly on a search-result feed card."""
    lines = [line.strip() for line in card_text.splitlines() if line.strip()]
    business_name = _strip_icons(aria_name) or (_strip_icons(lines[0]) if lines else None)
    rating = None
    reviews = None
    category = None
    phone = None

    for line in lines:
        if rating is None and re.fullmatch(r"[0-5](?:\.\d)?", line):
            rating = parse_rating_value(line)
        if reviews is None:
            reviews = parse_reviews_count(line)
        if "·" in line and category is None:
            first_part = _strip_icons(line.split("·", 1)[0])
            if first_part and not re.search(r"\b(open|closed)\b", first_part, re.IGNORECASE):
                category = first_part
        if phone is None and ("·" in line or line.startswith("+")):
            phone_match = PHONE_FALLBACK_RE.search(line)
            if phone_match:
                phone = phone_match.group(1).strip()

    return {
        "Business Name": business_name,
        "Category": category,
        "Phone": phone,
        "Rating": rating,
        "Reviews": reviews,
        "Maps URL": place_url,
    }


async def discover_listing_cards(
    page: Page,
    max_results: int = 20,
    max_scrolls: int = 8,
    scroll_pause_s: float = 1.5,
) -> list[dict[str, Any]]:
    """Scroll the Google Maps results feed to collect unique organic place URLs and fallbacks."""
    feed = page.locator(GMAPS_SELECTORS["feed"])
    has_feed = await feed.count() > 0

    if has_feed:
        previous_count = 0
        for _ in range(max_scrolls):
            current_count = await page.locator(GMAPS_SELECTORS["place_link"]).count()
            if current_count >= max_results:
                break
            await feed.first.evaluate("el => el.scrollTo(0, el.scrollHeight)")
            await asyncio.sleep(scroll_pause_s)
            new_count = await page.locator(GMAPS_SELECTORS["place_link"]).count()
            if new_count == previous_count and new_count > 0:
                break
            previous_count = new_count

    cards: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    if has_feed:
        card_locators = page.locator(GMAPS_SELECTORS["feed_cards"])
        card_count = await card_locators.count()
        for idx in range(card_count):
            if len(cards) >= max_results:
                break
            card = card_locators.nth(idx)
            link = card.locator(GMAPS_SELECTORS["place_link"])
            if await link.count() == 0:
                continue
            try:
                card_text = await card.inner_text(timeout=2_000)
            except Exception:
                card_text = ""
            if "sponsored" in card_text.lower().splitlines()[:3]:
                continue
            href = await link.first.get_attribute("href")
            if not href or href in seen_urls:
                continue
            seen_urls.add(href)
            aria_name = await link.first.get_attribute("aria-label")
            cards.append(_parse_card_fallback(card_text, aria_name, href))
    else:
        links = page.locator(GMAPS_SELECTORS["place_link"])
        link_count = await links.count()
        for idx in range(min(link_count, max_results)):
            href = await links.nth(idx).get_attribute("href")
            if not href or href in seen_urls:
                continue
            seen_urls.add(href)
            aria_name = await links.nth(idx).get_attribute("aria-label")
            cards.append(_parse_card_fallback("", aria_name, href))

    logger.info("Discovered %d unique candidate listings", len(cards))
    return cards


async def _safe_first_text(page: Page, selector: str, timeout: int = 2_000) -> Optional[str]:
    locator = page.locator(selector)
    if await locator.count() == 0:
        return None
    try:
        return await locator.first.inner_text(timeout=timeout)
    except Exception:
        return None


async def _safe_first_attr(
    page: Page,
    selector: str,
    attr: str,
    timeout: int = 2_000,
) -> Optional[str]:
    locator = page.locator(selector)
    if await locator.count() == 0:
        return None
    try:
        return await locator.first.get_attribute(attr, timeout=timeout)
    except Exception:
        return None


async def extract_business_details(
    page: Page,
    place_url: str,
    card_fallback: Optional[dict[str, Any]] = None,
    timeout_ms: int = 30_000,
    wait_ms: int = 2_000,
) -> dict[str, Any]:
    """Open a Google Maps place page and extract structured business attributes."""
    fallback = card_fallback or {}
    await page.goto(place_url, wait_until="domcontentloaded", timeout=timeout_ms)
    await page.wait_for_timeout(wait_ms)

    body_text = await _safe_body_text(page)
    block_reason = detect_access_block(page.url, body_text)
    if block_reason:
        raise AccessBlockedError(block_reason)

    name = _strip_icons(await _safe_first_text(page, GMAPS_SELECTORS["detail_name"]))
    if not name:
        name = fallback.get("Business Name")

    category = _strip_icons(await _safe_first_text(page, GMAPS_SELECTORS["detail_category"]))
    if not category:
        category = fallback.get("Category")

    website = await _safe_first_attr(page, GMAPS_SELECTORS["detail_website"], "href")

    phone = None
    phone_attr = await _safe_first_attr(page, GMAPS_SELECTORS["detail_phone"], "data-item-id")
    if phone_attr and phone_attr.startswith("phone:tel:"):
        phone = phone_attr.removeprefix("phone:tel:").strip()
    if not phone:
        phone_aria = await _safe_first_attr(page, GMAPS_SELECTORS["detail_phone"], "aria-label")
        if phone_aria:
            phone = phone_aria.replace("Phone:", "").strip()
    if not phone:
        phone = fallback.get("Phone")

    rating = parse_rating_value(
        await _safe_first_attr(page, GMAPS_SELECTORS["rating_img"], "aria-label")
    )
    if rating is None:
        rating = parse_rating_value(await _safe_first_text(page, GMAPS_SELECTORS["rating_numeric"]))
    if rating is None:
        rating = fallback.get("Rating")

    reviews = None
    review_loc = page.locator(GMAPS_SELECTORS["reviews_aria"])
    review_count = await review_loc.count()
    for idx in range(review_count):
        aria = await review_loc.nth(idx).get_attribute("aria-label")
        parsed = parse_reviews_count(aria)
        if parsed is not None:
            reviews = parsed
            break
    if reviews is None:
        reviews = parse_reviews_count(await _safe_first_text(page, GMAPS_SELECTORS["rating_block"]))
    if reviews is None:
        reviews = fallback.get("Reviews")

    return {
        "Business Name": name,
        "Category": category,
        "Phone": phone,
        "Website": website,
        "Rating": rating,
        "Reviews": reviews,
        "Maps URL": place_url,
    }


class OpenStreetMapAdapter:
    """Permitted alternative business-data adapter using Nominatim and Overpass API (ODbL)."""

    NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
    OVERPASS_URL = "https://overpass-api.de/api/interpreter"

    def __init__(
        self,
        timeout: float = 20.0,
        user_agent: str = "GlobalLeadResearchBot/1.0 (+public-osm-business-discovery)",
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.timeout = timeout
        self.user_agent = user_agent
        self.transport = transport

    async def _geocode_bbox(
        self,
        client: httpx.AsyncClient,
        city: str,
        country: str,
    ) -> Optional[tuple[float, float, float, float]]:
        params = {"q": f"{city}, {country}", "format": "jsonv2", "limit": 1}
        response = await client.get(self.NOMINATIM_URL, params=params)
        response.raise_for_status()
        payload = response.json()
        if not payload:
            return None
        bbox = payload[0].get("boundingbox")
        if not bbox or len(bbox) != 4:
            return None
        south, north, west, east = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        return south, north, west, east

    def _build_overpass_query(
        self,
        bbox: tuple[float, float, float, float],
        max_results: int,
    ) -> str:
        south, north, west, east = bbox
        # Limit bbox span to keep Overpass queries lightweight and polite.
        lat_mid = (south + north) / 2.0
        lon_mid = (west + east) / 2.0
        south = max(south, lat_mid - 0.25)
        north = min(north, lat_mid + 0.25)
        west = max(west, lon_mid - 0.25)
        east = min(east, lon_mid + 0.25)
        area = f"{south:.4f},{west:.4f},{north:.4f},{east:.4f}"
        return (
            f"[out:json][timeout:25];("
            f'nwr["shop"~"furniture|interior_decoration|houseware|antiques|craft|wholesale"]({area});'
            f'nwr["craft"~"carpenter|handicraft|furniture|pottery"]({area});'
            f'nwr["office"~"company|export|import|trading"]({area});'
            f");out center {max(max_results * 3, 25)};"
        )

    async def scrape_city(
        self,
        keyword: str,
        city: str,
        country: str,
        max_results: int = 20,
    ) -> list[dict[str, Any]]:
        """Query OpenStreetMap Nominatim + Overpass API for commercial listings in a city."""
        headers = {"User-Agent": self.user_agent}
        async with httpx.AsyncClient(
            timeout=self.timeout,
            headers=headers,
            transport=self.transport,
            follow_redirects=True,
        ) as client:
            bbox = await self._geocode_bbox(client, city, country)
            if bbox is None:
                logger.warning("OSM geocoding returned no bounding box for %s, %s", city, country)
                return []

            query = self._build_overpass_query(bbox, max_results)
            response = await client.post(self.OVERPASS_URL, data={"data": query})
            response.raise_for_status()
            elements = response.json().get("elements", [])

        records: list[dict[str, Any]] = []
        for elem in elements:
            tags = elem.get("tags", {})
            name = tags.get("name")
            if not name:
                continue

            category = (
                tags.get("shop")
                or tags.get("craft")
                or tags.get("office")
                or tags.get("industrial")
                or "Business"
            ).replace("_", " ").title()
            phone = tags.get("phone") or tags.get("contact:phone")
            website = tags.get("website") or tags.get("contact:website")
            email = tags.get("email") or tags.get("contact:email")
            osm_type = elem.get("type", "node")
            osm_id = elem.get("id")
            osm_url = f"https://www.openstreetmap.org/{osm_type}/{osm_id}" if osm_id else None

            records.append(
                {
                    "Keyword": keyword,
                    "Country": country,
                    "City": city,
                    "Business Name": name,
                    "Category": category,
                    "Phone": phone,
                    "Email": email,
                    "Website": website,
                    "Rating": None,
                    "Reviews": None,
                    "Maps URL": osm_url,
                }
            )
            if len(records) >= max_results:
                break

        logger.info(
            "OSM Overpass adapter extracted %d records for %s, %s",
            len(records),
            city,
            country,
        )
        return records


class GoogleMapsScraper:
    """Asynchronous business discovery orchestrator with Playwright and OSM fallback."""

    def __init__(
        self,
        source: str = "google_maps",
        allow_fallback: bool = True,
        headless: bool = True,
        timeout_ms: int = 30_000,
        navigation_wait_ms: int = 3_000,
        scroll_pause_seconds: float = 1.5,
        max_scroll_attempts: int = 8,
        detail_delay_seconds: float = 1.0,
        max_results_per_city: int = 20,
        osm_adapter: Optional[OpenStreetMapAdapter] = None,
    ) -> None:
        self.source = source
        self.allow_fallback = allow_fallback
        self.headless = headless
        self.timeout_ms = timeout_ms
        self.navigation_wait_ms = navigation_wait_ms
        self.scroll_pause_seconds = scroll_pause_seconds
        self.max_scroll_attempts = max_scroll_attempts
        self.detail_delay_seconds = detail_delay_seconds
        self.max_results_per_city = max_results_per_city
        self.osm_adapter = osm_adapter or OpenStreetMapAdapter()
        self.last_source_used: str = source

    async def _scrape_google_maps(
        self,
        keyword: str,
        city: str,
        country: str,
    ) -> list[dict[str, Any]]:
        query = build_search_query(keyword, city, country)
        results: list[dict[str, Any]] = []
        browser: Optional[Browser] = None
        context: Optional[BrowserContext] = None

        async with async_playwright() as playwright:
            try:
                browser, context, page = await init_browser(
                    playwright,
                    headless=self.headless,
                    timeout_ms=self.timeout_ms,
                )
                await navigate_to_search(
                    page,
                    query=query,
                    timeout_ms=self.timeout_ms,
                    navigation_wait_ms=self.navigation_wait_ms,
                )
                cards = await discover_listing_cards(
                    page,
                    max_results=self.max_results_per_city,
                    max_scrolls=self.max_scroll_attempts,
                    scroll_pause_s=self.scroll_pause_seconds,
                )

                for idx, card in enumerate(cards):
                    place_url = card["Maps URL"]
                    try:
                        details = await extract_business_details(
                            page,
                            place_url=place_url,
                            card_fallback=card,
                            timeout_ms=self.timeout_ms,
                            wait_ms=min(self.navigation_wait_ms, 2_000),
                        )
                    except AccessBlockedError:
                        raise
                    except Exception as exc:
                        handle_scraping_error(f"detail extraction ({place_url})", exc)
                        details = {
                            "Business Name": card.get("Business Name"),
                            "Category": card.get("Category"),
                            "Phone": card.get("Phone"),
                            "Website": None,
                            "Rating": card.get("Rating"),
                            "Reviews": card.get("Reviews"),
                            "Maps URL": place_url,
                        }

                    results.append(
                        {
                            "Keyword": keyword,
                            "Country": country,
                            "City": city,
                            "Email": None,
                            **details,
                        }
                    )
                    if idx + 1 < len(cards) and self.detail_delay_seconds > 0:
                        await asyncio.sleep(self.detail_delay_seconds)
            finally:
                await close_browser(browser, context)

        return results

    async def scrape_city(
        self,
        keyword: str,
        city: str,
        country: str,
    ) -> list[dict[str, Any]]:
        """Discover business listings for a keyword and location, handling blocks gracefully."""
        if self.source == "osm_overpass":
            self.last_source_used = "osm_overpass"
            return await self.osm_adapter.scrape_city(
                keyword=keyword,
                city=city,
                country=country,
                max_results=self.max_results_per_city,
            )

        try:
            self.last_source_used = "google_maps"
            records = await self._scrape_google_maps(keyword, city, country)
            logger.info(
                "Google Maps scraper extracted %d listings for '%s' in %s, %s",
                len(records),
                keyword,
                city,
                country,
            )
            return records
        except AccessBlockedError as exc:
            handle_scraping_error(f"Google Maps search ({city}, {country})", exc)
            if not self.allow_fallback:
                raise
            logger.warning(
                "Falling back to permitted OpenStreetMap Overpass adapter for %s, %s",
                city,
                country,
            )
            self.last_source_used = "osm_overpass_fallback"
            return await self.osm_adapter.scrape_city(
                keyword=keyword,
                city=city,
                country=country,
                max_results=self.max_results_per_city,
            )
        except Exception as exc:
            handle_scraping_error(f"Google Maps search ({city}, {country})", exc)
            if not self.allow_fallback:
                return []
            logger.warning(
                "Falling back to OpenStreetMap Overpass adapter after error for %s, %s",
                city,
                country,
            )
            self.last_source_used = "osm_overpass_fallback"
            return await self.osm_adapter.scrape_city(
                keyword=keyword,
                city=city,
                country=country,
                max_results=self.max_results_per_city,
            )
