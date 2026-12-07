"""Asynchronous website enrichment module for public business emails and social links."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger("gmaps_lead_scraper.email_enricher")

EMAIL_REGEX = re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,24}\b")

IGNORED_EMAIL_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".css",
    ".js",
    ".woff",
    ".woff2",
)

IGNORED_EMAIL_DOMAINS: set[str] = {
    "example.com",
    "example.org",
    "test.com",
    "sentry.io",
    "wixpress.com",
    "domain.com",
    "email.com",
    "yoursite.com",
}

SOCIAL_PLATFORM_RULES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "linkedin": (("linkedin.com",), ("/sharing/", "/sharearticle", "/share")),
    "instagram": (("instagram.com",), ("/p/", "/reel/", "/explore/")),
    "facebook": (("facebook.com", "fb.com"), ("/sharer", "/share.php", "/dialog/")),
    "x": (("x.com", "twitter.com"), ("/intent/", "/share")),
}

PREFERRED_EMAIL_LOCAL_PARTS: tuple[str, ...] = (
    "export",
    "exports",
    "trade",
    "wholesale",
    "b2b",
    "sales",
    "business",
    "contact",
    "info",
    "hello",
)

DEFAULT_ENRICHMENT_PATHS: tuple[str, ...] = (
    "",
    "/contact",
    "/contact-us",
    "/about",
    "/about-us",
)


def normalize_website_url(raw_url: Any) -> Optional[str]:
    """Validate and normalize a public HTTP(S) website URL."""
    if raw_url is None or not isinstance(raw_url, str):
        return None
    candidate = raw_url.strip()
    if not candidate or candidate.lower() in {"none", "nan", "null", "n/a"}:
        return None
    if any(candidate.lower().startswith(bad) for bad in ("mailto:", "tel:", "javascript:", "data:")):
        return None
    if " " in candidate:
        return None

    if not re.match(r"^https?://", candidate, re.IGNORECASE):
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    if not parsed.netloc or "." not in parsed.netloc:
        return None

    host = parsed.netloc.lower()
    if host.endswith("google.com") and parsed.path == "/url":
        target = parse_qs(parsed.query).get("q", [None])[0]
        return normalize_website_url(target)

    path = parsed.path or ""
    return urlunparse((parsed.scheme.lower(), host, path, "", "", ""))


def _normalize_social_url(raw_url: str) -> Optional[str]:
    cleaned = normalize_website_url(raw_url)
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    clean_path = parsed.path.rstrip("/")
    return urlunparse((parsed.scheme, parsed.netloc, clean_path, "", "", ""))


def is_valid_business_email(raw_email: str) -> bool:
    """Return True if the email is a plausible public business contact (not telemetry/asset)."""
    email = raw_email.strip().lower()
    if not re.fullmatch(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,24}", email):
        return False
    if any(email.endswith(ext) for ext in IGNORED_EMAIL_EXTENSIONS):
        return False

    local_part, _, domain = email.partition("@")
    if not local_part or "." not in domain:
        return False
    if any(domain == blocked or domain.endswith(f".{blocked}") for blocked in IGNORED_EMAIL_DOMAINS):
        return False
    if "sentry" in domain.split(".") or domain.startswith("sentry-"):
        return False
    if len(local_part) >= 24 and re.fullmatch(r"[0-9a-f]+", local_part):
        return False
    return True


def extract_emails_from_html(html: str, site_domain: Optional[str] = None) -> list[str]:
    """Extract, validate, and rank unique business emails from HTML text and mailto links."""
    soup = BeautifulSoup(html, "html.parser")
    candidates: list[str] = []

    for anchor in soup.select('a[href^="mailto:"]'):
        href = anchor.get("href", "")
        raw_part = unquote(href.removeprefix("mailto:").split("?", 1)[0]).strip()
        if raw_part:
            candidates.extend(EMAIL_REGEX.findall(raw_part))

    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()

    text_blob = soup.get_text(" ", strip=True)
    candidates.extend(EMAIL_REGEX.findall(text_blob))

    seen: set[str] = set()
    valid_emails: list[str] = []
    for raw_email in candidates:
        email = unquote(raw_email).strip().strip(".,;:<>\"'()").lower()
        if not email or email in seen or not is_valid_business_email(email):
            continue
        seen.add(email)
        valid_emails.append(email)

    def _priority(addr: str) -> tuple[int, int, str]:
        local_part, _, domain = addr.partition("@")
        domain_match = 0 if (site_domain and domain.endswith(site_domain)) else 1
        prefix_rank = next(
            (idx for idx, prefix in enumerate(PREFERRED_EMAIL_LOCAL_PARTS) if local_part.startswith(prefix)),
            len(PREFERRED_EMAIL_LOCAL_PARTS),
        )
        return (domain_match, prefix_rank, addr)

    return sorted(valid_emails, key=_priority)


def extract_social_links_from_html(html: str, base_url: str) -> dict[str, list[str]]:
    """Extract and deduplicate LinkedIn, Instagram, Facebook, and X URLs from anchor tags."""
    soup = BeautifulSoup(html, "html.parser")
    found: dict[str, list[str]] = {platform: [] for platform in SOCIAL_PLATFORM_RULES}
    seen_per_platform: dict[str, set[str]] = {platform: set() for platform in SOCIAL_PLATFORM_RULES}

    for anchor in soup.find_all("a", href=True):
        absolute_href = urljoin(base_url, str(anchor["href"]).strip())
        normalized = _normalize_social_url(absolute_href)
        if not normalized:
            continue
        parsed = urlparse(normalized)
        host = parsed.netloc.removeprefix("www.")
        path = parsed.path.lower()

        for platform, (allowed_hosts, excluded_paths) in SOCIAL_PLATFORM_RULES.items():
            if not any(host == h or host.endswith(f".{h}") for h in allowed_hosts):
                continue
            if not path or path == "/" or any(bad in path for bad in excluded_paths):
                continue
            if normalized not in seen_per_platform[platform]:
                seen_per_platform[platform].add(normalized)
                found[platform].append(normalized)

    return found


class EmailEnricher:
    """Asynchronous website crawler extracting public emails and social media profiles."""

    def __init__(
        self,
        timeout: float = 10.0,
        max_concurrency: int = 4,
        paths: tuple[str, ...] = DEFAULT_ENRICHMENT_PATHS,
        respect_robots_txt: bool = True,
        user_agent: str = "GlobalLeadResearchBot/1.0 (+public-business-enrichment)",
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.timeout = timeout
        self.max_concurrency = max(1, max_concurrency)
        self.paths = paths
        self.respect_robots_txt = respect_robots_txt
        self.user_agent = user_agent
        self.transport = transport
        self._robots_cache: dict[str, Optional[RobotFileParser]] = {}
        self._robots_lock = asyncio.Lock()

    async def _get_robot_parser(
        self,
        client: httpx.AsyncClient,
        origin: str,
    ) -> Optional[RobotFileParser]:
        async with self._robots_lock:
            if origin in self._robots_cache:
                return self._robots_cache[origin]

            robots_url = f"{origin}/robots.txt"
            parser: Optional[RobotFileParser] = None
            try:
                response = await client.get(robots_url)
                if response.status_code == 200:
                    parser = RobotFileParser()
                    parser.parse(response.text.splitlines())
                elif response.status_code in {401, 403}:
                    # Deny crawling when robots.txt access itself is restricted.
                    parser = RobotFileParser()
                    parser.parse(["User-agent: *", "Disallow: /"])
            except Exception as exc:
                logger.debug("Could not fetch robots.txt at %s: %s", robots_url, exc)

            self._robots_cache[origin] = parser
            return parser

    async def is_allowed_by_robots(self, client: httpx.AsyncClient, url: str) -> bool:
        """Check whether the target URL is permitted by the site's robots.txt policy."""
        if not self.respect_robots_txt:
            return True
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        parser = await self._get_robot_parser(client, origin)
        if parser is None:
            return True
        return parser.can_fetch(self.user_agent, url)

    async def _fetch_page_html(self, client: httpx.AsyncClient, url: str) -> Optional[str]:
        if not await self.is_allowed_by_robots(client, url):
            logger.debug("Skipping %s due to robots.txt disallow rule", url)
            return None

        try:
            response = await client.get(url)
            if response.status_code != 200:
                return None
            content_type = response.headers.get("content-type", "").lower()
            if content_type and "html" not in content_type and "text" not in content_type:
                return None
            return response.text
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            logger.debug("HTTP request error for %s: %s", url, exc)
            return None
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.debug("Unexpected fetch error for %s: %s", url, exc)
            return None

    async def enrich_website(
        self,
        client: httpx.AsyncClient,
        website_url: Any,
    ) -> dict[str, Any]:
        """Crawl permitted contact/about pages for one website and extract contacts."""
        normalized_url = normalize_website_url(website_url)
        empty_socials: dict[str, list[str]] = {k: [] for k in SOCIAL_PLATFORM_RULES}
        if not normalized_url:
            return {
                "Website": None,
                "emails": [],
                "Email": None,
                "Social Links": empty_socials,
            }

        parsed = urlparse(normalized_url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        site_domain = parsed.netloc.removeprefix("www.")

        candidate_urls: list[str] = []
        seen_targets: set[str] = set()
        for url in [normalized_url, *(f"{origin}{path}" for path in self.paths)]:
            clean_target = url.rstrip("/") or f"{origin}/"
            if clean_target not in seen_targets:
                seen_targets.add(clean_target)
                candidate_urls.append(url)

        all_emails: list[str] = []
        seen_emails: set[str] = set()
        socials: dict[str, list[str]] = {k: [] for k in SOCIAL_PLATFORM_RULES}
        seen_socials: dict[str, set[str]] = {k: set() for k in SOCIAL_PLATFORM_RULES}

        for target_url in candidate_urls:
            html = await self._fetch_page_html(client, target_url)
            if not html:
                continue

            for email in extract_emails_from_html(html, site_domain=site_domain):
                if email not in seen_emails:
                    seen_emails.add(email)
                    all_emails.append(email)

            page_socials = extract_social_links_from_html(html, base_url=target_url)
            for platform, urls in page_socials.items():
                for link in urls:
                    if link not in seen_socials[platform]:
                        seen_socials[platform].add(link)
                        socials[platform].append(link)

        return {
            "Website": normalized_url,
            "emails": all_emails,
            "Email": "; ".join(all_emails) if all_emails else None,
            "Social Links": socials,
        }

    async def enrich_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Asynchronously enrich a batch of business records with emails and social profiles."""
        if not records:
            return []

        semaphore = asyncio.Semaphore(self.max_concurrency)
        headers = {"User-Agent": self.user_agent}

        async with httpx.AsyncClient(
            timeout=self.timeout,
            headers=headers,
            transport=self.transport,
            follow_redirects=True,
        ) as client:
            async def _process_one(record: dict[str, Any]) -> dict[str, Any]:
                updated = dict(record)
                async with semaphore:
                    enrichment = await self.enrich_website(client, record.get("Website"))

                existing_email = record.get("Email")
                merged_emails: list[str] = []
                if isinstance(existing_email, str) and existing_email.strip():
                    for item in existing_email.split(";"):
                        clean_item = item.strip().lower()
                        if clean_item and clean_item not in merged_emails:
                            merged_emails.append(clean_item)
                for found_email in enrichment["emails"]:
                    if found_email not in merged_emails:
                        merged_emails.append(found_email)

                updated["Website"] = enrichment["Website"] or record.get("Website")
                updated["Email"] = "; ".join(merged_emails) if merged_emails else None
                updated["Social Links"] = enrichment["Social Links"]
                return updated

            return await asyncio.gather(*(_process_one(rec) for rec in records))
