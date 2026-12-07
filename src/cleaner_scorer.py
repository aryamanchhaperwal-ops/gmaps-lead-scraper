"""Data cleaning, deduplication, B2B classification, and explainable lead scoring."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse, urlunparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline

from config import MASTER_CSV_COLUMNS
from src.email_enricher import is_valid_business_email

logger = logging.getLogger("gmaps_lead_scraper.cleaner_scorer")

MASTER_COLUMNS: tuple[str, ...] = MASTER_CSV_COLUMNS

PUA_GLYPHS_RE = re.compile(r"[\ue000-\uf8ff]")
WHITESPACE_RE = re.compile(r"\s+")
LEGAL_SUFFIX_RE = re.compile(
    r"\b(?:llc|inc|ltd|limited|corp|corporation|co|gmbh|ag|plc|pty|pvt|sarl|bv|sa|llp)\b\.?",
    re.IGNORECASE,
)

SHARED_HOSTING_AND_SOCIAL_DOMAINS: set[str] = {
    "facebook.com",
    "fb.com",
    "instagram.com",
    "linkedin.com",
    "x.com",
    "twitter.com",
    "youtube.com",
    "etsy.com",
    "amazon.com",
    "alibaba.com",
    "aliexpress.com",
    "blogspot.com",
    "wordpress.com",
    "wixsite.com",
    "sites.google.com",
    "shopify.com",
}

B2B_POSITIVE_TERMS: tuple[str, ...] = (
    "exporter",
    "export",
    "importer",
    "import",
    "manufacturer",
    "manufacturing",
    "wholesale",
    "wholesaler",
    "distributor",
    "supplier",
    "trading",
    "trade",
    "b2b",
    "factory",
    "showroom",
    "handicraft",
    "handicrafts",
    "decor",
    "interior",
    "furniture",
    "furnishing",
    "textile",
    "textiles",
    "home goods",
)

B2C_IRRELEVANT_TERMS: tuple[str, ...] = (
    "thrift",
    "secondhand",
    "second-hand",
    "consignment",
    "pawn",
    "cafe",
    "coffee",
    "restaurant",
    "bakery",
    "salon",
    "barber",
    "laundry",
    "supermarket",
    "grocery",
    "pharmacy",
    "florist",
    "pet shop",
    "repair",
)

# Curated labeled training profiles for the Scikit-learn B2B relevance classifier.
_TRAINING_CORPUS: list[tuple[str, int]] = [
    ("Decor Exporter Import export company home decor wholesale trade", 1),
    ("Home Decor Importer Furniture wholesaler trade showroom", 1),
    ("Luxury Home Textiles Import export company commercial trade", 1),
    ("Handicrafts Manufacturer and Exporter wholesale supplier", 1),
    ("Interior Decoration Wholesaler global sourcing distributor", 1),
    ("Artisan Brassware Ceramics Exporter factory direct manufacturer", 1),
    ("Home Furnishings Distributor trade supplier b2b showroom", 1),
    ("International Trading LLC home accessories importer exporter", 1),
    ("Wood Furniture Manufacturer export quality commercial wholesale", 1),
    ("Textiles Weaving Mill manufacturer exporter home linen", 1),
    ("Corner Thrift Store consignment secondhand clothing shop", 0),
    ("Neighborhood Coffee Shop cafe bakery pastry retail", 0),
    ("Downtown Supermarket grocery store daily essentials", 0),
    ("Hair Salon Beauty Parlour spa manicure services", 0),
    ("Local Flower Shop florist wedding bouquet retail", 0),
    ("Used Furniture Repair Pawn Shop local retail", 0),
    ("City Pharmacy drugstore clinic healthcare retail", 0),
    ("Auto Repair Garage car wash detailing service", 0),
    ("Pet Grooming Shop pet food retail local store", 0),
    ("Fast Food Restaurant takeaway pizza burger diner", 0),
]


def _is_nullish(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if pd.isna(value):
        return True
    if isinstance(value, str) and value.strip().lower() in {"", "nan", "none", "null", "n/a", "na"}:
        return True
    return False


def clean_business_name(value: Any) -> Optional[str]:
    """Strip icons, non-breaking spaces, and stray whitespace from a business name."""
    if _is_nullish(value):
        return None
    text = PUA_GLYPHS_RE.sub(" ", str(value))
    text = text.replace("\u00a0", " ").replace("\u200b", " ")
    text = WHITESPACE_RE.sub(" ", text).strip(" \t\r\n-|·")
    return text or None


def normalize_phone(value: Any) -> Optional[str]:
    """Normalize phone numbers to clean international/digit format or return None."""
    if _is_nullish(value):
        return None
    text = str(value).strip()
    text = re.sub(r"^phone:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^tel:\s*", "", text, flags=re.IGNORECASE)
    text = PUA_GLYPHS_RE.sub("", text).strip()

    has_plus = text.startswith("+")
    digits = re.sub(r"\D", "", text)
    if digits.startswith("00") and len(digits) > 8:
        digits = digits[2:]
        has_plus = True
    if len(digits) < 7 or len(digits) > 15:
        return None
    return f"+{digits}" if has_plus else digits


def clean_website_url(value: Any) -> Optional[str]:
    """Clean and normalize business website URLs, stripping tracking query parameters."""
    if _is_nullish(value):
        return None
    candidate = str(value).strip()
    if any(candidate.lower().startswith(bad) for bad in ("mailto:", "tel:", "javascript:", "data:")):
        return None
    if " " in candidate:
        return None
    if not re.match(r"^https?://", candidate, re.IGNORECASE):
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"} or "." not in parsed.netloc:
        return None

    host = parsed.netloc.lower()
    if host.endswith("google.com") and parsed.path == "/url":
        unwrapped = parse_qs(parsed.query).get("q", [None])[0]
        return clean_website_url(unwrapped)

    clean_path = parsed.path or ""
    return urlunparse((parsed.scheme.lower(), host, clean_path, "", "", ""))


def extract_domain(url: Any) -> Optional[str]:
    """Extract normalized host domain (without www.) from a cleaned website URL."""
    cleaned = clean_website_url(url)
    if not cleaned:
        return None
    host = urlparse(cleaned).netloc.lower().removeprefix("www.")
    return host or None


def normalize_category(value: Any) -> Optional[str]:
    """Normalize business category text and handle missing values cleanly."""
    if _is_nullish(value):
        return None
    text = PUA_GLYPHS_RE.sub(" ", str(value))
    text = WHITESPACE_RE.sub(" ", text).strip(" \t\r\n·-")
    if not text:
        return None
    return text.title()


def clean_email_field(value: Any) -> Optional[str]:
    """Normalize single or semicolon-separated email fields and drop invalid items."""
    if _is_nullish(value):
        return None
    valid: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[;,]", str(value)):
        addr = unquote(part).strip().lower()
        if is_valid_business_email(addr) and addr not in seen:
            seen.add(addr)
            valid.append(addr)
    return "; ".join(valid) if valid else None


def parse_rating(value: Any) -> Optional[float]:
    """Parse rating values in [0.0, 5.0] safely."""
    if _is_nullish(value):
        return None
    try:
        rating = float(str(value).replace(",", ".").strip())
    except ValueError:
        return None
    return round(rating, 2) if 0.0 <= rating <= 5.0 else None


def parse_reviews(value: Any) -> Optional[int]:
    """Parse integer review counts safely without turning float '.0' into an extra zero."""
    if _is_nullish(value):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value) if int(value) >= 0 else None
    if isinstance(value, (float, np.floating)):
        return int(value) if value >= 0 else None

    text = str(value).strip().replace(",", "")
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        return int(float(text))
    match = re.search(r"(\d+)", text)
    if not match:
        return None
    return int(match.group(1))


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize all fields, remove malformed rows without a Business Name, and align schema."""
    if df is None or df.empty:
        return pd.DataFrame(columns=list(MASTER_COLUMNS))

    work = df.copy()
    for col in MASTER_COLUMNS:
        if col not in work.columns:
            work[col] = None

    work["Keyword"] = work["Keyword"].apply(lambda v: None if _is_nullish(v) else str(v).strip())
    work["Country"] = work["Country"].apply(lambda v: None if _is_nullish(v) else str(v).strip())
    work["City"] = work["City"].apply(lambda v: None if _is_nullish(v) else str(v).strip())
    work["Business Name"] = work["Business Name"].apply(clean_business_name)
    work["Category"] = work["Category"].apply(normalize_category)
    work["Phone"] = work["Phone"].apply(normalize_phone)
    work["Email"] = work["Email"].apply(clean_email_field)
    work["Website"] = work["Website"].apply(clean_website_url)
    work["Rating"] = work["Rating"].apply(parse_rating)
    work["Reviews"] = pd.Series(
        [parse_reviews(v) for v in work["Reviews"]],
        index=work.index,
        dtype="Int64",
    )
    work["Maps URL"] = work["Maps URL"].apply(lambda v: None if _is_nullish(v) else str(v).strip())

    # Drop malformed rows missing a valid Business Name.
    work = work[work["Business Name"].notna()].copy()
    work = work[list(MASTER_COLUMNS)].reset_index(drop=True)
    return work


def _canonical_name_key(name: Optional[str]) -> str:
    if not name:
        return ""
    stripped = LEGAL_SUFFIX_RE.sub(" ", name.lower())
    stripped = re.sub(r"[^a-z0-9\s]", " ", stripped)
    return WHITESPACE_RE.sub(" ", stripped).strip()


def _name_tokens(name: Optional[str]) -> set[str]:
    key = _canonical_name_key(name)
    return {tok for tok in key.split() if len(tok) > 1}


def _names_compatible(name_a: Optional[str], name_b: Optional[str]) -> bool:
    tokens_a = _name_tokens(name_a)
    tokens_b = _name_tokens(name_b)
    if not tokens_a or not tokens_b:
        return False
    overlap = len(tokens_a & tokens_b)
    min_len = min(len(tokens_a), len(tokens_b))
    return (overlap / min_len) >= 0.5


def _completeness_score(row: pd.Series) -> int:
    weights = {
        "Email": 4,
        "Website": 3,
        "Phone": 2,
        "Category": 1,
        "Rating": 1,
        "Reviews": 1,
    }
    score = 0
    for col, weight in weights.items():
        if not _is_nullish(row.get(col)):
            score += weight
    return score


def deduplicate_leads(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate businesses across phone, custom domain, and name+geography keys."""
    if df is None or df.empty:
        return pd.DataFrame(columns=list(MASTER_COLUMNS))

    work = df.reset_index(drop=True).copy()
    n_rows = len(work)
    parent = list(range(n_rows))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    phone_buckets: dict[str, list[int]] = {}
    domain_buckets: dict[str, list[int]] = {}
    name_geo_buckets: dict[tuple[str, str, str], list[int]] = {}

    for idx, row in work.iterrows():
        city_key = (row.get("City") or "").strip().lower()
        country_key = (row.get("Country") or "").strip().lower()
        name_key = _canonical_name_key(row.get("Business Name"))

        if name_key:
            name_geo_buckets.setdefault((name_key, city_key, country_key), []).append(idx)

        phone = row.get("Phone")
        if isinstance(phone, str) and phone:
            digits = re.sub(r"\D", "", phone)
            if len(digits) >= 7:
                phone_buckets.setdefault(digits, []).append(idx)

        domain = extract_domain(row.get("Website"))
        if domain and domain not in SHARED_HOSTING_AND_SOCIAL_DOMAINS:
            domain_buckets.setdefault(domain, []).append(idx)

    # 1. Exact canonical name + city + country duplicates.
    for indices in name_geo_buckets.values():
        for other in indices[1:]:
            union(indices[0], other)

    # 2. Phone matches (same city, or exact canonical name match across cities without conflicting domains).
    for indices in phone_buckets.values():
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                a, b = indices[i], indices[j]
                same_city = (work.at[a, "City"] or "").lower() == (work.at[b, "City"] or "").lower()
                domain_a = extract_domain(work.at[a, "Website"])
                domain_b = extract_domain(work.at[b, "Website"])
                domains_conflict = bool(domain_a and domain_b and domain_a != domain_b)
                if same_city or (
                    not domains_conflict
                    and _names_compatible(work.at[a, "Business Name"], work.at[b, "Business Name"])
                ):
                    union(a, b)

    # 3. Business domain matches (within same city to avoid merging distinct regional branches).
    for indices in domain_buckets.values():
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                a, b = indices[i], indices[j]
                same_city = (work.at[a, "City"] or "").lower() == (work.at[b, "City"] or "").lower()
                same_country = (work.at[a, "Country"] or "").lower() == (work.at[b, "Country"] or "").lower()
                if same_city and same_country:
                    union(a, b)

    clusters: dict[int, list[int]] = {}
    for idx in range(n_rows):
        clusters.setdefault(find(idx), []).append(idx)

    merged_rows: list[dict[str, Any]] = []
    for indices in clusters.values():
        # Pick the richest record as primary, then coalesce missing values from duplicates.
        ranked = sorted(indices, key=lambda idx: _completeness_score(work.iloc[idx]), reverse=True)
        base = work.iloc[ranked[0]].to_dict()
        for other_idx in ranked[1:]:
            other = work.iloc[other_idx]
            for col in MASTER_COLUMNS:
                if _is_nullish(base.get(col)) and not _is_nullish(other.get(col)):
                    base[col] = other[col]
        merged_rows.append(base)

    result = pd.DataFrame(merged_rows, columns=list(MASTER_COLUMNS)).reset_index(drop=True)
    logger.info("Deduplicated %d records down to %d unique leads", n_rows, len(result))
    return result


class B2BRelevanceClassifier:
    """Scikit-learn TF-IDF + LogisticRegression classifier for B2B vs B2C relevance."""

    def __init__(self) -> None:
        texts = [text for text, _ in _TRAINING_CORPUS]
        labels = [label for _, label in _TRAINING_CORPUS]
        self.pipeline: Pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
                ("clf", LogisticRegression(C=2.0, max_iter=500, random_state=42)),
            ]
        )
        self.pipeline.fit(texts, labels)
        self.similarity_vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self.similarity_vectorizer.fit(texts)

    def predict_b2b_probability(self, business_name: str, category: str) -> float:
        """Return predicted probability [0.0, 1.0] that a business is B2B relevant."""
        text = f"{business_name} {category}".strip()
        if not text:
            return 0.0
        proba = float(self.pipeline.predict_proba([text])[0][1])
        return round(proba, 4)

    def keyword_similarity(self, text: str, keyword: str) -> float:
        """Compute TF-IDF cosine similarity between business profile text and search keyword."""
        if not text.strip() or not keyword.strip():
            return 0.0
        vectors = self.similarity_vectorizer.transform([text, keyword])
        sim = float(cosine_similarity(vectors[0], vectors[1])[0][0])
        return round(sim, 4)


@lru_cache(maxsize=1)
def get_b2b_classifier() -> B2BRelevanceClassifier:
    """Return cached Scikit-learn B2B relevance classifier."""
    return B2BRelevanceClassifier()


def classify_b2b_relevance(
    business_name: Optional[str],
    category: Optional[str],
    keyword: str = "Decor Exporter",
    use_ml: bool = True,
) -> dict[str, Any]:
    """Classify whether a business is B2B-relevant versus irrelevant B2C retail."""
    profile = f"{business_name or ''} {category or ''}".lower()
    pos_hits = sum(1 for term in B2B_POSITIVE_TERMS if term in profile)
    neg_hits = sum(1 for term in B2C_IRRELEVANT_TERMS if term in profile)

    ml_prob = 0.5
    ml_sim = 0.0
    if use_ml:
        clf = get_b2b_classifier()
        ml_prob = clf.predict_b2b_probability(business_name or "", category or "")
        ml_sim = clf.keyword_similarity(profile, keyword)

    if neg_hits > 0 and pos_hits == 0:
        is_b2b = False
    elif pos_hits > 0:
        is_b2b = True
    elif use_ml:
        is_b2b = ml_prob >= 0.55
    else:
        is_b2b = False

    return {
        "is_b2b_relevant": is_b2b,
        "positive_hits": pos_hits,
        "negative_hits": neg_hits,
        "ml_probability": ml_prob,
        "keyword_similarity": ml_sim,
    }


def score_lead_with_breakdown(
    record: dict[str, Any] | pd.Series,
    keyword: str = "Decor Exporter",
    use_ml: bool = True,
    high_threshold: int = 70,
    medium_threshold: int = 40,
) -> dict[str, Any]:
    """Compute an explainable 0-100 lead score and HIGH/MEDIUM/LOW tier."""
    name = "" if _is_nullish(record.get("Business Name")) else str(record.get("Business Name"))
    category = "" if _is_nullish(record.get("Category")) else str(record.get("Category"))
    website = clean_website_url(record.get("Website"))
    email = clean_email_field(record.get("Email"))
    phone = normalize_phone(record.get("Phone"))
    rating = parse_rating(record.get("Rating"))
    reviews = parse_reviews(record.get("Reviews"))

    relevance = classify_b2b_relevance(name, category, keyword=keyword, use_ml=use_ml)
    profile_lower = f"{name} {category}".lower()

    # 1. Category & B2B trade relevance (0-30 pts, penalized if clearly B2C).
    strong_b2b_terms = ("exporter", "export", "importer", "import", "manufacturer", "wholesale", "wholesaler", "distributor", "trading")
    has_strong_b2b = any(term in profile_lower for term in strong_b2b_terms)
    if has_strong_b2b:
        category_pts = 30
    elif relevance["positive_hits"] > 0:
        category_pts = 18
    elif relevance["negative_hits"] > 0:
        category_pts = 0
    else:
        category_pts = 8

    # 2. Search keyword relevance (0-15 pts).
    kw_tokens = {tok for tok in re.findall(r"[a-z0-9]+", keyword.lower()) if len(tok) > 2}
    matched_kw = sum(1 for tok in kw_tokens if tok in profile_lower)
    keyword_pts = int(round(15 * (matched_kw / len(kw_tokens)))) if kw_tokens else 0

    # 3. Scikit-learn NLP relevance extension (0-15 pts).
    ml_pts = int(round(15 * relevance["ml_probability"])) if use_ml else (10 if relevance["is_b2b_relevant"] else 0)

    # 4. Website availability (0-15 pts).
    domain = extract_domain(website)
    if website and domain and domain not in SHARED_HOSTING_AND_SOCIAL_DOMAINS:
        website_pts = 15
    elif website:
        website_pts = 6
    else:
        website_pts = 0

    # 5. Public email availability (0-15 pts).
    email_pts = 15 if email else 0

    # 6. Phone availability (0-5 pts).
    phone_pts = 5 if phone else 0

    # 7. Profile completeness & reputation signals (0-5 pts).
    completeness_pts = 0
    if rating is not None and rating >= 3.5:
        completeness_pts += 3
    elif rating is not None:
        completeness_pts += 1
    if reviews is not None and reviews > 0:
        completeness_pts += 2

    total_score = category_pts + keyword_pts + ml_pts + website_pts + email_pts + phone_pts + completeness_pts
    if relevance["negative_hits"] > 0 and not has_strong_b2b:
        total_score = max(0, total_score - 20)

    if total_score >= high_threshold and relevance["is_b2b_relevant"]:
        tier = "HIGH"
    elif total_score >= medium_threshold:
        tier = "MEDIUM"
    else:
        tier = "LOW"

    return {
        "score": total_score,
        "tier": tier,
        "is_b2b_relevant": relevance["is_b2b_relevant"],
        "ml_probability": relevance["ml_probability"],
        "breakdown": {
            "category_b2b": category_pts,
            "keyword_match": keyword_pts,
            "ml_nlp": ml_pts,
            "website": website_pts,
            "email": email_pts,
            "phone": phone_pts,
            "completeness": completeness_pts,
        },
    }


def score_leads(
    df: pd.DataFrame,
    keyword: str = "Decor Exporter",
    use_ml: bool = True,
    high_threshold: int = 70,
    medium_threshold: int = 40,
) -> pd.DataFrame:
    """Assign HIGH/MEDIUM/LOW Lead Score labels to every record in a DataFrame."""
    if df is None or df.empty:
        return pd.DataFrame(columns=list(MASTER_COLUMNS))

    work = df.copy()
    scores: list[str] = []
    numeric_scores: list[int] = []
    for _, row in work.iterrows():
        row_keyword = row.get("Keyword") if not _is_nullish(row.get("Keyword")) else keyword
        res = score_lead_with_breakdown(
            row,
            keyword=str(row_keyword),
            use_ml=use_ml,
            high_threshold=high_threshold,
            medium_threshold=medium_threshold,
        )
        scores.append(res["tier"])
        numeric_scores.append(res["score"])

    work["Lead Score"] = scores
    work["_numeric_score"] = numeric_scores
    work = work.sort_values(by=["_numeric_score", "Business Name"], ascending=[False, True])
    work = work.drop(columns=["_numeric_score"]).reset_index(drop=True)
    return work[list(MASTER_COLUMNS)]


def process_leads(
    records: list[dict[str, Any]] | pd.DataFrame,
    keyword: str = "Decor Exporter",
    use_ml: bool = True,
) -> pd.DataFrame:
    """Run full cleaning, deduplication, and lead scoring pipeline on raw lead records."""
    df = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    cleaned = clean_dataframe(df)
    deduped = deduplicate_leads(cleaned)
    scored = score_leads(deduped, keyword=keyword, use_ml=use_ml)
    return scored
