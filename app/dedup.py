"""URL/title normalisation and duplicate detection."""

from __future__ import annotations

import html
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Iterable, Mapping
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_PARAMS = {
    "fbclid", "gclid", "dclid", "msclkid", "yclid", "oc", "ref", "ref_src", "ref_url",
    "igshid", "mc_cid", "mc_eid", "_ga", "_gl", "spm", "cmpid", "guccounter",
}

STOPWORDS = {
    # English
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "at", "by",
    "from", "is", "are", "was", "were", "be", "as", "its", "it", "this", "that", "new",
    "after", "over", "into", "about", "how", "why", "what", "will", "has", "have",
    # Persian
    "و", "در", "به", "از", "که", "این", "آن", "با", "برای", "را", "تا", "بر", "یک",
    "می", "شود", "شد", "است", "هست", "های", "ها", "هم", "یا", "اما", "پس", "چه",
    "چرا", "چگونه", "بعد", "پیش", "روی", "بین", "شده", "کرد", "کند", "دارد", "دارند",
}

_ARABIC_MAP = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه",
    "أ": "ا", "إ": "ا", "آ": "ا", "ؤ": "و", "ئ": "ی",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4", "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4", "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
})

_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_NON_WORD = re.compile(r"[^\w\s]+", re.UNICODE)
_SPACES = re.compile(r"\s+")


def normalize_url(url: str) -> str:
    """Canonical URL: no tracking params, no fragment, sorted query, no trailing slash."""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        return url
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    if (scheme == "http" and host.endswith(":80")) or (scheme == "https" and host.endswith(":443")):
        host = host.rsplit(":", 1)[0]
    query_pairs = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not (k.lower().startswith("utm_") or k.lower() in TRACKING_PARAMS)
    ]
    query_pairs.sort()
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    if not path:
        path = "/"
    return urlunsplit((scheme, host, path, urlencode(query_pairs), ""))


def normalize_title(title: str) -> str:
    """Normalise title text for comparisons (case, Arabic/Persian letters, punctuation)."""
    text = html.unescape(title or "")
    text = unicodedata.normalize("NFKC", text).translate(_ARABIC_MAP)
    text = _DIACRITICS.sub("", text)
    text = text.casefold()
    text = _NON_WORD.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    return text


def normalize_match_text(text: str) -> str:
    """Like normalize_title but keeps ZWNJ as space for Persian keyword matching."""
    text = html.unescape(text or "").replace("\u200c", " ")
    return normalize_title(text)


def title_tokens(normalized_title: str) -> set[str]:
    return {t for t in normalized_title.split() if len(t) >= 2 and t not in STOPWORDS}


def title_similarity(a_norm: str, b_norm: str) -> float:
    """Similarity in [0, 1] from string ratio and token Jaccard overlap."""
    if not a_norm or not b_norm:
        return 0.0
    if a_norm == b_norm:
        return 1.0
    ratio = SequenceMatcher(None, a_norm, b_norm).ratio()
    ta, tb = title_tokens(a_norm), title_tokens(b_norm)
    if ta and tb:
        jaccard = len(ta & tb) / len(ta | tb)
        # Containment helps when one title adds a short suffix/prefix.
        containment = len(ta & tb) / min(len(ta), len(tb))
        token_score = max(jaccard, containment * 0.9 if len(ta & tb) >= 3 else 0.0)
    else:
        token_score = 0.0
    return max(ratio, token_score)


def find_duplicate(
    canonical_url: str,
    title_norm: str,
    existing: Iterable[Mapping[str, Any]],
    threshold: float = 0.82,
) -> tuple[Mapping[str, Any] | None, str | None]:
    """Find an existing item matching by URL, exact title, or similar title.

    Returns (matched_item, kind) where kind is 'url' | 'title' | 'similar' | None.
    """
    canonical_url = normalize_url(canonical_url)
    best: Mapping[str, Any] | None = None
    best_score = 0.0
    for item in existing:
        if canonical_url and item.get("canonical_url") == canonical_url:
            return item, "url"
    for item in existing:
        other_norm = str(item.get("title_norm") or normalize_title(str(item.get("title") or "")))
        if title_norm and other_norm == title_norm:
            return item, "title"
    if not title_norm:
        return None, None
    for item in existing:
        other_norm = str(item.get("title_norm") or normalize_title(str(item.get("title") or "")))
        score = title_similarity(title_norm, other_norm)
        if score >= threshold and score > best_score:
            best, best_score = item, score
    if best is not None:
        return best, "similar"
    return None, None


def passes_keyword_filter(title: str, summary: str, include: Iterable[str], exclude: Iterable[str]) -> bool:
    """For general feeds (IRNA/ISNA): keep items mentioning at least one tech keyword."""
    text = normalize_match_text(f"{title} {summary}")
    include_list = [normalize_match_text(k) for k in include if k]
    exclude_list = [normalize_match_text(k) for k in exclude if k]
    if any(k and k in text for k in exclude_list):
        return False
    if include_list:
        return any(k in text for k in include_list)
    return True
