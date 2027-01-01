"""Helpers for keeping secrets and URL query tokens out of logs/UI/DB errors."""

from __future__ import annotations

import re
from typing import Iterable
from urllib.parse import urlsplit, urlunsplit

REDACTED = "***REDACTED***"
_URL_RE = re.compile(r"https?://[^\s<>'\"`]+", re.IGNORECASE)
_QUERY_SECRET_RE = re.compile(
    r"((?:token|key|api[_-]?key|secret|password|passwd|auth|signature|sig|access_token)\s*=\s*)([^&\s]+)",
    re.IGNORECASE,
)


def redact_url(url: str) -> str:
    """Strip credentials and redact query/fragment values from a URL for display/errors."""
    raw = str(url or "").strip()
    try:
        parts = urlsplit(raw)
    except ValueError:
        return REDACTED
    if not parts.scheme and not parts.netloc:
        return raw
    netloc = parts.hostname or ""
    if ":" in netloc:
        netloc = f"[{netloc}]"
    try:
        port = parts.port
    except ValueError:
        port = None
    if port:
        netloc = f"{netloc}:{port}"
    if parts.username is not None or parts.password is not None:
        netloc = f"{REDACTED}@{netloc}" if netloc else REDACTED
    query = REDACTED if parts.query else ""
    fragment = REDACTED if parts.fragment else ""
    return urlunsplit((parts.scheme, netloc, parts.path, query, fragment))


def sanitize_text(text: object, secrets: Iterable[str] = ()) -> str:
    """Redact known secret values, URL query/fragment tokens and inline token params."""
    value = str(text or "")
    for secret in sorted({str(s) for s in secrets if s}, key=len, reverse=True):
        if secret and secret in value:
            value = value.replace(secret, REDACTED)
    value = _URL_RE.sub(lambda m: redact_url(m.group(0)), value)
    value = _QUERY_SECRET_RE.sub(lambda m: m.group(1) + REDACTED, value)
    return value
