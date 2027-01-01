"""Canonical source catalog manager and config.yaml persistence.

``config.yaml`` is the single source of truth for the source catalog. The
SQLite ``sources`` table is a runtime mirror/health history: syncing metadata
never deletes old rows (removed sources stay with ``in_config=0`` and
``removed_at``) so historical ``item_sources`` and health logs remain intact.

Adding a URL always follows: security check -> type detection -> fetch test ->
preview -> explicit admin confirmation -> optional enable. A source can never
be enabled without a successful fetch test and an implemented adapter method.
"""

from __future__ import annotations

import asyncio
import dataclasses
import fcntl
import json
import logging
import os
import re
import stat
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping
from urllib.parse import urlsplit

import httpx
import yaml

from .config import (
    CATEGORY_LABELS_FA,
    FETCH_METHOD_LABELS_FA,
    SOURCE_CATEGORIES,
    SOURCE_TYPE_DEFAULT_PRIORITY,
    SOURCE_TYPE_LABELS_FA,
    SOURCE_TYPES,
    SUPPORTED_FETCH_METHODS,
    Settings,
    SourceConfig,
    _parse_source_entry,
    is_unverified_source,
    load_settings,
    source_method_supported,
)
from .dedup import normalize_url
from .redaction import redact_url, sanitize_text
from .repository import Repository
from .sources import (
    FeedError,
    SourceProbe,
    URLSafetyError,
    build_safe_client,
    fetch_feed,
    probe_source,
    validate_public_url,
    validate_public_url_static,
)
from .timeutil import now_ts

log = logging.getLogger(__name__)

# Serialize read-modify-write cycles for config files inside this process and
# across processes (CLI <-> running bot) with an advisory file lock.
_CONFIG_LOCK = threading.RLock()
_LOCK_STATE = threading.local()


@contextmanager
def _config_file_lock(path: Path, *, create: bool = True) -> Iterator[None]:
    """Re-entrant (same thread/process) + cross-process exclusive config lock.

    Write paths always create the lock file (mode 0600). Read-only callers pass
    ``create=False``: they use an existing lock file if another process already
    made one, but never create files or directories on a read-only path.
    """
    with _CONFIG_LOCK:
        depths = getattr(_LOCK_STATE, "depths", None)
        if depths is None:
            depths = {}
            _LOCK_STATE.depths = depths
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        depth = int(depths.get(key, 0))
        if depth > 0:
            depths[key] = depth + 1
            try:
                yield
            finally:
                depths[key] = depth
            return
        lock_path = path.with_name(f"{path.name}.lock")
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        else:
            try:
                fd = os.open(lock_path, os.O_RDONLY)
            except FileNotFoundError:
                # No writer has ever created the sidecar lock; atomic config
                # replacement keeps this read safe without touching the disk.
                yield
                return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            depths[key] = 1
            try:
                yield
            finally:
                depths[key] = 0
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            os.close(fd)

TRUST_CHOICES: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)

# Hosts with well-known editorial/source-type character. Rules are intentionally
# conservative; the admin can always override the proposal in the preview.
_HOST_RULES: tuple[tuple[str, str, str, float], ...] = (
    # (host suffix, category, source_type, weight)
    ("techcrunch.com", "world", "media", 0.86),
    ("theverge.com", "world", "media", 0.86),
    ("arstechnica.com", "world", "media", 0.86),
    ("wired.com", "world", "media", 0.85),
    ("the-decoder.com", "world", "specialist", 0.84),
    ("marktechpost.com", "world", "specialist", 0.78),
    ("technologyreview.com", "world", "specialist", 0.88),
    ("news.ycombinator.com", "world", "community", 0.62),
    ("producthunt.com", "world", "community", 0.60),
    ("github.com", "open_source", "release", 0.82),
    ("github.blog", "dev", "release", 0.86),
    ("huggingface.co", "research", "official", 0.86),
    ("openai.com", "world", "official", 0.95),
    ("blog.google", "world", "official", 0.94),
    ("deepmind.google", "research", "official", 0.92),
    ("anthropic.com", "world", "official", 0.94),
    ("nvidia.com", "dev", "official", 0.86),
    ("microsoft.com", "world", "official", 0.88),
    ("meta.com", "world", "official", 0.88),
    ("fb.com", "world", "official", 0.88),
    ("bfb.com", "world", "official", 0.86),
    ("together.ai", "dev", "official", 0.82),
    ("cursor.com", "coding", "release", 0.86),
    ("vercel.com", "dev", "release", 0.82),
    ("supabase.com", "dev", "official", 0.80),
    ("cloudflare.com", "dev", "official", 0.82),
    ("docker.com", "dev", "official", 0.78),
    ("prisma.io", "dev", "official", 0.76),
    ("figma.com", "design", "official", 0.84),
    ("webflow.com", "design", "official", 0.76),
    ("wordpress.org", "design", "official", 0.78),
    ("woocommerce.com", "design", "official", 0.76),
    ("shopify.com", "design", "release", 0.82),
    ("smashingmagazine.com", "design", "specialist", 0.78),
    ("android-developers.googleblog.com", "mobile", "official", 0.85),
    ("developer.apple.com", "mobile", "official", 0.84),
    ("reactnative.dev", "mobile", "official", 0.74),
    ("expo.dev", "mobile", "official", 0.76),
    ("unity.com", "games", "official", 0.80),
    ("godotengine.org", "games", "official", 0.78),
    ("gamedeveloper.com", "games", "specialist", 0.76),
    ("elevenlabs.io", "audio_video", "official", 0.82),
    ("suno.com", "audio_video", "official", 0.74),
    ("inworld.ai", "audio_video", "official", 0.72),
    ("digiato.com", "iran", "media", 0.85),
    ("zoomit.ir", "iran", "media", 0.85),
    ("peivast.com", "iran", "media", 0.80),
    ("irna.ir", "iran", "media", 0.86),
    ("isna.ir", "iran", "media", 0.86),
)

_CATEGORY_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("digiato", "zoomit", "peivast", "irna", "isna", ".ir/"), "iran"),
    (("unity", "godot", "unreal", "gamedeveloper", "game"), "games"),
    (("android", "apple", "ios", "reactnative", "expo", "flutter", "mobile"), "mobile"),
    (("elevenlabs", "suno", "runway", "comfyui", "audio", "voice", "video", "inworld"), "audio_video"),
    (("figma", "design", "wordpress", "woocommerce", "shopify", "webflow", "smashing"), "design"),
    (("huggingface", "deepmind", "paper", "research", "arxiv"), "research"),
    (("codex", "claude-code", "cursor", "copilot", "cline", "opencode", "aider", "lovable", "bolt", "replit", "v0", "windsurf"), "coding"),
    (("vercel", "supabase", "cloudflare", "docker", "prisma", "playwright", "next.js", "nextjs"), "dev"),
    (("github", "n8n", "ollama", "langchain", "crewai", "dify", "open-webui", "openwebui"), "open_source"),
)


class SourceValidationError(Exception):
    """Raised when a source entry/config edit is invalid."""


def slugify(value: str, *, max_len: int = 38) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")
    text = re.sub(r"_+", "_", text)
    if not text:
        text = "source"
    if len(text) > max_len:
        text = text[:max_len].rstrip("_") or "source"
    if text[0].isdigit():
        text = f"s_{text}"[:max_len]
    return text


def unique_source_id(seed: str, existing: Iterable[str]) -> str:
    used = set(existing)
    base = slugify(seed)
    candidate = base
    i = 2
    while candidate in used:
        suffix = f"_{i}"
        candidate = (base[: max(1, 38 - len(suffix))] + suffix)
        i += 1
    return candidate


def _host_matches(host: str, suffix: str) -> bool:
    h = host.lower().strip(".")
    s = suffix.lower().strip(".")
    return h == s or h.endswith("." + s)


def _hostname(url: str) -> str:
    try:
        return (urlsplit(str(url or "").strip()).hostname or "").lower().strip(".")
    except ValueError:
        return ""


def _guess_category(url: str, name: str, probe: SourceProbe) -> str:
    host = _hostname(url)
    text = f"{url} {name} {probe.feed_title} {probe.description}".lower()
    for suffix, category, _stype, _weight in _HOST_RULES:
        if _host_matches(host, suffix):
            return category
    for hints, category in _CATEGORY_HINTS:
        if any(h in text for h in hints):
            return category
    return "world"


def _guess_type(url: str, probe: SourceProbe) -> str:
    host = _hostname(url)
    path = str(url or "").lower()
    for suffix, category, stype, weight in _HOST_RULES:
        if _host_matches(host, suffix):
            if suffix == "github.com":
                if "trending" in path:
                    return "aggregator"
                if "/releases" in path:
                    return "release"
                return "official"
            return stype
    if probe.fetch_method == "github_releases":
        return "release"
    if "changelog" in path or "release" in path:
        return "release"
    if "/blog" in path or probe.fetch_method in ("rss", "atom"):
        return "official" if any(
            h in host for h in ("blog.", "news.", "developer.", "dev.")
        ) else "media"
    return "media"


def infer_metadata(url: str, probe: SourceProbe, existing_ids: Iterable[str] = ()) -> dict[str, Any]:
    """Propose editable metadata from a successful/unblocked probe. Never enables."""
    host = _hostname(url).removeprefix("www.")
    suggested_name = (probe.suggested_name or probe.feed_title or host or "Source").strip()
    if suggested_name.lower() in ("huggingface.co", "github.com", "x.com"):
        suggested_name = host
    # Prefer a clean host/repo based id for GitHub releases, otherwise name.
    method = probe.fetch_method if probe.adapter_supported and source_method_supported(probe.fetch_method or "") else ""
    if not method:
        if probe.stage in ("detect", "fetch") and not probe.ok:
            method = "html_custom"  # unsupported placeholder: stays inactive until adapter exists
        else:
            method = probe.fetch_method or "rss"
    if method not in SUPPORTED_FETCH_METHODS:
        method = "html_custom"
    category = _guess_category(url, suggested_name, probe)
    source_type = _guess_type(url, probe)
    if method == "github_releases":
        source_type = "release"
    weight = next(
        (w for suffix, _c, _t, w in _HOST_RULES if _host_matches(host, suffix)),
        0.80 if source_type in ("official", "release", "specialist") else
        0.80 if source_type == "media" else
        0.62 if source_type == "community" else 0.72,
    )
    priority = SOURCE_TYPE_DEFAULT_PRIORITY.get(source_type, 3)
    # A name that looks like a changelog/release page is treated as release notes.
    low_name = suggested_name.lower()
    if source_type == "official" and any(k in low_name for k in ("changelog", "release")):
        source_type = "release"
        priority = SOURCE_TYPE_DEFAULT_PRIORITY["release"]
    options: dict[str, Any] = dict(probe.suggested_options or {})
    if method == "github_releases":
        options = {}
    if method == "html" and "allowed_domains" not in options and host:
        options["allowed_domains"] = [host]
    if method == "json_api" and "allowed_domains" not in options and host:
        options["allowed_domains"] = [host]
    language = "fa" if category == "iran" else ("fa" if any("\u0600" <= ch <= "\u06ff" for ch in suggested_name) else "en")
    seed = suggested_name if suggested_name.lower() not in ("source", host) else host
    sid = unique_source_id(seed, existing_ids)
    interval = 30
    if source_type == "media" or source_type == "community":
        interval = 15
    elif method == "html":
        interval = 60
    return {
        "id": sid,
        "name": suggested_name[:160],
        "url": url.strip(),
        "category": category,
        "language": language,
        "weight": round(float(weight), 2),
        "enabled": False,
        "source_type": source_type,
        "editorial_priority": int(priority),
        "topics": [],
        "platform": suggested_name[:80] if source_type == "official" else host[:80],
        "fetch_method": method,
        "interval_minutes": interval,
        "timeout_seconds": 0.0,
        "options": options,
        "notes": "",
    }


def entry_from_source(source: SourceConfig) -> dict[str, Any]:
    """Serialize a SourceConfig into a config.yaml source entry (clean, stable order)."""
    entry: dict[str, Any] = {
        "id": source.id,
        "name": source.name,
        "url": source.url,
        "category": source.category,
        "language": source.language,
        "weight": float(source.weight),
        "enabled": bool(source.enabled),
        "source_type": source.source_type,
        "editorial_priority": int(source.editorial_priority),
        "topics": list(source.topics),
        "platform": source.platform,
        "fetch_method": source.fetch_method,
        "interval_minutes": int(source.interval_minutes),
        "timeout_seconds": float(source.timeout_seconds),
        "options": dict(source.options or {}),
    }
    if source.include_keywords:
        entry["include_keywords"] = list(source.include_keywords)
    if source.exclude_keywords:
        entry["exclude_keywords"] = list(source.exclude_keywords)
    if source.notes:
        entry["notes"] = source.notes
    if source.disabled_reason:
        entry["disabled_reason"] = source.disabled_reason
    return entry


def normalize_entry(raw: Mapping[str, Any], *, existing_ids: Iterable[str] = ()) -> dict[str, Any]:
    """Validate and normalize one source entry before saving to config.yaml."""
    if not isinstance(raw, Mapping):
        raise SourceValidationError("ورودی منبع باید شیء باشد")
    sid = str(raw.get("id") or "").strip().lower()
    if sid:
        sid = slugify(sid)
    else:
        sid = unique_source_id(str(raw.get("name") or raw.get("url") or "source"), existing_ids)
    if len(sid) > 40:
        raise SourceValidationError("شناسهٔ منبع حداکثر ۴۰ نویسه است")
    name = str(raw.get("name") or "").strip().strip("<>&")
    if not name:
        raise SourceValidationError("نام منبع نمی‌تواند خالی باشد")
    url = str(raw.get("url") or "").strip()
    if not url.startswith(("http://", "https://")):
        raise SourceValidationError("آدرس منبع باید با http یا https شروع شود")
    if len(url) > 1000:
        raise SourceValidationError("آدرس منبع خیلی بلند است")
    try:
        validate_public_url_static(url)
    except URLSafetyError as exc:
        raise SourceValidationError(f"آدرس منبع از نظر امنیتی رد شد: {exc}") from exc
    category = str(raw.get("category") or "world").strip().lower()
    if category not in SOURCE_CATEGORIES:
        raise SourceValidationError(f"دستهٔ نامعتبر: {category}")
    source_type = str(raw.get("source_type") or "media").strip().lower()
    if source_type not in SOURCE_TYPES:
        raise SourceValidationError(f"نوع منبع نامعتبر: {source_type}")
    method = str(raw.get("fetch_method") or "rss").strip().lower()
    supported = source_method_supported(method)
    enabled = bool(raw.get("enabled", False))
    disabled_reason = str(raw.get("disabled_reason") or "").strip()
    if enabled and not supported:
        raise SourceValidationError(
            f"روش دریافت «{method}» پیاده‌سازی نشده و منبع نمی‌تواند فعال شود"
        )
    try:
        weight = float(raw.get("weight", 0.7))
    except (TypeError, ValueError) as exc:
        raise SourceValidationError("میزان اعتماد باید عدد باشد") from exc
    if weight != weight:
        raise SourceValidationError("میزان اعتماد نامعتبر است")
    weight = max(0.0, min(1.0, weight))
    try:
        priority = int(raw.get("editorial_priority", SOURCE_TYPE_DEFAULT_PRIORITY.get(source_type, 3)))
    except (TypeError, ValueError) as exc:
        raise SourceValidationError("اولویت تحریریه باید عدد ۱ تا ۵ باشد") from exc
    priority = max(1, min(5, priority))
    try:
        interval = int(raw.get("interval_minutes", 0))
    except (TypeError, ValueError) as exc:
        raise SourceValidationError("بازهٔ به‌روزرسانی باید عدد باشد") from exc
    interval = max(0, min(1440, interval))
    try:
        timeout = float(raw.get("timeout_seconds", 0.0) or 0.0)
    except (TypeError, ValueError) as exc:
        raise SourceValidationError("مهلت دریافت باید عدد باشد") from exc
    timeout = max(0.0, min(120.0, timeout))
    options_raw = raw.get("options") or {}
    if not isinstance(options_raw, Mapping):
        raise SourceValidationError("options باید شیء باشد")
    options = dict(options_raw)
    try:
        json.dumps(options, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise SourceValidationError("options باید JSON-پذیر باشد") from exc
    topics = raw.get("topics") or []
    include = raw.get("include_keywords") or []
    exclude = raw.get("exclude_keywords") or []
    for field_name, value in (("topics", topics), ("include_keywords", include), ("exclude_keywords", exclude)):
        if not isinstance(value, (list, tuple, str)):
            raise SourceValidationError(f"{field_name} باید فهرست باشد")
    language = str(raw.get("language") or "en").strip() or "en"
    if language not in ("en", "fa"):
        language = "fa" if language.startswith("fa") else "en"
    if not supported and not disabled_reason:
        disabled_reason = f"روش دریافت «{method}» هنوز پیاده‌سازی نشده است"
    normalized: dict[str, Any] = {
        "id": sid,
        "name": name[:160],
        "url": url,
        "category": category,
        "language": language,
        "weight": round(weight, 4),
        "enabled": bool(enabled and supported),
        "source_type": source_type,
        "editorial_priority": priority,
        "topics": [str(t).strip() for t in (topics.split(",") if isinstance(topics, str) else topics) if str(t).strip()],
        "platform": str(raw.get("platform") or "").strip()[:120],
        "fetch_method": method,
        "interval_minutes": interval,
        "timeout_seconds": timeout,
        "options": options,
        "include_keywords": [str(k).strip() for k in (include.split(",") if isinstance(include, str) else include) if str(k).strip()],
        "exclude_keywords": [str(k).strip() for k in (exclude.split(",") if isinstance(exclude, str) else exclude) if str(k).strip()],
        "notes": str(raw.get("notes") or "").strip()[:500],
    }
    if disabled_reason:
        normalized["disabled_reason"] = disabled_reason
    return normalized


def _read_raw_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SourceValidationError(f"فایل پیکربندی پیدا نشد: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise SourceValidationError(f"خطا در خواندن config.yaml: {exc}") from exc
    except (OSError, UnicodeError) as exc:
        raise SourceValidationError(f"خطا در دسترسی به config.yaml: {type(exc).__name__}") from exc
    if not isinstance(raw, dict):
        raise SourceValidationError("ساختار config.yaml نامعتبر است")
    return raw


def _source_list_from_raw(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    src = raw.get("sources")
    if isinstance(src, list):
        return [dict(x) for x in src if isinstance(x, Mapping)], True
    if not isinstance(src, dict):
        raw["sources"] = {"unverified_below": 0.5, "drop_low_trust": False, "list": []}
        return [], False
    lst = src.get("list") or []
    if not isinstance(lst, list):
        lst = []
    return [dict(x) for x in lst if isinstance(x, Mapping)], False


def _set_source_list_raw(raw: dict[str, Any], entries: list[dict[str, Any]], *, plain_list: bool) -> None:
    if plain_list or isinstance(raw.get("sources"), list):
        raw["sources"] = entries
    else:
        src = raw.get("sources")
        if not isinstance(src, dict):
            src = {"unverified_below": 0.5, "drop_low_trust": False}
            raw["sources"] = src
        src["list"] = entries


def _atomic_write_config(path: Path, raw: dict[str, Any]) -> None:
    """Write YAML atomically in the same directory, preserving file permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = 0o600
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        pass
    text = yaml.safe_dump(raw, allow_unicode=True, sort_keys=False, width=1000)
    fd, tmp_name = tempfile.mkstemp(prefix=".config.", suffix=".yaml.tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.chmod(tmp_path, mode)
        except OSError:
            pass
        os.replace(tmp_path, path)
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_restore_config(path: Path, previous_bytes: bytes | None) -> None:
    """Restore exact previous config bytes after a failed DB mirror sync."""
    if previous_bytes is None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = 0o600
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        pass
    fd, tmp_name = tempfile.mkstemp(prefix=".config.", suffix=".yaml.tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(previous_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.chmod(tmp_path, mode)
        except OSError:
            pass
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class SourceManager:
    """Manage the canonical source catalog in config.yaml and DB health mirror."""

    def __init__(
        self,
        config_path: str | os.PathLike[str],
        *,
        settings: Settings,
        repo: Repository | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.settings = settings
        self.repo = repo
        self._config_mtime_ns: int | None = self._stat_mtime_ns()
        self._pending_sync = False

    def _stat_mtime_ns(self) -> int | None:
        try:
            return self.config_path.stat().st_mtime_ns
        except OSError:
            return None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        repo: Repository | None = None,
        config_path: str | os.PathLike[str] | None = None,
    ) -> "SourceManager":
        path = Path(config_path) if config_path else (settings.config_path or (settings.base_dir / "config.yaml"))
        return cls(path, settings=settings, repo=repo)

    # ------------------------------------------------------------------
    # loading / reloading
    # ------------------------------------------------------------------
    def _parse_entries(self, raw: dict[str, Any]) -> tuple[list[SourceConfig], float, bool]:
        entries, _ = _source_list_from_raw(raw)
        sources: list[SourceConfig] = []
        seen: set[str] = set()
        for entry in entries:
            parsed = _parse_source_entry(entry)
            if parsed is None or parsed.id in seen:
                continue
            seen.add(parsed.id)
            sources.append(parsed)
        src_raw = raw.get("sources")
        if isinstance(src_raw, dict):
            try:
                unverified_below = float(src_raw.get("unverified_below", 0.5))
            except (TypeError, ValueError):
                unverified_below = 0.5
            drop_low_trust = bool(src_raw.get("drop_low_trust", False))
        else:
            unverified_below = 0.5
            drop_low_trust = False
        return sources, unverified_below, drop_low_trust

    def _repo_readonly(self) -> bool:
        return self.repo is not None and bool(getattr(self.repo.db, "readonly", False))

    def _readonly_path(self) -> bool:
        """True when this manager cannot write the DB mirror (pure read path)."""
        return self.repo is None or self._repo_readonly()

    def _sync_repo(self, *, now: int | None = None, raise_on_error: bool = False) -> bool:
        if self.repo is None or self._repo_readonly():
            return False
        try:
            self.repo.sync_sources(self.settings.sources, now or now_ts())
            self._pending_sync = False
            return True
        except Exception as exc:  # noqa: BLE001 - DB may be locked/unavailable
            self._pending_sync = True
            message = sanitize_text(str(exc), self.settings.secrets())
            if raise_on_error:
                raise RuntimeError(message) from exc
            log.warning("source mirror sync deferred: %s", message)
            return False

    def _reload_locked(
        self, *, sync_repo: bool = True, now: int | None = None, raise_on_sync_error: bool = False
    ) -> Settings:
        raw = _read_raw_config(self.config_path)
        sources, unverified_below, drop_low_trust = self._parse_entries(raw)
        new_settings = dataclasses.replace(
            self.settings,
            config_path=self.config_path,
            sources=tuple(sources),
            unverified_below=unverified_below,
            drop_low_trust=drop_low_trust,
        )
        mtime = self._stat_mtime_ns()
        self.settings = new_settings
        self._config_mtime_ns = mtime
        if sync_repo:
            self._sync_repo(now=now, raise_on_error=raise_on_sync_error)
        return self.settings

    def reload_settings(
        self, *, sync_repo: bool = True, now: int | None = None, raise_on_sync_error: bool = False
    ) -> Settings:
        """Re-read config.yaml into a live Settings copy (keeps secrets unchanged).

        A DB mirror failure marks sync pending instead of breaking read paths; an
        explicit write path passes ``raise_on_sync_error=True`` to roll back.
        """
        with _config_file_lock(self.config_path, create=not self._readonly_path()):
            return self._reload_locked(
                sync_repo=sync_repo, now=now, raise_on_sync_error=raise_on_sync_error
            )

    def refresh(self) -> Settings:
        return self.reload_settings(sync_repo=True)

    def retry_pending_sync(self, now: int | None = None) -> bool:
        if not self._pending_sync:
            return False
        return self._sync_repo(now=now)

    def refresh_if_changed(self) -> bool:
        """Reload config.yaml when another process (CLI/editor) modified it."""
        if self._pending_sync:
            self._sync_repo()
        current = self._stat_mtime_ns()
        if current is None or current == self._config_mtime_ns:
            return False
        try:
            with _config_file_lock(self.config_path, create=not self._readonly_path()):
                self._reload_locked(sync_repo=True)
            return True
        except Exception as exc:  # noqa: BLE001 - keep last known-good on YAML/IO/DB errors
            log.warning(
                "config refresh failed; keeping last known-good catalog: %s",
                sanitize_text(str(exc), self.settings.secrets()),
            )
            return False

    def find_duplicate_url(self, url: str, *, exclude_id: str | None = None) -> SourceConfig | None:
        key = normalize_url(str(url or "").strip())
        if not key:
            return None
        for src in self.settings.sources:
            if exclude_id and src.id == exclude_id:
                continue
            if normalize_url(src.url) == key:
                return src
        return None

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------
    def get(self, source_id: str) -> SourceConfig | None:
        self.refresh_if_changed()
        sid = str(source_id or "").strip().lower()
        for src in self.settings.sources:
            if src.id.lower() == sid:
                return src
        return None

    def list_sources(
        self,
        *,
        status_filter: str = "all",
        search: str = "",
        category: str | None = None,
        source_type: str | None = None,
        filter_name: str | None = None,
    ) -> list[dict[str, Any]]:
        self.refresh_if_changed()
        filt = (filter_name or status_filter or "all").strip().lower()
        health: dict[str, dict[str, Any]] = {}
        if self.repo is not None:
            try:
                health = {str(h["id"]): h for h in self.repo.source_health()}
            except Exception:  # noqa: BLE001 - UI must still work if DB unavailable
                health = {}
        query = (search or "").strip().lower()
        out: list[dict[str, Any]] = []
        for src in self.settings.sources:
            row = health.get(src.id, {})
            enabled = bool(src.effectively_enabled())
            configured_enabled = bool(src.enabled)
            last_ok = row.get("last_ok_at")
            last_err = row.get("last_error_at")
            failing = bool(
                (last_err and (not last_ok or int(last_err) >= int(last_ok)))
                or int(row.get("consecutive_failures") or 0) > 0
            )
            item = {
                "id": src.id,
                "name": src.name,
                "url": src.url,
                "category": src.category,
                "language": src.language,
                "weight": src.weight,
                "enabled": configured_enabled,
                "effectively_enabled": enabled,
                "supported": src.method_supported(),
                "disabled_reason": src.disabled_reason,
                "source_type": src.source_type,
                "editorial_priority": src.editorial_priority,
                "topics": list(src.topics),
                "platform": src.platform,
                "fetch_method": src.fetch_method,
                "interval_minutes": src.interval_minutes,
                "timeout_seconds": src.timeout_seconds,
                "options": dict(src.options or {}),
                "notes": src.notes,
                "include_keywords": list(src.include_keywords),
                "exclude_keywords": list(src.exclude_keywords),
                "last_ok_at": last_ok,
                "last_error_at": last_err,
                "last_error": row.get("last_error") or "",
                "last_item_at": row.get("last_item_at"),
                "last_entry_count": row.get("last_entry_count"),
                "consecutive_failures": int(row.get("consecutive_failures") or 0),
                "failing": failing,
                "in_config": True,
            }
            if filt == "active" and not enabled:
                continue
            if filt == "inactive" and enabled:
                continue
            if filt == "problem" and not (failing or (src.enabled and not src.method_supported())):
                continue
            if category and item["category"] != category:
                continue
            if source_type and item["source_type"] != source_type:
                continue
            if query:
                haystack = " ".join(str(v) for v in (
                    item["id"], item["name"], item["url"], item["category"],
                    item["source_type"], item["platform"], item["fetch_method"],
                    " ".join(item["topics"]), item["notes"],
                )).lower()
                if query not in haystack:
                    continue
            out.append(item)
        return out

    def health_summary(self) -> dict[str, int]:
        rows = self.list_sources()
        active = sum(1 for r in rows if r["effectively_enabled"])
        inactive = len(rows) - active
        failing = sum(1 for r in rows if r["failing"])
        return {"total": len(rows), "active": active, "inactive": inactive, "failing": failing}

    # ------------------------------------------------------------------
    # probing / testing / proposing (no writes)
    # ------------------------------------------------------------------
    async def _with_client(self, client: httpx.AsyncClient | None, func):
        if client is not None:
            return await func(client)
        own = build_safe_client(
            timeout=httpx.Timeout(self.settings.request_timeout_seconds),
            headers={"User-Agent": self.settings.user_agent},
            follow_redirects=False,
        )
        try:
            return await func(own)
        finally:
            await own.aclose()

    async def verify_url(
        self, url: str, *, client: httpx.AsyncClient | None = None, timeout: float | None = None
    ) -> SourceProbe:
        timeout_val = float(timeout or self.settings.request_timeout_seconds or 25.0)
        return await self._with_client(
            client, lambda c: probe_source(c, str(url or "").strip(), timeout=timeout_val)
        )

    async def fetch_test(
        self,
        target: str | SourceConfig,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float | None = None,
        max_summary_chars: int | None = None,
    ) -> dict[str, Any]:
        source = target if isinstance(target, SourceConfig) else self.get(str(target))
        if source is None:
            return {"ok": False, "error": "منبع پیدا نشد", "items": 0, "entries": 0, "samples": [], "latest_at": None}
        if not source.method_supported():
            return {
                "ok": False,
                "error": source.disabled_reason or f"روش دریافت «{source.fetch_method}» پشتیبانی نمی‌شود",
                "items": 0,
                "entries": 0,
                "samples": [],
                "latest_at": None,
                "method": source.fetch_method,
            }
        timeout_val = float(
            timeout or (source.timeout_seconds if source.timeout_seconds > 0 else self.settings.request_timeout_seconds)
        )
        max_chars = int(max_summary_chars or self.settings.max_summary_chars or 1400)

        secrets = self.settings.secrets()

        async def run(c: httpx.AsyncClient) -> dict[str, Any]:
            started = time.monotonic()
            try:
                items, entries = await fetch_feed(
                    c, source, timeout=timeout_val, max_summary_chars=max_chars, now=now_ts()
                )
                self._record_test_health(source.id, ok=True, entries=int(entries))
                samples = [
                    {
                        "title": i.title,
                        "url": i.url,
                        "published_at": i.published_at,
                        "summary": (i.summary or "")[:300],
                    }
                    for i in items[:5]
                ]
                dates = [int(i.published_at) for i in items if i.published_at]
                return {
                    "ok": True,
                    "error": "",
                    "items": len(items),
                    "entries": int(entries),
                    "samples": samples,
                    "latest_at": max(dates) if dates else None,
                    "method": source.fetch_method,
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                }
            except FeedError as exc:
                message = sanitize_text(str(exc), secrets)
                self._record_test_health(source.id, ok=False, error=message)
                return {
                    "ok": False,
                    "error": message,
                    "items": 0,
                    "entries": 0,
                    "samples": [],
                    "latest_at": None,
                    "method": source.fetch_method,
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                }
            except Exception as exc:  # noqa: BLE001
                message = sanitize_text(f"{type(exc).__name__}: {str(exc)[:300]}", secrets)
                self._record_test_health(source.id, ok=False, error=message)
                return {
                    "ok": False,
                    "error": message,
                    "items": 0,
                    "entries": 0,
                    "samples": [],
                    "latest_at": None,
                    "method": source.fetch_method,
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                }

        return await self._with_client(client, run)

    def _record_test_health(
        self, source_id: str, *, ok: bool, entries: int = 0, error: str = ""
    ) -> None:
        """Mirror a manual fetch-test result into source health, if writable and present."""
        if self.repo is None or self._repo_readonly():
            return
        try:
            exists = self.repo.db.query_one("SELECT 1 FROM sources WHERE id = ?", (source_id,))
            if not exists:
                return
            if ok:
                self.repo.record_source_success(source_id, int(entries or 0))
            else:
                safe_error = sanitize_text(
                    error or "تست دریافت ناموفق بود", self.settings.secrets()
                )
                self.repo.record_source_failure(source_id, safe_error)
        except Exception:  # noqa: BLE001 - diagnostics must never fail because of DB errors
            pass

    async def validate_url_security(self, url: str) -> str:
        """Static + DNS SSRF validation used before persisting a URL change."""
        clean = str(url or "").strip()
        try:
            validate_public_url_static(clean)
            await validate_public_url(clean)
        except URLSafetyError as exc:
            raise SourceValidationError(f"آدرس منبع از نظر امنیتی رد شد: {exc}") from exc
        return clean

    async def test_source(self, source_id: str, *, client: httpx.AsyncClient | None = None) -> dict[str, Any]:
        return await self.fetch_test(source_id, client=client)

    def propose_metadata(self, url: str, probe: SourceProbe) -> dict[str, Any]:
        existing = [s.id for s in self.settings.sources]
        return infer_metadata(url, probe, existing)

    def build_candidate(self, entry: Mapping[str, Any]) -> SourceConfig:
        """Build an inactive SourceConfig from a proposed/edited entry for fetch tests."""
        data = dict(entry)
        data.setdefault("id", "preview")
        data["enabled"] = False
        normalized = normalize_entry(data, existing_ids=[str(data["id"])])
        parsed = _parse_source_entry(normalized)
        if parsed is None:
            raise SourceValidationError("ساخت منبع آزمایشی ناموفق بود")
        return parsed

    async def preview_add(
        self, url: str, *, client: httpx.AsyncClient | None = None, timeout: float | None = None
    ) -> dict[str, Any]:
        """Run security check, detect type, real fetch-test and build a preview (no write)."""
        self.refresh_if_changed()
        clean_url = str(url or "").strip()
        # 1) Security check first (SSRF/credentials/scheme), before any fetch.
        if clean_url.startswith(("http://", "https://")):
            try:
                validate_public_url_static(clean_url)
                await validate_public_url(clean_url)
            except URLSafetyError as exc:
                probe = SourceProbe(url=redact_url(clean_url), stage="security",
                                    error=f"آدرس رد شد: {exc}")
                return {
                    "blocked": True,
                    "probe": dataclasses.asdict(probe),
                    "proposal": None,
                    "can_save": False,
                    "can_enable": False,
                    "fetch_test": {"ok": False, "error": probe.error},
                    "error": probe.error,
                }
            # 2) Duplicate guard: never add the same feed URL twice under a new id.
            existing = self.find_duplicate_url(clean_url)
            if existing is not None:
                probe = SourceProbe(url=redact_url(clean_url), stage="duplicate")
                return {
                    "blocked": False,
                    "duplicate_of": existing.id,
                    "probe": dataclasses.asdict(probe),
                    "proposal": None,
                    "can_save": False,
                    "can_enable": False,
                    "fetch_test": {"ok": False, "error": ""},
                    "error": f"این آدرس از قبل با شناسهٔ «{existing.id}» در فهرست منابع وجود دارد.",
                }
        # 3) Probe/fetch-test and type detection.
        timeout_val = float(timeout or self.settings.request_timeout_seconds or 25.0)
        probe = await self.verify_url(clean_url, client=client, timeout=timeout_val)
        probe_dict = dataclasses.asdict(probe)
        if probe.stage == "security" and not probe.ok:
            return {
                "blocked": True,
                "probe": probe_dict,
                "proposal": None,
                "can_save": False,
                "can_enable": False,
                "fetch_test": {"ok": False, "error": probe.error},
                "error": probe.error or "آدرس از نظر امنیتی رد شد",
            }
        proposal = self.propose_metadata(clean_url, probe)
        if proposal.get("url"):
            proposal["url"] = clean_url
        probe_ok = bool(probe.ok)
        method_ok = source_method_supported(str(proposal.get("fetch_method") or ""))
        fetch_test: dict[str, Any] = {"ok": False, "error": ""}
        # 4) Real fetch-test through the same adapter used by collection. This is
        # the only source of truth for can_enable: a probe-only success is not enough.
        if probe_ok and method_ok:
            try:
                candidate = self.build_candidate(proposal)

                async def _run_fetch(c: httpx.AsyncClient) -> tuple[int, int]:
                    items, entries = await fetch_feed(
                        c, candidate, timeout=timeout_val,
                        max_summary_chars=int(self.settings.max_summary_chars or 1400),
                        now=now_ts(),
                    )
                    return len(items), int(entries)

                items_count, entries_count = await self._with_client(client, _run_fetch)
                fetch_test = {"ok": True, "error": "", "items": items_count, "entries": entries_count}
            except Exception as exc:  # noqa: BLE001
                message = sanitize_text(
                    str(exc) if isinstance(exc, (FeedError, SourceValidationError))
                    else f"{type(exc).__name__}: {str(exc)[:240]}",
                    self.settings.secrets(),
                )
                fetch_test = {"ok": False, "error": message}
        elif not probe_ok:
            fetch_test = {"ok": False, "error": probe.error or "دریافت آزمایشی ناموفق بود"}
        elif not method_ok:
            fetch_test = {"ok": False, "error": "روش دریافت پیشنهادی پیاده‌سازی نشده است"}
        can_enable = bool(probe_ok and method_ok and fetch_test["ok"])
        error = ""
        if not probe_ok:
            error = probe.error or "دریافت آزمایشی ناموفق بود"
        elif not fetch_test["ok"]:
            error = fetch_test.get("error") or "تست دریافت واقعی ناموفق بود"
        return {
            "blocked": False,
            "probe": probe_dict,
            "proposal": proposal,
            "can_save": bool(probe.stage in ("fetch", "detect")),
            "can_enable": can_enable,
            "fetch_test": fetch_test,
            "error": error,
        }

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def _load_entries_for_write(self) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
        with _config_file_lock(self.config_path):
            raw = _read_raw_config(self.config_path)
            entries, plain = _source_list_from_raw(raw)
            return raw, entries, plain

    def _commit_entries(self, raw: dict[str, Any], entries: list[dict[str, Any]], plain: bool) -> Settings:
        with _config_file_lock(self.config_path):
            previous_bytes: bytes | None = None
            try:
                previous_bytes = self.config_path.read_bytes()
            except OSError:
                previous_bytes = None
            old_settings = self.settings
            old_mtime = self._config_mtime_ns
            old_pending_sync = self._pending_sync
            _set_source_list_raw(raw, entries, plain_list=plain)
            _atomic_write_config(self.config_path, raw)
            try:
                self._reload_locked(sync_repo=True, raise_on_sync_error=True)
            except Exception as exc:  # noqa: BLE001
                rollback_ok = True
                try:
                    _atomic_restore_config(self.config_path, previous_bytes)
                except Exception as rollback_exc:  # noqa: BLE001
                    rollback_ok = False
                    log.error(
                        "config rollback failed after DB sync error: %s",
                        sanitize_text(str(rollback_exc), old_settings.secrets()),
                    )
                if rollback_ok:
                    self.settings = old_settings
                    # Restoring the bytes replaces the inode and changes mtime.
                    self._config_mtime_ns = self._stat_mtime_ns()
                    # Preserve any earlier pending sync; the rollback only undid
                    # this failed write, not a pre-existing mirror divergence.
                    self._pending_sync = old_pending_sync
                    message = (
                        "همگام‌سازی پایگاه داده ناموفق بود؛ تغییرات فایل پیکربندی بازگردانی شد: "
                        + sanitize_text(str(exc), old_settings.secrets())
                    )
                else:
                    # Disk has the new config while DB may be stale; mark pending so a
                    # later refresh retries syncing rather than leaving state ambiguous.
                    self._pending_sync = True
                    message = (
                        "همگام‌سازی پایگاه داده و بازگردانی فایل پیکربندی ناموفق بود؛ "
                        "همگام‌سازی برای تلاش مجدد ثبت شد: "
                        + sanitize_text(str(exc), old_settings.secrets())
                    )
                raise SourceValidationError(message) from exc
            return self.settings

    def add_source(
        self,
        entry: Mapping[str, Any],
        *,
        enable: bool = False,
        tested_ok: bool = False,
    ) -> SourceConfig:
        """Add a new source (disabled by default). Enable only after a passed test."""
        with _config_file_lock(self.config_path):
            raw, entries, plain = self._load_entries_for_write()
            existing_ids = [str(e.get("id") or "") for e in entries]
            # If the caller omitted an explicit id, generate a unique one now.
            data = dict(entry)
            if not data.get("id"):
                data["id"] = unique_source_id(str(data.get("name") or data.get("url") or "source"), existing_ids)
            # Adding never enables implicitly; only enable=True + a passed fetch test can.
            data["enabled"] = False
            normalized = normalize_entry(data, existing_ids=existing_ids)
            if normalized["id"] in existing_ids:
                raise SourceValidationError(f"منبعی با شناسهٔ «{normalized['id']}» از قبل وجود دارد")
            url_key = normalize_url(normalized["url"])
            for old in entries:
                if url_key and normalize_url(str(old.get("url") or "")) == url_key:
                    raise SourceValidationError(
                        f"منبعی با این آدرس از قبل وجود دارد: {old.get('id')}"
                    )
            if enable:
                if not source_method_supported(normalized["fetch_method"]):
                    raise SourceValidationError("فعال‌سازی فقط با روش دریافت پیاده‌سازی‌شده ممکن است")
                if not tested_ok:
                    raise SourceValidationError("فعال‌سازی منبع فقط پس از تست موفق دریافت مجاز است")
                normalized["enabled"] = True
            else:
                normalized["enabled"] = False
            # Never persist an enabled flag for an unsupported adapter.
            if not source_method_supported(normalized["fetch_method"]):
                normalized["enabled"] = False
                normalized.setdefault("disabled_reason", f"روش دریافت «{normalized['fetch_method']}» هنوز پیاده‌سازی نشده است")
            self._commit_entries(raw, [*entries, normalized], plain)
            result = self.get(normalized["id"])
            assert result is not None
            if self.repo is not None and not self._repo_readonly():
                try:
                    self.repo.log_event(
                        "source_add",
                        f"id={result.id} method={result.fetch_method} enabled={int(result.effectively_enabled())}",
                    )
                except Exception:  # noqa: BLE001
                    pass
            return result

    def update_source(
        self,
        source_id: str,
        *,
        enable: bool | None = None,
        tested_ok: bool = False,
        changes: Mapping[str, Any] | None = None,
        **fields: Any,
    ) -> SourceConfig:
        """Update metadata and/or enabled flag in config.yaml atomically."""
        sid = str(source_id or "").strip().lower()
        with _config_file_lock(self.config_path):
            raw, entries, plain = self._load_entries_for_write()
            existing_ids = [str(e.get("id") or "") for e in entries]
            idx = next((i for i, e in enumerate(entries) if str(e.get("id") or "").lower() == sid), None)
            if idx is None:
                raise SourceValidationError(f"منبع «{source_id}» در config.yaml پیدا نشد")
            previous = dict(entries[idx])
            merged = dict(entries[idx])
            change_map = dict(changes or {})
            field_map = {k: v for k, v in fields.items() if v is not None}
            merged.update(change_map)
            merged.update(field_map)
            if "id" in merged and str(merged["id"]).strip().lower() != sid:
                raise SourceValidationError("تغییر شناسهٔ منبع مجاز نیست")
            merged["id"] = previous.get("id") or sid
            # Enabling must always go through the explicit tested path; an
            # ``enabled: true`` smuggled into changes/fields cannot bypass it.
            requested_enable = enable
            if requested_enable is None:
                for source_map in (change_map, field_map):
                    if "enabled" in source_map:
                        requested_enable = bool(source_map["enabled"])
                        break
            merged["enabled"] = bool(previous.get("enabled", False))
            fetch_changed = any(
                merged.get(key) != previous.get(key)
                for key in ("url", "fetch_method", "options", "include_keywords", "exclude_keywords")
            )
            method = str(merged.get("fetch_method") or "rss").strip().lower()
            if requested_enable is True:
                if not source_method_supported(method):
                    raise SourceValidationError(
                        f"روش دریافت «{method}» پیاده‌سازی نشده و منبع نمی‌تواند فعال شود"
                    )
                if not tested_ok:
                    raise SourceValidationError("فعال‌سازی منبع فقط پس از تست موفق دریافت مجاز است")
                merged["enabled"] = True
            elif requested_enable is False:
                merged["enabled"] = False
            elif fetch_changed and not tested_ok:
                # Changing how a source is fetched requires a fresh successful test
                # before it may keep collecting automatically.
                merged["enabled"] = False
            normalized = normalize_entry(merged, existing_ids=existing_ids)
            url_key = normalize_url(normalized["url"])
            for other_idx, old in enumerate(entries):
                if other_idx == idx or not url_key:
                    continue
                if normalize_url(str(old.get("url") or "")) == url_key:
                    raise SourceValidationError(
                        f"منبع دیگری با همین آدرس وجود دارد: {old.get('id')}"
                    )
            # Preserve explicit disabled_reason only if unsupported.
            if source_method_supported(normalized["fetch_method"]):
                normalized.pop("disabled_reason", None)
            # Compare parsed SourceConfig values, not raw dict keys, so omitted
            # defaults (empty lists, options, timeout) do not cause a no-op rewrite.
            unchanged = _parse_source_entry(normalized)
            old_parsed = _parse_source_entry(previous)
            if unchanged is not None and old_parsed is not None and unchanged == old_parsed:
                # No-op update: never rewrite config.yaml or bump DB timestamps.
                return unchanged
            entries[idx] = normalized
            self._commit_entries(raw, entries, plain)
            result = self.get(str(normalized["id"]))
            assert result is not None
            if self.repo is not None and not self._repo_readonly():
                try:
                    self.repo.log_event(
                        "source_update",
                        f"id={result.id} method={result.fetch_method} enabled={int(result.effectively_enabled())}",
                    )
                except Exception:  # noqa: BLE001
                    pass
            return result

    def set_enabled(
        self, source_id: str, enabled: bool, *, tested_ok: bool = False
    ) -> SourceConfig:
        src = self.get(source_id)
        if src is None:
            raise SourceValidationError(f"منبع «{source_id}» پیدا نشد")
        if enabled:
            if not src.method_supported():
                raise SourceValidationError(
                    src.disabled_reason or f"روش دریافت «{src.fetch_method}» پیاده‌سازی نشده است"
                )
            if not tested_ok:
                raise SourceValidationError("فعال‌سازی منبع فقط پس از تست موفق دریافت مجاز است")
        return self.update_source(source_id, enable=enabled, tested_ok=tested_ok)

    def remove_source(self, source_id: str) -> bool:
        """Remove from canonical config; DB keeps history (in_config=0, removed_at)."""
        sid = str(source_id or "").strip().lower()
        with _config_file_lock(self.config_path):
            raw, entries, plain = self._load_entries_for_write()
            idx = next((i for i, e in enumerate(entries) if str(e.get("id") or "").lower() == sid), None)
            if idx is None:
                return False
            removed = entries.pop(idx)
            self._commit_entries(raw, entries, plain)
            if self.repo is not None and not self._repo_readonly():
                try:
                    self.repo.log_event("source_remove", f"id={sid} (history preserved)")
                except Exception:  # noqa: BLE001
                    pass
            return True

    def save_entries(self, entries: Iterable[Mapping[str, Any]]) -> Settings:
        """Validate and replace the whole source list (used by tests/imports)."""
        with _config_file_lock(self.config_path):
            raw, _old, plain = self._load_entries_for_write()
            entries_list = [dict(e) for e in entries]
            ids: list[str] = []
            url_keys: set[str] = set()
            normalized: list[dict[str, Any]] = []
            for entry in entries_list:
                data = dict(entry)
                if not data.get("id"):
                    data["id"] = unique_source_id(str(data.get("name") or data.get("url") or "source"), ids)
                item = normalize_entry(data, existing_ids=ids)
                if item["id"] in ids:
                    raise SourceValidationError(f"شناسهٔ تکراری منبع: {item['id']}")
                url_key = normalize_url(item["url"])
                if url_key and url_key in url_keys:
                    raise SourceValidationError(f"آدرس تکراری منبع: {item['url']}")
                ids.append(item["id"])
                if url_key:
                    url_keys.add(url_key)
                normalized.append(item)
            old_parsed = [_parse_source_entry(e) for e in _old]
            new_parsed = [_parse_source_entry(e) for e in normalized]
            if (
                all(item is not None for item in old_parsed)
                and all(item is not None for item in new_parsed)
                and old_parsed == new_parsed
            ):
                return self.settings
            return self._commit_entries(raw, normalized, plain)
