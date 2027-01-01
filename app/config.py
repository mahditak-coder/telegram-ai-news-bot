"""Configuration loading: secrets from .env, rules/sources/models from config.yaml."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from dotenv import load_dotenv


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


# Source taxonomy shared by config, manager, UI, scoring and tests.
SOURCE_TYPES: tuple[str, ...] = (
    "official", "release", "specialist", "media", "community", "aggregator",
)
SOURCE_TYPE_RANK: dict[str, int] = {
    "official": 5, "release": 4, "specialist": 3, "media": 2, "community": 1, "aggregator": 1,
}
SOURCE_TYPE_DEFAULT_PRIORITY: dict[str, int] = {
    "official": 5, "release": 4, "specialist": 3, "media": 2, "community": 1, "aggregator": 1,
}
SOURCE_TYPE_LABELS_FA: dict[str, str] = {
    "official": "اعلامیهٔ رسمی",
    "release": "یادداشت انتشار/تغییرات رسمی",
    "specialist": "رسانهٔ تخصصی",
    "media": "رسانهٔ معتبر عمومی",
    "community": "جامعه/کاربران",
    "aggregator": "تجمیع‌کننده",
}
SOURCE_CATEGORIES: tuple[str, ...] = (
    "world", "iran", "coding", "dev", "design", "mobile", "games",
    "audio_video", "open_source", "research",
)
CATEGORY_LABELS_FA: dict[str, str] = {
    "world": "جهان",
    "iran": "ایران",
    "coding": "ابزار کدنویسی",
    "dev": "توسعه و زیرساخت",
    "design": "طراحی، سایت و فروشگاه",
    "mobile": "موبایل",
    "games": "بازی",
    "audio_video": "صدا، تصویر و ویدئو",
    "open_source": "متن‌باز",
    "research": "پژوهش و مدل",
}
# Implemented retrieval adapters. Any other method keeps a source inactive.
SUPPORTED_FETCH_METHODS: tuple[str, ...] = ("rss", "atom", "github_releases", "json_api", "html")
FETCH_METHOD_LABELS_FA: dict[str, str] = {
    "rss": "RSS",
    "atom": "Atom",
    "github_releases": "GitHub Releases",
    "json_api": "JSON API",
    "html": "HTML Changelog",
}
IMAGE_GEN_PROVIDERS: tuple[str, ...] = ("openai", "cloudflare")


def source_method_supported(method: str) -> bool:
    return str(method or "").strip().lower() in SUPPORTED_FETCH_METHODS


def source_type_rank(source_type: str) -> int:
    return SOURCE_TYPE_RANK.get(str(source_type or "media"), 2)


def source_authority(source_type: str, editorial_priority: int, weight: float) -> tuple[int, int, float]:
    """Ordering key for primary-source selection (higher wins)."""
    return (
        source_type_rank(source_type),
        int(editorial_priority or 0),
        round(float(weight or 0.0), 4),
    )


def is_unverified_source(source_type: str, weight: float, unverified_below: float) -> bool:
    """Community content is never treated as confirmed fact; low trust is flagged too."""
    return str(source_type or "").strip().lower() == "community" or float(weight or 0.0) < float(unverified_below)


DEFAULT_CHANNEL_HANDLE = "@DigiVerc"
_CHANNEL_HANDLE_RE = re.compile(r"^@[A-Za-z][A-Za-z0-9_]{3,31}$")


def normalize_channel_handle(value: Any) -> str:
    text = str(value or "").strip()
    if text and not text.startswith("@"):
        text = "@" + text
    return text


def is_valid_channel_handle(value: Any) -> bool:
    return bool(_CHANNEL_HANDLE_RE.fullmatch(str(value or "").strip()))


def _clamp_weight(value: Any, default: float = 0.7) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if number != number:  # NaN
        number = default
    return max(0.0, min(1.0, number))


def _parse_priority(value: Any, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = int(default)
    return max(1, min(5, number))


def _parse_interval_minutes(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = 0
    return max(0, min(1440, number))


def _parse_timeout_seconds(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if number != number:  # NaN
        number = 0.0
    return max(0.0, min(120.0, number))


def _safe_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or value is None:
        return max(minimum, min(maximum, int(default)))
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        number = int(default)
    return max(minimum, min(maximum, number))


def _safe_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    return bool(default)


def _safe_float(value: Any, default: float, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or value is None:
        number = float(default)
    else:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            number = float(default)
        if not math.isfinite(number):
            number = float(default)
    return max(minimum, min(maximum, number))


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    return value if isinstance(value, Mapping) else {}


def _parse_source_entry(entry: Mapping[str, Any]) -> SourceConfig | None:
    sid = str(entry.get("id") or "").strip()
    if not sid:
        return None
    source_type = str(entry.get("source_type") or "media").strip().lower()
    if source_type not in SOURCE_TYPES:
        source_type = "media"
    default_priority = SOURCE_TYPE_DEFAULT_PRIORITY[source_type]
    priority = _parse_priority(entry.get("editorial_priority"), default_priority)
    raw_method = entry.get("fetch_method")
    fetch_method = str(raw_method or "rss").strip().lower()
    enabled = bool(entry.get("enabled", True))
    disabled_reason = ""
    if not source_method_supported(fetch_method):
        enabled = False
        disabled_reason = f"روش دریافت «{fetch_method}» هنوز پیاده‌سازی نشده است"
    options_raw = entry.get("options") or {}
    options = dict(options_raw) if isinstance(options_raw, Mapping) else {}
    return SourceConfig(
        id=sid,
        name=str(entry.get("name") or sid),
        url=str(entry.get("url") or "").strip(),
        category=str(entry.get("category") or "world").strip().lower(),
        language=str(entry.get("language") or "en").strip(),
        weight=_clamp_weight(entry.get("weight", 0.7)),
        enabled=enabled,
        include_keywords=tuple(_as_list(entry.get("include_keywords"))),
        exclude_keywords=tuple(_as_list(entry.get("exclude_keywords"))),
        source_type=source_type,
        editorial_priority=priority,
        topics=tuple(_as_list(entry.get("topics"))),
        platform=str(entry.get("platform") or "").strip(),
        fetch_method=fetch_method,
        interval_minutes=_parse_interval_minutes(entry.get("interval_minutes")),
        timeout_seconds=_parse_timeout_seconds(entry.get("timeout_seconds")),
        options=options,
        notes=str(entry.get("notes") or "").strip(),
        disabled_reason=disabled_reason,
    )


@dataclass(frozen=True)
class ProviderConfig:
    id: str
    base_url: str
    api_key: str = field(repr=False)
    models: tuple[str, ...]
    retries_per_model: int = 2
    timeout_seconds: float = 90.0
    scoring_max_tokens: int = 2000
    rewrite_max_tokens: int = 2500
    probe_max_tokens: int = 500
    extra_headers: Mapping[str, str] = field(default_factory=dict)
    extra_body: Mapping[str, Any] = field(default_factory=dict)
    temperature: float | None = None


@dataclass(frozen=True)
class ImageGenConfig:
    enabled: bool = False
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    model: str = ""
    size: str = "1280x720"
    timeout_seconds: float = 120.0
    disabled_reason: str = ""
    provider: str = "openai"


@dataclass(frozen=True)
class SourceConfig:
    id: str
    name: str
    url: str
    category: str = "world"
    language: str = "en"
    weight: float = 0.7
    enabled: bool = True
    include_keywords: tuple[str, ...] = ()
    exclude_keywords: tuple[str, ...] = ()
    source_type: str = "media"
    editorial_priority: int = 2
    topics: tuple[str, ...] = ()
    platform: str = ""
    fetch_method: str = "rss"
    interval_minutes: int = 0
    timeout_seconds: float = 0.0
    options: Mapping[str, Any] = field(default_factory=dict)
    notes: str = ""
    disabled_reason: str = ""

    def method_supported(self) -> bool:
        return source_method_supported(self.fetch_method)

    def effectively_enabled(self) -> bool:
        return bool(self.enabled and self.method_supported() and not self.disabled_reason)


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    config_path: Path | None = None
    bot_token: str = field(default="", repr=False)
    admin_user_id: int | None = None
    channel_id: str = ""
    channel_handle: str = DEFAULT_CHANNEL_HANDLE
    timezone: str = "Asia/Tehran"

    # paths / logging
    db_path: Path = Path("data/bot.sqlite3")
    log_dir: Path = Path("logs")
    log_level: str = "INFO"
    log_max_bytes: int = 5 * 1024 * 1024
    log_backup_count: int = 3

    # providers & sources
    chain: tuple[ProviderConfig, ...] = ()
    skipped_providers: tuple[tuple[str, str], ...] = ()
    llm_retry_base_seconds: float = 3.0
    llm_retry_max_seconds: float = 30.0
    sources: tuple[SourceConfig, ...] = ()
    unverified_below: float = 0.5
    drop_low_trust: bool = False

    # collection (load is managed per-source scheduling/timeouts/concurrency,
    # never by a global daily publication cap)
    interval_minutes: int = 12
    collect_concurrency: int = 6
    request_timeout_seconds: float = 25.0
    max_age_hours: float = 48.0
    max_summary_chars: int = 1400
    user_agent: str = "Mozilla/5.0 telegram-ai-news-bot/1.0"

    # processing
    process_interval_minutes: int = 2
    score_batch_size: int = 8
    score_batches_per_cycle: int = 3
    rewrite_per_cycle: int = 2
    stale_after_hours: float = 12.0
    min_score: float = 6.0
    max_attempts: int = 4

    # dedup
    title_similarity_threshold: float = 0.82
    compare_window_hours: float = 72.0
    rejected_cooldown_days: float = 7.0

    # review / limits
    card_delay_seconds: float = 1.2
    review_retry_base_seconds: float = 30.0
    review_retry_max_seconds: float = 600.0
    photo_caption_limit: int = 1024
    text_limit: int = 4096

    # automatic editorial reviewer (writing/editing + duplicate check)
    auto_publish_enabled: bool = True
    auto_publish_interval_minutes: int = 15
    auto_publish_max_per_cycle: int = 5

    # health
    daily_report_time: str = "06:00"
    feeds_ok_ratio_warn: float = 0.6

    # images
    images_enabled: bool = True
    image_download_timeout_seconds: float = 20.0
    image_max_bytes: int = 5_000_000
    image_og_enabled: bool = True
    image_og_min_score: float = 7.0
    image_og_timeout_seconds: float = 10.0
    image_og_max_bytes: int = 300_000
    image_gen: ImageGenConfig = field(default_factory=ImageGenConfig)

    # maintenance
    maintenance_retention_days: float = 30.0
    maintenance_interval_hours: float = 24.0

    # optional daily uptime ping (e.g. healthchecks.io)
    healthcheck_ping_url: str = field(default="", repr=False)

    # directories
    prompts_dir: Path = Path("prompts")
    env_secret_values: tuple[str, ...] = field(default=(), repr=False)

    # ------------------------------------------------------------------
    def secrets(self) -> tuple[str, ...]:
        """All secret values that must never appear in logs."""
        vals: list[str] = [self.bot_token, *self.env_secret_values]
        vals.extend(p.api_key for p in self.chain)
        if self.image_gen.api_key:
            vals.append(self.image_gen.api_key)
        if self.healthcheck_ping_url:
            vals.append(self.healthcheck_ping_url)
        return tuple(v for v in dict.fromkeys(vals) if v and len(v) >= 6)

    def missing_required(self) -> list[str]:
        missing: list[str] = []
        if not self.bot_token:
            missing.append("TELEGRAM_BOT_TOKEN")
        if not self.admin_user_id:
            missing.append("ADMIN_USER_ID")
        if not self.channel_id:
            missing.append("CHANNEL_ID")
        if not self.chain:
            missing.append("LLM provider (OPENAI_COMPATIBLE_BASE_URL / OPENAI_COMPATIBLE_API_KEY / OPENAI_COMPATIBLE_MODELS)")
        return missing

    def validate(self) -> None:
        """Reject unsafe/invalid configuration before any scheduler/job starts.

        Policy (documented in README):
        - Identity/secrets, timezone, daily_report_time, limits and the model
          chain are validated strictly and rejected with ConfigError.
        - Numeric tuning values loaded from config.yaml are parsed and clamped
          to safe bounds by ``load_settings`` so malformed YAML cannot crash
          the scheduler; hand-built Settings objects outside those bounds are
          rejected here.
        """
        missing = self.missing_required()
        if missing:
            raise ConfigError("Missing required configuration: " + ", ".join(missing))
        if not is_valid_channel_handle(self.channel_handle):
            raise ConfigError("app.channel_handle must look like @ChannelUsername")
        try:
            ZoneInfo(str(self.timezone or ""))
        except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
            raise ConfigError(f"Invalid timezone: {self.timezone!r}") from exc

        def _range(name: str, value: Any, lo: float, hi: float) -> None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"{name} must be a number")
            number = float(value)
            if not math.isfinite(number) or not (lo <= number <= hi):
                raise ConfigError(f"{name} must be between {lo} and {hi}")

        def _int_range(name: str, value: Any, lo: int, hi: int) -> None:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"{name} must be an integer")
            if not (lo <= value <= hi):
                raise ConfigError(f"{name} must be between {lo} and {hi}")

        def _http_url(name: str, value: Any) -> None:
            text = str(value or "").strip() if isinstance(value, str) else ""
            try:
                parts = urlsplit(text)
            except ValueError as exc:
                raise ConfigError(f"{name} must be a valid http(s) URL") from exc
            if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
                raise ConfigError(f"{name} must be a valid http(s) URL")

        _int_range("collection.interval_minutes", self.interval_minutes, 1, 1440)
        _int_range("collection.concurrency", self.collect_concurrency, 1, 20)
        _range("collection.request_timeout_seconds", self.request_timeout_seconds, 1, 120)
        _range("collection.max_age_hours", self.max_age_hours, 1, 720)
        _int_range("collection.max_summary_chars", self.max_summary_chars, 50, 10000)
        if not isinstance(self.user_agent, str) or not self.user_agent.strip():
            raise ConfigError("collection.user_agent cannot be empty")
        _int_range("processing.interval_minutes", self.process_interval_minutes, 1, 1440)
        _int_range("processing.score_batch_size", self.score_batch_size, 1, 100)
        _int_range("processing.score_batches_per_cycle", self.score_batches_per_cycle, 1, 50)
        _int_range("processing.rewrite_per_cycle", self.rewrite_per_cycle, 1, 50)
        _range("processing.stale_after_hours", self.stale_after_hours, 0.1, 720)
        _range("processing.min_score", self.min_score, 1, 10)
        _int_range("processing.max_attempts", self.max_attempts, 1, 20)
        if not isinstance(self.log_level, str) or self.log_level.upper() not in (
            "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
        ):
            raise ConfigError("app.log_level must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
        _int_range("app.log_max_bytes", self.log_max_bytes, 1024, 100_000_000)
        _int_range("app.log_backup_count", self.log_backup_count, 1, 100)
        _range("review.card_delay_seconds", self.card_delay_seconds, 0, 60)
        _range("review.retry_base_seconds", self.review_retry_base_seconds, 1, 3600)
        _range("review.retry_max_seconds", self.review_retry_max_seconds, 1, 7200)
        if self.review_retry_max_seconds < self.review_retry_base_seconds:
            raise ConfigError("review.retry_max_seconds cannot be less than review.retry_base_seconds")
        if not isinstance(self.auto_publish_enabled, bool):
            raise ConfigError("auto_publish.enabled must be a boolean")
        _int_range("auto_publish.interval_minutes", self.auto_publish_interval_minutes, 1, 1440)
        _int_range("auto_publish.max_per_cycle", self.auto_publish_max_per_cycle, 1, 50)
        _range("llm.retry_base_seconds", self.llm_retry_base_seconds, 0.1, 300)
        _range("llm.retry_max_seconds", self.llm_retry_max_seconds, 0.1, 3600)
        if self.llm_retry_max_seconds < self.llm_retry_base_seconds:
            raise ConfigError("llm.retry_max_seconds cannot be less than llm.retry_base_seconds")
        if not self.chain:
            raise ConfigError("llm.chain must contain at least one enabled provider")
        for provider in self.chain:
            if not isinstance(provider.id, str) or not provider.id.strip():
                raise ConfigError("llm provider id cannot be empty")
            if not isinstance(provider.base_url, str) or not provider.base_url.strip():
                raise ConfigError(f"llm.{provider.id}.base_url cannot be empty")
            _http_url(f"llm.{provider.id}.base_url", provider.base_url)
            if not isinstance(provider.api_key, str) or not provider.api_key.strip():
                raise ConfigError(f"llm.{provider.id}.api_key cannot be empty")
            if (
                not provider.models
                or any(not isinstance(model, str) or not model.strip() for model in provider.models)
            ):
                raise ConfigError(f"llm.{provider.id}.models cannot be empty")
            _range(f"llm.{provider.id}.timeout_seconds", provider.timeout_seconds, 1, 600)
            _int_range(f"llm.{provider.id}.retries_per_model", provider.retries_per_model, 0, 10)
            for name, value in (
                ("scoring_max_tokens", provider.scoring_max_tokens),
                ("rewrite_max_tokens", provider.rewrite_max_tokens),
                ("probe_max_tokens", provider.probe_max_tokens),
            ):
                _int_range(f"llm.{provider.id}.{name}", value, 1, 100_000)
        _range("images.download_timeout_seconds", self.image_download_timeout_seconds, 1, 300)
        _range("images.og_image.timeout_seconds", self.image_og_timeout_seconds, 1, 300)
        _range("images.generated.timeout_seconds", self.image_gen.timeout_seconds, 1, 600)
        if self.image_gen.provider not in IMAGE_GEN_PROVIDERS:
            raise ConfigError(
                "images.generated.provider must be one of: " + ", ".join(IMAGE_GEN_PROVIDERS)
            )
        _int_range("images.max_bytes", self.image_max_bytes, 1024, 5_000_000)
        _int_range("images.og_image.max_bytes", self.image_og_max_bytes, 1024, 10_000_000)
        _range("images.og_image.min_score", self.image_og_min_score, 1, 10)
        if self.image_gen.enabled:
            if not isinstance(self.image_gen.base_url, str) or not self.image_gen.base_url.strip():
                raise ConfigError("images.generated.base_url cannot be empty when enabled")
            _http_url("images.generated.base_url", self.image_gen.base_url)
            if not isinstance(self.image_gen.api_key, str) or not self.image_gen.api_key.strip():
                raise ConfigError("images.generated.api_key cannot be empty when enabled")
            if not isinstance(self.image_gen.model, str) or not self.image_gen.model.strip():
                raise ConfigError("images.generated.model cannot be empty when enabled")
            if not re.fullmatch(r"\d{2,5}x\d{2,5}", str(self.image_gen.size or "").strip()):
                raise ConfigError("images.generated.size must look like WIDTHxHEIGHT")
        _int_range("review.text_limit", self.text_limit, 100, 4096)
        _int_range("review.photo_caption_limit", self.photo_caption_limit, 1, 1024)
        _range("sources.unverified_below", self.unverified_below, 0, 1)
        _range("health.feeds_ok_ratio_warn", self.feeds_ok_ratio_warn, 0, 1)
        _range("dedup.title_similarity_threshold", self.title_similarity_threshold, 0, 1)
        _range("dedup.compare_window_hours", self.compare_window_hours, 1, 24 * 60)
        _range("dedup.rejected_cooldown_days", self.rejected_cooldown_days, 0, 365)
        _range("maintenance.retention_days", self.maintenance_retention_days, 1, 3650)
        _range("maintenance.interval_hours", self.maintenance_interval_hours, 1, 720)
        if not self.daily_report_time or not re.fullmatch(r"\d{1,2}:\d{2}", str(self.daily_report_time)):
            raise ConfigError("health.daily_report_time must be HH:MM")
        hh, mm = str(self.daily_report_time).split(":")
        if not (0 <= int(hh) <= 23 and 0 <= int(mm) <= 59):
            raise ConfigError("health.daily_report_time must be HH:MM")
        for source in self.sources:
            if source.enabled and not source.method_supported():
                raise ConfigError(
                    f"source {source.id!r} uses unsupported fetch_method {source.fetch_method!r}"
                )


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


def _env_get(env: Mapping[str, str], name: str | None, default: str = "") -> str:
    if not name:
        return default
    value = env.get(name)
    if value is None or value == "":
        return default
    return str(value).strip()


def _resolve(base: Path, value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else base / p


def load_settings(
    base_dir: str | os.PathLike[str] | None = None,
    env_file: str | os.PathLike[str] | None = None,
    config_file: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> Settings:
    """Load settings from config.yaml and .env.

    Values already present in the process environment win over .env.
    An explicit ``env`` mapping can be passed (used in tests) to avoid .env.
    """
    base = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    env_path = Path(env_file) if env_file else base / ".env"
    cfg_path = Path(config_file) if config_file else base / "config.yaml"

    if env is None:
        if env_path.exists():
            load_dotenv(env_path, override=False)
        environ: Mapping[str, str] = os.environ
    else:
        environ = env

    if not cfg_path.exists():
        raise ConfigError(f"config file not found: {cfg_path}")
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError, UnicodeError) as exc:
        raise ConfigError(f"could not read config file {cfg_path}: {type(exc).__name__}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError("config.yaml must contain a mapping at the top level")

    app = _section(raw, "app")
    llm = _section(raw, "llm")
    coll = _section(raw, "collection")
    proc = _section(raw, "processing")
    dedup = _section(raw, "dedup")
    review = _section(raw, "review")
    auto_pub = _section(raw, "auto_publish")
    health = _section(raw, "health")
    images = _section(raw, "images")
    gen_raw = _section(images, "generated")
    og_raw = _section(images, "og_image")
    maint = _section(raw, "maintenance")
    src_raw = raw.get("sources", {})
    # Support both `sources: {list: [...], unverified_below: ...}` and a plain list.
    if isinstance(src_raw, list):
        src_list = src_raw
        src_unverified = 0.5
        src_drop = False
    elif isinstance(src_raw, Mapping):
        src_list = src_raw.get("list", []) or []
        src_unverified = _safe_float(src_raw.get("unverified_below", 0.5), 0.5, 0.0, 1.0)
        src_drop = bool(src_raw.get("drop_low_trust", False))
    else:
        src_list = []
        src_unverified = 0.5
        src_drop = False
    if not isinstance(src_list, list):
        src_list = []

    # ---------------- providers ----------------
    chain: list[ProviderConfig] = []
    skipped: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    chain_raw = llm.get("chain", []) or []
    if not isinstance(chain_raw, list):
        chain_raw = []
    for entry in chain_raw:
        if not isinstance(entry, Mapping):
            continue
        pid = str(entry.get("id") or f"provider{len(chain) + 1}")
        if pid in seen_ids:
            pid = f"{pid}-{len(seen_ids)}"
        seen_ids.add(pid)
        if not bool(entry.get("enabled", True)):
            skipped.append((pid, "disabled in config.yaml"))
            continue
        base_url = _env_get(environ, entry.get("base_url_env")) or str(entry.get("base_url") or "")
        api_key = _env_get(environ, entry.get("api_key_env"))
        models = _as_list(_env_get(environ, entry.get("models_env"))) if entry.get("models_env") else []
        if not models:
            models = _as_list(entry.get("models")) or _as_list(entry.get("default_models"))
        if not api_key:
            skipped.append((pid, f"missing API key ({entry.get('api_key_env', '?')})"))
            continue
        if not base_url:
            skipped.append((pid, "missing base URL"))
            continue
        if not models:
            skipped.append((pid, "no models configured"))
            continue
        temp = entry.get("temperature", None)
        try:
            temperature = float(temp) if temp is not None else None
            if temperature is not None and not math.isfinite(temperature):
                temperature = None
        except (TypeError, ValueError):
            temperature = None
        extra_headers = entry.get("extra_headers") or {}
        extra_body = entry.get("extra_body") or {}
        chain.append(
            ProviderConfig(
                id=pid,
                base_url=base_url.rstrip("/"),
                api_key=api_key,
                models=tuple(models),
                retries_per_model=_safe_int(entry.get("retries_per_model", 2), 2, 0, 10),
                timeout_seconds=_safe_float(entry.get("timeout_seconds", 90), 90.0, 1.0, 600.0),
                scoring_max_tokens=_safe_int(entry.get("scoring_max_tokens", 2000), 2000, 1, 100_000),
                rewrite_max_tokens=_safe_int(entry.get("rewrite_max_tokens", 2500), 2500, 1, 100_000),
                probe_max_tokens=_safe_int(entry.get("probe_max_tokens", 500), 500, 1, 100_000),
                extra_headers={
                    str(k): str(v) for k, v in extra_headers.items()
                } if isinstance(extra_headers, Mapping) else {},
                extra_body=dict(extra_body) if isinstance(extra_body, Mapping) else {},
                temperature=temperature,
            )
        )

    # ---------------- image generation ----------------
    gen_enabled = bool(gen_raw.get("enabled", False))
    gen_provider = (
        _env_get(environ, gen_raw.get("provider_env"))
        or str(gen_raw.get("provider") or "openai")
    ).strip().lower()
    gen_base = _env_get(environ, gen_raw.get("base_url_env")) or str(gen_raw.get("base_url") or "")
    gen_key = _env_get(environ, gen_raw.get("api_key_env"))
    gen_model = _env_get(environ, gen_raw.get("model_env")) or str(gen_raw.get("model") or "")
    gen_reason = ""
    gen_active = gen_enabled
    if not gen_enabled:
        gen_reason = "disabled in config.yaml"
    elif not (gen_base and gen_key and gen_model):
        gen_reason = "missing image service base URL / key / model"
        gen_active = False
    image_gen = ImageGenConfig(
        enabled=gen_active,
        base_url=gen_base.rstrip("/"),
        api_key=gen_key,
        model=gen_model,
        size=str(gen_raw.get("size", "1280x720")),
        timeout_seconds=_safe_float(gen_raw.get("timeout_seconds", 120), 120.0, 1.0, 600.0),
        disabled_reason=gen_reason,
        provider=gen_provider,
    )

    # ---------------- sources ----------------
    sources: list[SourceConfig] = []
    seen_src: set[str] = set()
    for s in src_list:
        if not isinstance(s, Mapping):
            continue
        parsed = _parse_source_entry(s)
        if parsed is None or parsed.id in seen_src:
            continue
        seen_src.add(parsed.id)
        sources.append(parsed)

    # ---------------- secrets (for log redaction) ----------------
    secret_values: list[str] = []
    for key, value in environ.items():
        upper = key.upper()
        if any(tag in upper for tag in ("TOKEN", "API_KEY", "SECRET", "PASSWORD")) and value and len(value) >= 6:
            secret_values.append(str(value))
    # Also read secrets from .env file that may not be in the current env mapping.
    if env is None and env_path.exists():
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                upper = k.strip().upper()
                v = v.strip().strip('"').strip("'")
                if any(tag in upper for tag in ("TOKEN", "API_KEY", "SECRET", "PASSWORD")) and len(v) >= 6:
                    secret_values.append(v)
        except OSError:
            pass

    admin_raw = _env_get(environ, "ADMIN_USER_ID")
    try:
        admin_id: int | None = int(admin_raw) if admin_raw else None
    except ValueError:
        admin_id = None
    channel_handle = normalize_channel_handle(
        app.get("channel_handle") or DEFAULT_CHANNEL_HANDLE
    )

    tz = _env_get(environ, "TIMEZONE") or str(app.get("timezone") or "Asia/Tehran").strip()
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
        raise ConfigError(f"Invalid timezone: {tz!r}") from exc

    llm_base = _safe_float(llm.get("retry_base_seconds", 3), 3.0, 0.1, 300.0)
    llm_max = _safe_float(llm.get("retry_max_seconds", 30), 30.0, 0.1, 3600.0)
    if llm_max < llm_base:
        llm_max = llm_base
    log_level = str(app.get("log_level", "INFO")).upper()
    if log_level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        log_level = "INFO"
    review_retry_base = _safe_float(review.get("retry_base_seconds", 30), 30.0, 1.0, 3600.0)
    review_retry_max = _safe_float(review.get("retry_max_seconds", 600), 600.0, 1.0, 7200.0)
    if review_retry_max < review_retry_base:
        review_retry_max = review_retry_base

    return Settings(
        base_dir=base,
        config_path=cfg_path,
        bot_token=_env_get(environ, "TELEGRAM_BOT_TOKEN"),
        admin_user_id=admin_id,
        channel_id=_env_get(environ, "CHANNEL_ID"),
        channel_handle=channel_handle,
        timezone=tz,
        db_path=_resolve(base, str(app.get("db_path", "data/bot.sqlite3"))),
        log_dir=_resolve(base, str(app.get("log_dir", "logs"))),
        log_level=log_level,
        log_max_bytes=_safe_int(app.get("log_max_bytes", 5 * 1024 * 1024), 5 * 1024 * 1024, 1024, 100_000_000),
        log_backup_count=_safe_int(app.get("log_backup_count", 3), 3, 1, 100),
        chain=tuple(chain),
        skipped_providers=tuple(skipped),
        llm_retry_base_seconds=llm_base,
        llm_retry_max_seconds=llm_max,
        sources=tuple(sources),
        unverified_below=src_unverified,
        drop_low_trust=src_drop,
        interval_minutes=_safe_int(coll.get("interval_minutes", 12), 12, 1, 1440),
        collect_concurrency=_safe_int(coll.get("concurrency", 6), 6, 1, 20),
        request_timeout_seconds=_safe_float(coll.get("request_timeout_seconds", 25), 25.0, 1.0, 120.0),
        max_age_hours=_safe_float(coll.get("max_age_hours", 48), 48.0, 1.0, 720.0),
        max_summary_chars=_safe_int(coll.get("max_summary_chars", 1400), 1400, 50, 10_000),
        user_agent=(
            str(coll.get("user_agent") or "").strip()
            or "Mozilla/5.0 telegram-ai-news-bot/1.0"
        ),
        process_interval_minutes=_safe_int(proc.get("interval_minutes", 2), 2, 1, 1440),
        score_batch_size=_safe_int(proc.get("score_batch_size", 8), 8, 1, 100),
        score_batches_per_cycle=_safe_int(proc.get("score_batches_per_cycle", 3), 3, 1, 50),
        rewrite_per_cycle=_safe_int(proc.get("rewrite_per_cycle", 2), 2, 1, 50),
        stale_after_hours=_safe_float(proc.get("stale_after_hours", 12), 12.0, 0.1, 720.0),
        min_score=_safe_float(proc.get("min_score", 6.0), 6.0, 1.0, 10.0),
        max_attempts=_safe_int(proc.get("max_attempts", 4), 4, 1, 20),
        title_similarity_threshold=_safe_float(dedup.get("title_similarity_threshold", 0.82), 0.82, 0.0, 1.0),
        compare_window_hours=_safe_float(dedup.get("compare_window_hours", 72), 72.0, 1.0, 1440.0),
        rejected_cooldown_days=_safe_float(dedup.get("rejected_cooldown_days", 7), 7.0, 0.0, 365.0),
        card_delay_seconds=_safe_float(review.get("card_delay_seconds", 1.2), 1.2, 0.0, 60.0),
        review_retry_base_seconds=review_retry_base,
        review_retry_max_seconds=review_retry_max,
        photo_caption_limit=_safe_int(review.get("photo_caption_limit", 1024), 1024, 1, 1024),
        text_limit=_safe_int(review.get("text_limit", 4096), 4096, 100, 4096),
        auto_publish_enabled=_safe_bool(auto_pub.get("enabled", True), True),
        auto_publish_interval_minutes=_safe_int(auto_pub.get("interval_minutes", 15), 15, 1, 1440),
        auto_publish_max_per_cycle=_safe_int(auto_pub.get("max_per_cycle", 5), 5, 1, 50),
        daily_report_time=str(health.get("daily_report_time", "06:00")).strip(),
        feeds_ok_ratio_warn=_safe_float(health.get("feeds_ok_ratio_warn", 0.6), 0.6, 0.0, 1.0),
        images_enabled=bool(images.get("enabled", True)),
        image_download_timeout_seconds=_safe_float(images.get("download_timeout_seconds", 20), 20.0, 1.0, 300.0),
        image_max_bytes=_safe_int(images.get("max_bytes", 5_000_000), 5_000_000, 1024, 5_000_000),
        image_og_enabled=bool(og_raw.get("enabled", True)),
        image_og_min_score=_safe_float(og_raw.get("min_score", 7.0), 7.0, 1.0, 10.0),
        image_og_timeout_seconds=_safe_float(og_raw.get("timeout_seconds", 10), 10.0, 1.0, 300.0),
        image_og_max_bytes=_safe_int(og_raw.get("max_bytes", 300_000), 300_000, 1024, 10_000_000),
        image_gen=image_gen,
        maintenance_retention_days=_safe_float(maint.get("retention_days", 30), 30.0, 1.0, 3650.0),
        maintenance_interval_hours=_safe_float(maint.get("interval_hours", 24), 24.0, 1.0, 720.0),
        healthcheck_ping_url=_env_get(environ, "HEALTHCHECK_PING_URL"),
        prompts_dir=_resolve(base, str(app.get("prompts_dir", "prompts"))),
        env_secret_values=tuple(dict.fromkeys(secret_values)),
    )
