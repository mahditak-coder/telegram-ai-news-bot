"""Configuration loading: secrets from .env, rules/sources/models from config.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml
from dotenv import load_dotenv


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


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
    size: str = "1024x1024"
    timeout_seconds: float = 120.0
    label: str = "🤖 تصویر ساخته‌شده با هوش مصنوعی"
    disabled_reason: str = ""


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


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    bot_token: str = field(default="", repr=False)
    admin_user_id: int | None = None
    channel_id: str = ""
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

    # collection
    interval_minutes: int = 12
    request_timeout_seconds: float = 25.0
    max_age_hours: float = 48.0
    max_summary_chars: int = 1400
    user_agent: str = "Mozilla/5.0 telegram-ai-news-bot/1.0"

    # processing
    process_interval_minutes: int = 2
    score_batch_size: int = 8
    score_batches_per_cycle: int = 3
    rewrite_per_cycle: int = 2
    daily_cap: int = 8
    urgent_breaks_cap: bool = True
    stale_after_hours: float = 12.0
    min_score: float = 4.0
    max_attempts: int = 4

    # dedup
    title_similarity_threshold: float = 0.82
    compare_window_hours: float = 72.0
    rejected_cooldown_days: float = 7.0

    # review / limits
    card_delay_seconds: float = 1.2
    photo_caption_limit: int = 1024
    text_limit: int = 4096

    # health
    daily_report_time: str = "06:00"
    feeds_ok_ratio_warn: float = 0.6

    # images
    images_enabled: bool = True
    image_download_timeout_seconds: float = 20.0
    image_max_bytes: int = 9_000_000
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
        missing = self.missing_required()
        if missing:
            raise ConfigError("Missing required configuration: " + ", ".join(missing))
        if not (1 <= self.daily_cap <= 50):
            raise ConfigError("processing.daily_cap must be between 1 and 50")
        if not (1 <= self.interval_minutes <= 1440):
            raise ConfigError("collection.interval_minutes is out of range")
        try:
            hh, mm = self.daily_report_time.split(":")
            assert 0 <= int(hh) <= 23 and 0 <= int(mm) <= 59
        except Exception as exc:  # noqa: BLE001
            raise ConfigError("health.daily_report_time must be HH:MM") from exc
        if self.photo_caption_limit > 1024:
            raise ConfigError("review.photo_caption_limit cannot exceed Telegram's 1024 limit")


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
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    app = raw.get("app", {})
    llm = raw.get("llm", {})
    coll = raw.get("collection", {})
    proc = raw.get("processing", {})
    dedup = raw.get("dedup", {})
    review = raw.get("review", {})
    health = raw.get("health", {})
    images = raw.get("images", {})
    gen_raw = images.get("generated", {}) or {}
    og_raw = images.get("og_image", {}) or {}
    maint = raw.get("maintenance", {}) or {}
    src_raw = raw.get("sources", {}) or {}
    # Support both `sources: {list: [...], unverified_below: ...}` and a plain list.
    if isinstance(src_raw, list):
        src_list = src_raw
        src_unverified = 0.5
        src_drop = False
    else:
        src_list = src_raw.get("list", []) or []
        src_unverified = float(src_raw.get("unverified_below", 0.5))
        src_drop = bool(src_raw.get("drop_low_trust", False))

    # ---------------- providers ----------------
    chain: list[ProviderConfig] = []
    skipped: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for entry in llm.get("chain", []) or []:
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
        chain.append(
            ProviderConfig(
                id=pid,
                base_url=base_url.rstrip("/"),
                api_key=api_key,
                models=tuple(models),
                retries_per_model=max(0, int(entry.get("retries_per_model", 2))),
                timeout_seconds=float(entry.get("timeout_seconds", 90)),
                scoring_max_tokens=int(entry.get("scoring_max_tokens", 2000)),
                rewrite_max_tokens=int(entry.get("rewrite_max_tokens", 2500)),
                probe_max_tokens=int(entry.get("probe_max_tokens", 500)),
                extra_headers={str(k): str(v) for k, v in (entry.get("extra_headers") or {}).items()},
                extra_body=dict(entry.get("extra_body") or {}),
                temperature=float(temp) if temp is not None else None,
            )
        )

    # ---------------- image generation ----------------
    gen_enabled = bool(gen_raw.get("enabled", False))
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
        size=str(gen_raw.get("size", "1024x1024")),
        timeout_seconds=float(gen_raw.get("timeout_seconds", 120)),
        label=str(gen_raw.get("label", "🤖 تصویر ساخته‌شده با هوش مصنوعی")),
        disabled_reason=gen_reason,
    )

    # ---------------- sources ----------------
    sources: list[SourceConfig] = []
    seen_src: set[str] = set()
    for s in src_list:
        sid = str(s.get("id") or "").strip()
        if not sid or sid in seen_src:
            continue
        seen_src.add(sid)
        sources.append(
            SourceConfig(
                id=sid,
                name=str(s.get("name") or sid),
                url=str(s.get("url") or "").strip(),
                category=str(s.get("category") or "world"),
                language=str(s.get("language") or "en"),
                weight=float(s.get("weight", 0.7)),
                enabled=bool(s.get("enabled", True)),
                include_keywords=tuple(_as_list(s.get("include_keywords"))),
                exclude_keywords=tuple(_as_list(s.get("exclude_keywords"))),
            )
        )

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

    tz = _env_get(environ, "TIMEZONE") or str(app.get("timezone") or "Asia/Tehran")

    return Settings(
        base_dir=base,
        bot_token=_env_get(environ, "TELEGRAM_BOT_TOKEN"),
        admin_user_id=admin_id,
        channel_id=_env_get(environ, "CHANNEL_ID"),
        timezone=tz,
        db_path=_resolve(base, str(app.get("db_path", "data/bot.sqlite3"))),
        log_dir=_resolve(base, str(app.get("log_dir", "logs"))),
        log_level=str(app.get("log_level", "INFO")).upper(),
        log_max_bytes=int(app.get("log_max_bytes", 5 * 1024 * 1024)),
        log_backup_count=int(app.get("log_backup_count", 3)),
        chain=tuple(chain),
        skipped_providers=tuple(skipped),
        llm_retry_base_seconds=float(llm.get("retry_base_seconds", 3)),
        llm_retry_max_seconds=float(llm.get("retry_max_seconds", 30)),
        sources=tuple(sources),
        unverified_below=src_unverified,
        drop_low_trust=src_drop,
        interval_minutes=int(coll.get("interval_minutes", 12)),
        request_timeout_seconds=float(coll.get("request_timeout_seconds", 25)),
        max_age_hours=float(coll.get("max_age_hours", 48)),
        max_summary_chars=int(coll.get("max_summary_chars", 1400)),
        user_agent=str(coll.get("user_agent", "Mozilla/5.0 telegram-ai-news-bot/1.0")),
        process_interval_minutes=int(proc.get("interval_minutes", 2)),
        score_batch_size=max(1, int(proc.get("score_batch_size", 8))),
        score_batches_per_cycle=max(1, int(proc.get("score_batches_per_cycle", 3))),
        rewrite_per_cycle=max(1, int(proc.get("rewrite_per_cycle", 2))),
        daily_cap=int(proc.get("daily_cap", 8)),
        urgent_breaks_cap=bool(proc.get("urgent_breaks_cap", True)),
        stale_after_hours=float(proc.get("stale_after_hours", 12)),
        min_score=float(proc.get("min_score", 4.0)),
        max_attempts=max(1, int(proc.get("max_attempts", 4))),
        title_similarity_threshold=float(dedup.get("title_similarity_threshold", 0.82)),
        compare_window_hours=float(dedup.get("compare_window_hours", 72)),
        rejected_cooldown_days=float(dedup.get("rejected_cooldown_days", 7)),
        card_delay_seconds=float(review.get("card_delay_seconds", 1.2)),
        photo_caption_limit=int(review.get("photo_caption_limit", 1024)),
        text_limit=int(review.get("text_limit", 4096)),
        daily_report_time=str(health.get("daily_report_time", "06:00")),
        feeds_ok_ratio_warn=float(health.get("feeds_ok_ratio_warn", 0.6)),
        images_enabled=bool(images.get("enabled", True)),
        image_download_timeout_seconds=float(images.get("download_timeout_seconds", 20)),
        image_max_bytes=int(images.get("max_bytes", 9_000_000)),
        image_og_enabled=bool(og_raw.get("enabled", True)),
        image_og_min_score=float(og_raw.get("min_score", 7.0)),
        image_og_timeout_seconds=float(og_raw.get("timeout_seconds", 10)),
        image_og_max_bytes=max(1024, int(og_raw.get("max_bytes", 300_000))),
        image_gen=image_gen,
        maintenance_retention_days=float(maint.get("retention_days", 30)),
        maintenance_interval_hours=float(maint.get("interval_hours", 24)),
        healthcheck_ping_url=_env_get(environ, "HEALTHCHECK_PING_URL"),
        prompts_dir=_resolve(base, str(app.get("prompts_dir", "prompts"))),
        env_secret_values=tuple(dict.fromkeys(secret_values)),
    )
