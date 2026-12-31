"""`doctor`: test bot, channel, model keys, feeds and database separately."""

from __future__ import annotations

import argparse
import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

import httpx
from aiogram import Bot

from .config import Settings, load_settings
from .db import Database
from .llm import LLMClient, build_targets
from .repository import Repository
from .sources import FeedError, fetch_feed

log = logging.getLogger(__name__)


@dataclass
class CheckResult:
    key: str
    title: str
    ok: bool
    critical: bool = False
    detail: str = ""
    skipped: bool = False


ICON_OK = "✅"
ICON_FAIL = "❌"
ICON_SKIP = "⏭️"


def format_report(results: list[CheckResult]) -> str:
    lines: list[str] = ["🩺 نتیجهٔ آزمایش سیستم (doctor)", ""]
    for r in results:
        icon = ICON_SKIP if r.skipped else (ICON_OK if r.ok else ICON_FAIL)
        line = f"{icon} {r.title}"
        if r.detail:
            line += f" — {r.detail}"
        lines.append(line)
    failed = [r for r in results if not r.ok and not r.skipped]
    critical_failed = [r for r in failed if r.critical]
    lines.append("")
    if not failed:
        lines.append("🎉 همهٔ بخش‌های آزمایش‌شده سالم هستند.")
    elif critical_failed:
        lines.append("⛔ بخش‌های حیاتی مشکل دارند: " + "، ".join(r.title for r in critical_failed))
    else:
        lines.append("⚠️ بعضی بخش‌ها مشکل دارند ولی بخش‌های حیاتی سالم‌اند.")
    return "\n".join(lines)


def split_message(text: str, limit: int = 4000) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current = ""
    for line in text.split("\n"):
        if len(current) + len(line) + 1 > limit:
            if current:
                chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks


async def run_doctor(
    settings: Settings,
    *,
    repo: Repository | None = None,
    bot: Bot | None = None,
    llm: LLMClient | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[CheckResult]:
    results: list[CheckResult] = []

    # ---------------- config ----------------
    missing = settings.missing_required()
    active_chain = " → ".join(f"{p.id}/{'|'.join(p.models)}" for p in settings.chain) or "—"
    skipped_txt = "؛ ".join(f"{pid}: {why}" for pid, why in settings.skipped_providers) or "—"
    results.append(CheckResult(
        key="config",
        title="پیکربندی",
        ok=not missing,
        critical=True,
        detail=("همهٔ مقادیر لازم موجود است" if not missing else "مقادیر کم: " + "، ".join(missing))
        + f" | زنجیرهٔ مدل: {active_chain} | غیرفعال: {skipped_txt}",
    ))

    # ---------------- database ----------------
    own_db: Database | None = None
    try:
        if repo is None:
            own_db = Database(settings.db_path)
            repo = Repository(own_db)
        integrity = repo.db.integrity_check()
        counts = repo.counts_by_status()
        total = sum(counts.values())
        results.append(CheckResult(
            key="database",
            title="پایگاه دادهٔ SQLite",
            ok=integrity.lower() == "ok",
            critical=True,
            detail=f"integrity={integrity} | مجموع خبر={total} | در صف={repo.queue_count()}",
        ))
    except Exception as exc:  # noqa: BLE001
        results.append(CheckResult(key="database", title="پایگاه دادهٔ SQLite", ok=False, critical=True,
                                   detail=f"{type(exc).__name__}: {str(exc)[:160]}"))
        if repo is None and own_db is not None:
            own_db.close()
        own_db = None

    # ---------------- telegram bot ----------------
    own_bot = False
    me = None
    if bot is None:
        if not settings.bot_token:
            results.append(CheckResult(key="bot", title="اتصال ربات تلگرام", ok=False, critical=True,
                                       detail="TELEGRAM_BOT_TOKEN خالی است"))
        else:
            bot = Bot(token=settings.bot_token)
            own_bot = True
    if bot is not None:
        try:
            me = await bot.get_me()
            results.append(CheckResult(
                key="bot", title="اتصال ربات تلگرام", ok=True, critical=True,
                detail=f"@{me.username} (id={me.id})",
            ))
        except Exception as exc:  # noqa: BLE001
            results.append(CheckResult(key="bot", title="اتصال ربات تلگرام", ok=False, critical=True,
                                       detail=f"{type(exc).__name__}: {str(exc)[:160]}"))

    # ---------------- channel ----------------
    if bot is not None and me is not None and settings.channel_id:
        try:
            chat = await bot.get_chat(settings.channel_id)
            is_channel = str(chat.type) == "channel"
            member = await bot.get_chat_member(settings.channel_id, me.id)
            status = str(member.status)
            is_admin = status in ("administrator", "creator")
            ok = is_channel and is_admin
            detail = f"کانال «{chat.title}» (@{chat.username or '—'}) | وضعیت ربات: {status}"
            if not is_channel:
                detail += " | مقصد یک کانال نیست"
            if not is_admin:
                detail += " | ربات ادمین کانال نیست؛ آن را ادمین کنید"
            results.append(CheckResult(key="channel", title="دسترسی کانال", ok=ok, critical=True, detail=detail))
        except Exception as exc:  # noqa: BLE001
            results.append(CheckResult(key="channel", title="دسترسی کانال", ok=False, critical=True,
                                       detail=f"{type(exc).__name__}: {str(exc)[:160]}"))
    elif not settings.channel_id:
        results.append(CheckResult(key="channel", title="دسترسی کانال", ok=False, critical=True,
                                   detail="CHANNEL_ID خالی است"))

    # ---------------- models ----------------
    if llm is None:
        llm = LLMClient.from_settings(settings)
    targets = build_targets(settings)
    probe_targets = []
    seen_providers: set[str] = set()
    for t in targets:
        if t.provider_id not in seen_providers:
            seen_providers.add(t.provider_id)
            probe_targets.append(t)
    if not probe_targets:
        results.append(CheckResult(key="llm", title="مدل‌های زبانی", ok=False, critical=True,
                                   detail="هیچ ارائه‌دهندهٔ فعالی با کلید و مدل تنظیم نشده است"))
    else:
        any_ok = False
        for t in probe_targets:
            ok, detail = await llm.probe(t)
            any_ok = any_ok or ok
            results.append(CheckResult(
                key=f"llm:{t.label}", title=f"مدل {t.label}", ok=ok, critical=False, detail=detail,
            ))
        results.append(CheckResult(
            key="llm", title="زنجیرهٔ مدل‌ها", ok=any_ok, critical=True,
            detail="حداقل یک مدل پاسخ داد" if any_ok else "هیچ مدلی پاسخ نداد",
        ))
    for pid, why in settings.skipped_providers:
        results.append(CheckResult(key=f"llm_skip:{pid}", title=f"مدل {pid}", ok=True, critical=False,
                                   skipped=True, detail=f"غیرفعال: {why}"))

    # ---------------- image generation ----------------
    if settings.image_gen.enabled:
        results.append(CheckResult(key="imagegen", title="سرویس ساخت عکس", ok=True, critical=False,
                                   detail=f"فعال با مدل {settings.image_gen.model}"))
    else:
        results.append(CheckResult(key="imagegen", title="سرویس ساخت عکس", ok=True, critical=False, skipped=True,
                                   detail=f"غیرفعال ({settings.image_gen.disabled_reason or 'کلید تنظیم نشده'})؛ خبر بی‌عکس بدون عکس می‌رود"))

    # ---------------- feeds ----------------
    own_client = False
    if client is None:
        client = httpx.AsyncClient(
            timeout=settings.request_timeout_seconds,
            headers={"User-Agent": settings.user_agent},
            follow_redirects=True,
        )
        own_client = True
    try:
        enabled_sources = [s for s in settings.sources if s.enabled]
        disabled_sources = [s for s in settings.sources if not s.enabled]
        sem = asyncio.Semaphore(6)

        async def probe_feed(src):
            async with sem:
                try:
                    items, entries = await fetch_feed(
                        client, src, timeout=settings.request_timeout_seconds,
                        max_summary_chars=settings.max_summary_chars,
                    )
                    return src, True, f"{len(items)} خبر قابل‌استفاده از {entries} ورودی"
                except FeedError as exc:
                    return src, False, str(exc)
                except Exception as exc:  # noqa: BLE001
                    return src, False, f"{type(exc).__name__}: {str(exc)[:120]}"

        feed_results = await asyncio.gather(*(probe_feed(s) for s in enabled_sources)) if enabled_sources else []
        for src, ok, detail in feed_results:
            results.append(CheckResult(key=f"feed:{src.id}", title=f"فید {src.name}", ok=ok, critical=False,
                                       detail=detail))
        for src in disabled_sources:
            results.append(CheckResult(key=f"feed:{src.id}", title=f"فید {src.name}", ok=True, critical=False,
                                       skipped=True, detail="در config.yaml غیرفعال است"))
    finally:
        if own_client:
            await client.aclose()
        if own_bot and bot is not None:
            try:
                await bot.session.close()
            except Exception:  # noqa: BLE001
                pass
        if own_db is not None:
            own_db.close()

    return results


def exit_code(results: list[CheckResult]) -> int:
    return 0 if all(r.ok for r in results if r.critical) else 1


async def _cli() -> int:
    parser = argparse.ArgumentParser(description="Health check for telegram-ai-news-bot")
    parser.add_argument("--base-dir", default=None, help="project directory (default: auto)")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--env", default=None, help="path to .env")
    args = parser.parse_args()
    settings = load_settings(base_dir=args.base_dir, env_file=args.env, config_file=args.config)
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    results = await run_doctor(settings)
    print(format_report(results))
    return exit_code(results)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    raise SystemExit(asyncio.run(_cli()))
