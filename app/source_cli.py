"""CLI/OpenCode interface for managing the news-source catalog.

The canonical list lives in ``config.yaml``. Every write goes through
:class:`app.source_manager.SourceManager` (atomic write + validation + live DB
mirror). Adding a URL never enables it automatically; enabling requires a
successful fetch test and an explicit admin action.

Examples::

    python -m app.source_cli list --status active --json
    python -m app.source_cli verify https://example.com/feed.xml
    python -m app.source_cli preview https://example.com/blog/rss.xml
    python -m app.source_cli add https://example.com/feed.xml --save-disabled
    python -m app.source_cli test techcrunch_ai
    python -m app.source_cli enable techcrunch_ai
    python -m app.source_cli disable techcrunch_ai
    python -m app.source_cli remove techcrunch_ai
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from .config import (
    CATEGORY_LABELS_FA,
    FETCH_METHOD_LABELS_FA,
    SOURCE_CATEGORIES,
    SOURCE_TYPE_LABELS_FA,
    SOURCE_TYPES,
    ConfigError,
    SourceConfig,
    load_settings,
)
from .db import Database
from .redaction import redact_url, sanitize_text
from .repository import Repository
from .source_manager import SourceManager, SourceValidationError, normalize_entry
from .timeutil import format_local

_READ_ONLY_COMMANDS = {"list", "health", "verify", "detect", "preview", "propose"}


def _safe_output(data: Any, secrets: tuple[str, ...] = ()) -> Any:
    if isinstance(data, dict):
        out: dict[str, Any] = {}
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                out[key] = _safe_output(value, secrets)
            elif key in ("url", "final_url", "feed_url") and isinstance(value, str):
                out[key] = redact_url(value)
            elif key in ("error", "last_error", "detail") and isinstance(value, str):
                out[key] = sanitize_text(value, secrets)
            else:
                out[key] = value
        return out
    if isinstance(data, list):
        return [_safe_output(item, secrets) for item in data]
    return data


def _print(data: Any, *, as_json: bool, secrets: tuple[str, ...] = ()) -> None:
    data = _safe_output(data, secrets)
    if as_json:
        print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
        return
    if isinstance(data, str):
        print(data)
    elif isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                print(f"{key}: {json.dumps(value, ensure_ascii=False, default=str)}")
            else:
                print(f"{key}: {value}")
    elif isinstance(data, list):
        for row in data:
            if isinstance(row, dict):
                enabled = "ON " if row.get("effectively_enabled", row.get("enabled")) else "off"
                print(
                    f"{row.get('id', ''):<28} {enabled} "
                    f"{str(row.get('fetch_method', '')):<16} "
                    f"{str(row.get('category', '')):<12} "
                    f"{str(row.get('source_type', '')):<10} "
                    f"w={row.get('weight', '')} p={row.get('editorial_priority', '')} "
                    f"{redact_url(str(row.get('url', '')))}"
                )
                if row.get("last_error"):
                    print(f"    ! {sanitize_text(row['last_error'], secrets)[:160]}")
            else:
                print(row)
    else:
        print(data)


def _manager(args: argparse.Namespace, *, readonly: bool | None = None) -> SourceManager:
    base_dir = args.base_dir
    if base_dir is None and args.config:
        # Relative paths inside an alternate config (db_path, log_dir, prompts)
        # should resolve next to that config, never against the live project.
        base_dir = str(Path(args.config).expanduser().resolve().parent)
    settings = load_settings(
        base_dir=base_dir, env_file=args.env, config_file=args.config
    )
    if readonly is None:
        readonly = getattr(args, "command", "") in _READ_ONLY_COMMANDS
    db: Database | None = None
    repo: Repository | None = None
    if readonly:
        # True read-only path: never create/migrate/sync the DB and never touch
        # config except reading it. Works on older (v2) schema databases too.
        db_path = Path(settings.db_path)
        if str(settings.db_path) != ":memory:" and db_path.exists():
            try:
                db = Database(settings.db_path, readonly=True)
                repo = Repository(db, secrets=settings.secrets())
            except Exception:  # noqa: BLE001 - list/health still work from config alone
                db = None
                repo = None
        manager = SourceManager.from_settings(settings, repo=repo)
    else:
        db = Database(settings.db_path)
        repo = Repository(db, secrets=settings.secrets())
        repo.sync_sources(settings.sources)
        manager = SourceManager.from_settings(settings, repo=repo)
    # Keep db handle alive for the lifetime of the CLI command.
    manager._cli_db = db  # type: ignore[attr-defined]
    return manager


def _close_manager(manager: SourceManager) -> None:
    db = getattr(manager, "_cli_db", None)
    if db is not None:
        try:
            db.close()
        except Exception:  # noqa: BLE001
            pass


def _probe_dict(probe: Any) -> dict[str, Any]:
    return dataclasses.asdict(probe)


def _entry_from_preview(
    proposal: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    entry = dict(proposal)
    mapping = {
        "id": "id",
        "name": "name",
        "category": "category",
        "source_type": "source_type",
        "weight": "weight",
        "editorial_priority": "editorial_priority",
        "fetch_method": "fetch_method",
        "interval_minutes": "interval_minutes",
        "timeout_seconds": "timeout_seconds",
        "platform": "platform",
        "notes": "notes",
    }
    for attr, key in mapping.items():
        value = getattr(args, attr, None)
        if value is not None:
            entry[key] = value
    if getattr(args, "topics", None):
        entry["topics"] = [t.strip() for t in args.topics.split(",") if t.strip()]
    if getattr(args, "include_keywords", None):
        entry["include_keywords"] = [
            t.strip() for t in args.include_keywords.split(",") if t.strip()
        ]
    if getattr(args, "exclude_keywords", None):
        entry["exclude_keywords"] = [
            t.strip() for t in args.exclude_keywords.split(",") if t.strip()
        ]
    if getattr(args, "options_json", None):
        try:
            entry["options"] = json.loads(args.options_json)
        except ValueError as exc:
            raise SourceValidationError("--options-json باید JSON معتبر باشد") from exc
    return entry


def _add_common_args(parser: argparse.ArgumentParser, *, suppress_defaults: bool = False) -> None:
    """Global flags accepted both before and after the subcommand."""
    default = argparse.SUPPRESS if suppress_defaults else None
    parser.add_argument("--config", default=default, help="مسیر config.yaml")
    parser.add_argument("--base-dir", default=default, help="پوشهٔ پروژه")
    parser.add_argument("--env", default=default, help="مسیر .env")
    parser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help="خروجی JSON",
    )


def _add_parser(parser: argparse.ArgumentParser) -> None:
    _add_common_args(parser)

    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="فهرست منابع")
    p_list.add_argument("--status", choices=("all", "active", "inactive", "problem"), default="all")
    p_list.add_argument("--category", choices=SOURCE_CATEGORIES, default=None)
    p_list.add_argument("--type", dest="source_type", choices=SOURCE_TYPES, default=None)
    p_list.add_argument("--search", default="")

    sub.add_parser("health", help="خلاصهٔ سلامت منابع")

    for name, help_text in (
        ("verify", "بررسی امنیتی، تشخیص نوع و تست دریافت یک URL"),
        ("detect", "تشخیص نوع محتوا/روش دریافت یک URL"),
        ("preview", "پیشنهاد مشخصات + پیش‌نمایش منبع جدید (بدون ذخیره)"),
        ("propose", "پیشنهاد مشخصات منبع از روی URL (بدون ذخیره)"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("url")

    p_add = sub.add_parser("add", help="افزودن منبع جدید با بررسی امنیتی/تشخیص/تست دریافت")
    p_add.add_argument("url")
    p_add.add_argument("--id", default=None)
    p_add.add_argument("--name", default=None)
    p_add.add_argument("--category", choices=SOURCE_CATEGORIES, default=None)
    p_add.add_argument("--source-type", dest="source_type", choices=SOURCE_TYPES, default=None)
    p_add.add_argument("--weight", type=float, default=None, help="اعتماد ۰ تا ۱")
    p_add.add_argument("--priority", dest="editorial_priority", type=int, default=None, help="اولویت ۱ تا ۵")
    p_add.add_argument("--method", dest="fetch_method", default=None)
    p_add.add_argument("--interval", dest="interval_minutes", type=int, default=None)
    p_add.add_argument("--timeout", dest="timeout_seconds", type=float, default=None)
    p_add.add_argument("--platform", default=None)
    p_add.add_argument("--topics", default=None)
    p_add.add_argument("--include-keywords", default=None)
    p_add.add_argument("--exclude-keywords", default=None)
    p_add.add_argument("--options-json", default=None)
    p_add.add_argument("--notes", default=None)
    mode = p_add.add_mutually_exclusive_group()
    mode.add_argument(
        "--save-disabled", action="store_true", help="ذخیره به‌صورت غیرفعال (پیش‌فرض)"
    )
    mode.add_argument(
        "--enable",
        action="store_true",
        help="تأیید ادمین برای ذخیره و فعال‌سازی؛ فقط با تست موفق دریافت",
    )

    for name in ("test", "fetch-test"):
        p = sub.add_parser(name, help="تست دریافت یک منبع ذخیره‌شده با شناسه")
        p.add_argument("source_id")

    p_enable = sub.add_parser("enable", help="تست دریافت و فعال‌سازی منبع")
    p_enable.add_argument("source_id")

    p_disable = sub.add_parser("disable", help="غیرفعال‌سازی منبع")
    p_disable.add_argument("source_id")

    p_remove = sub.add_parser("remove", help="حذف منبع از config (تاریخچه در DB می‌ماند)")
    p_remove.add_argument("source_id")

    p_update = sub.add_parser("update", help="ویرایش مشخصات منبع")
    p_update.add_argument("source_id")
    p_update.add_argument("--name", default=None)
    p_update.add_argument("--url", default=None)
    p_update.add_argument("--category", choices=SOURCE_CATEGORIES, default=None)
    p_update.add_argument("--source-type", dest="source_type", choices=SOURCE_TYPES, default=None)
    p_update.add_argument("--weight", type=float, default=None)
    p_update.add_argument("--priority", dest="editorial_priority", type=int, default=None)
    p_update.add_argument("--method", dest="fetch_method", default=None)
    p_update.add_argument("--interval", dest="interval_minutes", type=int, default=None)
    p_update.add_argument("--timeout", dest="timeout_seconds", type=float, default=None)
    p_update.add_argument("--platform", default=None)
    p_update.add_argument("--notes", default=None)
    p_update.add_argument("--enable", action="store_true", help="پس از ویرایش، تست و فعال‌سازی")

    # Allow global flags (e.g. --json / --config / --base-dir) after the subcommand too.
    for subparser in sub.choices.values():
        _add_common_args(subparser, suppress_defaults=True)


async def _run(args: argparse.Namespace) -> int:
    manager = _manager(args)
    secrets = manager.settings.secrets()
    as_json = bool(getattr(args, "json", False))
    command = args.command
    try:
        if command == "list":
            rows = manager.list_sources(
                status_filter=args.status,
                search=args.search,
                category=args.category,
                source_type=args.source_type,
            )
            if as_json:
                _print(rows, as_json=True, secrets=secrets)
            else:
                _print(
                    " | ".join(f"{k}: {v}" for k, v in manager.health_summary().items()),
                    as_json=False, secrets=secrets,
                )
                _print(rows, as_json=False, secrets=secrets)
            return 0

        if command == "health":
            rows = manager.list_sources()
            data = {
                "summary": manager.health_summary(),
                "sources": [
                    {
                        "id": r["id"],
                        "enabled": r["effectively_enabled"],
                        "failing": r["failing"],
                        "last_ok_at": r["last_ok_at"],
                        "last_error_at": r["last_error_at"],
                        "last_error": r["last_error"],
                        "consecutive_failures": r["consecutive_failures"],
                    }
                    for r in rows
                ],
            }
            _print(data if as_json else data["summary"], as_json=as_json, secrets=secrets)
            if not as_json:
                for row in rows:
                    if row["failing"] or row["last_error"]:
                        when = (
                            format_local(int(row["last_error_at"]), manager.settings.timezone)
                            if row.get("last_error_at") else "—"
                        )
                        print(f"! {row['id']} ({when}): {sanitize_text(row['last_error'], secrets)}")
            return 0

        if command in ("verify", "detect", "preview", "propose"):
            url = args.url.strip()
            if command in ("verify", "detect"):
                probe = await manager.verify_url(url)
                if command == "detect":
                    data = {
                        "url": probe.url,
                        "ok": probe.ok,
                        "stage": probe.stage,
                        "fetch_method": probe.fetch_method,
                        "adapter_supported": probe.adapter_supported,
                        "items_count": probe.items_count,
                        "error": probe.error,
                    }
                else:
                    data = _probe_dict(probe)
                if as_json:
                    _print(data, as_json=True, secrets=secrets)
                else:
                    print(f"ok={probe.ok} stage={probe.stage} status={probe.status_code} method={probe.fetch_method or '—'} items={probe.items_count}")
                    if probe.feed_title:
                        print(f"title: {probe.feed_title}")
                    if probe.error:
                        print(f"error: {sanitize_text(probe.error, secrets)}")
                    for sample in probe.sample_items[:5]:
                        print(f" - {sample.get('title', '')[:90]} | {redact_url(str(sample.get('url', '')))}")
                return 0 if probe.ok and probe.stage != "security" else 1
            preview = await manager.preview_add(url)
            if command == "propose":
                data = {
                    "probe": preview["probe"],
                    "proposal": preview["proposal"],
                    "error": preview.get("error", ""),
                    "blocked": preview.get("blocked", False),
                    "duplicate_of": preview.get("duplicate_of"),
                }
                _print(data, as_json=True if as_json else True, secrets=secrets)
                return 0 if preview.get("proposal") and not preview.get("blocked") else 1
            if as_json:
                _print(preview, as_json=True, secrets=secrets)
            else:
                if preview.get("blocked"):
                    print(f"BLOCKED: {sanitize_text(preview.get('error'), secrets)}")
                elif preview.get("duplicate_of"):
                    print(f"DUPLICATE of {preview['duplicate_of']}: {sanitize_text(preview.get('error'), secrets)}")
                else:
                    probe = preview["probe"]
                    proposal = preview["proposal"] or {}
                    fetch_test = preview.get("fetch_test") or {}
                    fetch_ok = fetch_test.get("ok", probe.get("ok"))
                    print(f"fetch_test={'ok' if fetch_ok else 'failed'} method={probe.get('fetch_method')} items={probe.get('items_count')} can_enable={preview.get('can_enable')}")
                    if preview.get("error"):
                        print(f"notice: {sanitize_text(preview['error'], secrets)}")
                    for key in (
                        "id", "name", "url", "category", "source_type", "weight",
                        "editorial_priority", "fetch_method", "interval_minutes", "options",
                    ):
                        value = proposal.get(key)
                        if key == "url" and isinstance(value, str):
                            value = redact_url(value)
                        print(f"{key}: {value}")
                    print("(هنوز ذخیره نشده است؛ برای ذخیره از add استفاده کنید)")
            if preview.get("blocked"):
                return 1
            if preview.get("duplicate_of"):
                return 2
            return 0

        if command == "add":
            url = args.url.strip()
            preview = await manager.preview_add(url)
            if preview.get("blocked") or preview.get("duplicate_of"):
                _print(
                    {
                        "ok": False,
                        "error": preview.get("error", "blocked"),
                        "blocked": bool(preview.get("blocked")),
                        "duplicate_of": preview.get("duplicate_of"),
                    },
                    as_json=True if as_json else True, secrets=secrets,
                )
                return 2
            entry = _entry_from_preview(preview["proposal"], args)
            if args.enable:
                candidate = manager.build_candidate(entry)
                if not candidate.method_supported():
                    raise SourceValidationError(
                        f"روش دریافت «{candidate.fetch_method}» پیاده‌سازی نشده و فعال‌سازی ممکن نیست"
                    )
                test = await manager.fetch_test(candidate)
                if not test.get("ok"):
                    raise SourceValidationError(
                        "تست دریافت ناموفق بود؛ منبع فعال نشد: " + str(test.get("error") or "")
                    )
                result = manager.add_source(entry, enable=True, tested_ok=True)
            else:
                result = manager.add_source(entry, enable=False, tested_ok=False)
            data = {
                "ok": True,
                "saved": True,
                "enabled": result.effectively_enabled(),
                "source": {
                    "id": result.id, "name": result.name, "url": result.url,
                    "category": result.category, "source_type": result.source_type,
                    "weight": result.weight, "editorial_priority": result.editorial_priority,
                    "fetch_method": result.fetch_method,
                    "interval_minutes": result.interval_minutes,
                    "enabled": result.effectively_enabled(),
                },
            }
            if as_json:
                _print(data, as_json=True, secrets=secrets)
            else:
                print(f"added id={result.id} enabled={result.effectively_enabled()} method={result.fetch_method}")
                if not result.effectively_enabled():
                    print("منبع غیرفعال ذخیره شد؛ برای فعال‌سازی ابتدا test و سپس enable را اجرا کنید.")
            return 0

        if command in ("test", "fetch-test"):
            result = await manager.test_source(args.source_id)
            _print(result, as_json=True if as_json else False, secrets=secrets)
            return 0 if result.get("ok") else 1

        if command == "enable":
            source = manager.get(args.source_id)
            if source is None:
                raise SourceValidationError(f"منبع «{args.source_id}» پیدا نشد")
            if not source.method_supported():
                raise SourceValidationError(
                    source.disabled_reason or f"روش دریافت «{source.fetch_method}» پشتیبانی نمی‌شود"
                )
            test = await manager.fetch_test(source)
            if not test.get("ok"):
                raise SourceValidationError(
                    "تست دریافت ناموفق بود؛ منبع فعال نشد: " + str(test.get("error") or "")
                )
            result = manager.set_enabled(source.id, True, tested_ok=True)
            _print({
                "ok": True, "id": result.id, "enabled": result.effectively_enabled(),
                "test": {"items": test.get("items"), "latest_at": test.get("latest_at")},
            }, as_json=True if as_json else False, secrets=secrets)
            return 0

        if command == "disable":
            result = manager.set_enabled(args.source_id, False)
            _print({"ok": True, "id": result.id, "enabled": result.effectively_enabled()}, as_json=True if as_json else False, secrets=secrets)
            return 0

        if command == "remove":
            removed = manager.remove_source(args.source_id)
            _print(
                {"ok": removed, "id": args.source_id, "history_preserved": removed},
                as_json=True if as_json else False, secrets=secrets,
            )
            return 0 if removed else 1

        if command == "update":
            fields: dict[str, Any] = {}
            for attr in (
                "name", "url", "category", "source_type", "weight", "editorial_priority",
                "fetch_method", "interval_minutes", "timeout_seconds", "platform", "notes",
            ):
                value = getattr(args, attr, None)
                if value is not None:
                    fields[attr] = value
            if fields.get("url") is not None:
                fields["url"] = await manager.validate_url_security(str(fields["url"]))
            if args.enable:
                merged = {**fields}
                current = manager.get(args.source_id)
                if current is None:
                    raise SourceValidationError(f"منبع «{args.source_id}» پیدا نشد")
                from .source_manager import entry_from_source
                entry = entry_from_source(current)
                entry.update(merged)
                test = await manager.fetch_test(manager.build_candidate(entry))
                if not test.get("ok"):
                    raise SourceValidationError(
                        "تست دریافت ناموفق بود: " + str(test.get("error") or "")
                    )
                result = manager.update_source(
                    args.source_id, enable=True, tested_ok=True, **fields
                )
            else:
                result = manager.update_source(args.source_id, **fields)
            _print({
                "ok": True, "id": result.id, "enabled": result.effectively_enabled(),
                "category": result.category, "source_type": result.source_type,
                "weight": result.weight, "editorial_priority": result.editorial_priority,
                "fetch_method": result.fetch_method,
            }, as_json=True if as_json else False, secrets=secrets)
            return 0

        raise SourceValidationError(f"دستور ناشناخته: {command}")
    finally:
        _close_manager(manager)


def _configured_secrets(args: argparse.Namespace) -> tuple[str, ...]:
    """Best-effort read of configured secret values for error redaction (no DB access)."""
    try:
        base_dir = args.base_dir
        if base_dir is None and getattr(args, "config", None):
            base_dir = str(Path(args.config).expanduser().resolve().parent)
        s = load_settings(
            base_dir=base_dir,
            env_file=getattr(args, "env", None),
            config_file=getattr(args, "config", None),
        )
        return s.secrets()
    except Exception:  # noqa: BLE001 - redaction fallback still masks URLs/tokens
        return ()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="مدیریت منابع خبری (config.yaml + همگام‌سازی سلامت در SQLite)"
    )
    _add_parser(parser)
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except (SourceValidationError, ConfigError) as exc:
        message = sanitize_text(str(exc), _configured_secrets(args))
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": message}, ensure_ascii=False))
        else:
            print(f"ERROR: {message}", file=sys.stderr)
        return 2
    except (sqlite3.Error, OSError) as exc:
        message = sanitize_text(f"{type(exc).__name__}: {exc}", _configured_secrets(args))
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": message}, ensure_ascii=False))
        else:
            print(f"ERROR: {message}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
