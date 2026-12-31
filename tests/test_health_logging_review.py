from __future__ import annotations

import dataclasses
import logging

from app.config import SourceConfig
from app.health import build_daily_health_text
from app.logging_setup import REDACTED, RedactingFormatter, setup_logging
from app.review import parse_callback, retry_keyboard, review_keyboard
from app.timeutil import now_ts


def _log_text(record: logging.LogRecord, secrets: tuple[str, ...]) -> str:
    formatter = RedactingFormatter("%(levelname)s | %(name)s | %(message)s", secrets=secrets)
    return formatter.format(record)


def test_redacting_formatter_replaces_all_secret_values():
    secrets = ("123456:TEST-SECRET-TOKEN", "sk-test-secret-key-123456", "short")
    record = logging.LogRecord(
        "app.test", logging.ERROR, __file__, 1,
        "request failed with token=123456:TEST-SECRET-TOKEN and key sk-test-secret-key-123456",
        (), None,
    )
    out = _log_text(record, secrets)
    assert "TEST-SECRET-TOKEN" not in out
    assert "sk-test-secret-key-123456" not in out
    assert out.count(REDACTED) == 2

    record2 = logging.LogRecord("app.test", logging.INFO, __file__, 1, "token is %s", ("123456:TEST-SECRET-TOKEN",), None)
    out2 = _log_text(record2, secrets)
    assert "TEST-SECRET-TOKEN" not in out2 and REDACTED in out2


def test_setup_logging_writes_rotating_log_without_secrets(settings):
    root = logging.getLogger()
    old_handlers = list(root.handlers)
    old_level = root.level
    try:
        setup_logging(settings)
        logging.getLogger("app.test").error("leaked %s and %s", settings.bot_token, "sk-test-secret-key-123456")
        for handler in root.handlers:
            handler.flush()
        log_file = settings.log_dir / "bot.log"
        assert log_file.exists()
        content = log_file.read_text(encoding="utf-8")
        assert "leaked" in content and REDACTED in content
        assert settings.bot_token not in content
        assert "sk-test-secret-key-123456" not in content
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:  # noqa: BLE001
                pass
        for handler in old_handlers:
            root.addHandler(handler)
        root.setLevel(old_level)


def test_daily_health_message_reports_state_and_stale_collection(repo, settings):
    now = now_ts()
    src = SourceConfig(id="techcrunch", name="TechCrunch", url="https://tc.test/feed", weight=0.9)
    s = dataclasses.replace(settings, sources=(src,))
    repo.sync_sources(s.sources, now=now)

    text = build_daily_health_text(s, repo)
    assert "گزارش سلامت روزانه" in text
    assert "▶️ فعال" in text
    assert "هنوز جمع‌آوری‌ای انجام نشده" in text
    assert "منابع مشکل‌دار: TechCrunch" in text

    repo.set_paused(True)
    repo.record_source_success("techcrunch", 10, now=now)
    repo.set_setting("last_collection_at", str(now - 7200))
    text2 = build_daily_health_text(s, repo)
    assert "⏸ متوقف" in text2
    assert "منابع سالم: 1/1" in text2
    assert "قدیمی‌تر از حد انتظار" in text2
    assert "منابع مشکل‌دار" not in text2


def test_review_keyboards_and_callback_data_roundtrip():
    kb = review_keyboard(42, 3)
    callbacks = [btn.callback_data for row in kb.inline_keyboard for btn in row]
    assert callbacks == [
        "rv:approve:42:3", "rv:reject:42:3", "rv:edit:42:3", "rv:rewrite:42:3", "rv:cancel:42:3",
    ]
    labels = [btn.text for row in kb.inline_keyboard for btn in row]
    assert any("تأیید" in x for x in labels) and any("رد" in x for x in labels)
    assert any("ویرایش متن" in x for x in labels) and any("بازنویسی دوباره" in x for x in labels)
    assert any("انصراف" in x for x in labels)

    for data, expected in [("rv:approve:42:3", ("approve", 42, 3)), ("rv:rewrite:7:12", ("rewrite", 7, 12))]:
        assert parse_callback(data) == expected
    for bad in (None, "", "rv:", "xx:approve:1:1", "rv:approve:1", "rv:approve:a:1", "rv:approve:1:2:3",
                "rv:hack:1:1"):
        assert parse_callback(bad) is None

    retry_kb = retry_keyboard(9, 2)
    retry_cb = [btn.callback_data for row in retry_kb.inline_keyboard for btn in row]
    assert retry_cb == ["rv:retry:9:2", "rv:cancel:9:2"]
