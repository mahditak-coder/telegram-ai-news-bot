"""Rotating local logs with secret redaction (tokens/keys never reach log files)."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from .config import Settings

REDACTED = "***REDACTED***"


class RedactingFormatter(logging.Formatter):
    """Formatter that replaces every known secret value in the final log line."""

    def __init__(self, fmt: str, datefmt: str | None = None, secrets: tuple[str, ...] = ()) -> None:
        super().__init__(fmt, datefmt)
        self._secrets = tuple(sorted((s for s in secrets if s), key=len, reverse=True))

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for secret in self._secrets:
            if secret in text:
                text = text.replace(secret, REDACTED)
        return text


def setup_logging(settings: Settings) -> None:
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    log_path = settings.log_dir / "bot.log"
    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    secrets = settings.secrets()

    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.log_level, logging.INFO))
    for handler in list(root.handlers):
        root.removeHandler(handler)

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=settings.log_max_bytes,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(RedactingFormatter(fmt, datefmt, secrets))
    root.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(RedactingFormatter(fmt, datefmt, secrets))
    root.addHandler(stream_handler)

    # Avoid noisy third-party logs that could include request details.
    for noisy in ("httpx", "httpcore", "openai", "aiogram.event", "apscheduler.executors.default"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.getLogger(__name__).info("logging initialised at %s", log_path)
