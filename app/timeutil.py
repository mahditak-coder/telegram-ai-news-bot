"""Time helpers: everything is stored as UTC epoch seconds."""

from __future__ import annotations

import time
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo


def now_ts() -> int:
    return int(time.time())


def start_of_day_ts(now: int, tz_name: str) -> int:
    """Epoch seconds of 00:00 local time for the day containing ``now``."""
    tz = ZoneInfo(tz_name)
    dt = datetime.fromtimestamp(now, tz=tz)
    local_midnight = datetime.combine(dt.date(), dtime.min, tzinfo=tz)
    return int(local_midnight.timestamp())


def format_local(ts: int | None, tz_name: str, fmt: str = "%Y-%m-%d %H:%M") -> str:
    if not ts:
        return "—"
    return datetime.fromtimestamp(int(ts), tz=ZoneInfo(tz_name)).strftime(fmt)


def format_age(ts: int | None, now: int | None = None) -> str:
    if not ts:
        return "—"
    delta = max(0, (now or now_ts()) - int(ts))
    if delta < 60:
        return f"{delta} ثانیه پیش"
    if delta < 3600:
        return f"{delta // 60} دقیقه پیش"
    if delta < 86400:
        return f"{delta // 3600} ساعت پیش"
    return f"{delta // 86400} روز پیش"
