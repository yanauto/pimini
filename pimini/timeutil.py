from __future__ import annotations

from datetime import datetime, timedelta, timezone

CST = timezone(timedelta(hours=8), name="Asia/Shanghai")


def now_cst() -> datetime:
    return datetime.now(CST)


def iso_cst(dt: datetime | None = None) -> str:
    target = dt.astimezone(CST) if dt is not None else now_cst()
    return target.isoformat(timespec="seconds")


def ts_ms(dt: datetime | None = None) -> int:
    target = dt if dt is not None else now_cst()
    return int(target.timestamp() * 1000)


def add_days_iso_cst(days: int, base: datetime | None = None) -> str:
    start = base.astimezone(CST) if base is not None else now_cst()
    return (start + timedelta(days=days)).isoformat(timespec="seconds")
