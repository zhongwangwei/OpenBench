"""Time-resolution frequency ranks, kept import-light for the CLI checks."""

from __future__ import annotations

import re

_MAX_RANK = 10_000_000

_UNIT_MINUTES = {
    "min": 1,
    "mins": 1,
    "minute": 1,
    "minutes": 1,
    "h": 60,
    "hr": 60,
    "hour": 60,
    "d": 1_440,
    "day": 1_440,
    "m": 43_800,
    "mon": 43_800,
    "month": 43_800,
}

_PERIOD_RE = re.compile(r"^([1-9]\d*)(month|mon|m|day|d|hour|hr|h|min|mins|minute|minutes)$")


def _rank_from_minutes(minutes: int) -> int:
    return max(0, _MAX_RANK - minutes)


_TIM_RES_RANK = {
    "climatology-year": _rank_from_minutes(525_600),
    "climatology_year": _rank_from_minutes(525_600),
    "year": _rank_from_minutes(525_600),
    "yearly": _rank_from_minutes(525_600),
    "y": _rank_from_minutes(525_600),
    "climatology-month": _rank_from_minutes(43_800),
    "climatology_month": _rank_from_minutes(43_800),
    "month": _rank_from_minutes(43_800),
    "monthly": _rank_from_minutes(43_800),
    "m": _rank_from_minutes(43_800),
    "mon": _rank_from_minutes(43_800),
    "8day": _rank_from_minutes(11_520),
    "8daily": _rank_from_minutes(11_520),
    "week": _rank_from_minutes(10_080),
    "weekly": _rank_from_minutes(10_080),
    "w": _rank_from_minutes(10_080),
    "day": _rank_from_minutes(1_440),
    "daily": _rank_from_minutes(1_440),
    "d": _rank_from_minutes(1_440),
    "6hour": _rank_from_minutes(360),
    "6h": _rank_from_minutes(360),
    "6hourly": _rank_from_minutes(360),
    "3hour": _rank_from_minutes(180),
    "3h": _rank_from_minutes(180),
    "3hourly": _rank_from_minutes(180),
    "hour": _rank_from_minutes(60),
    "hourly": _rank_from_minutes(60),
    "h": _rank_from_minutes(60),
    "30min": _rank_from_minutes(30),
    "30mins": _rank_from_minutes(30),
    "30minute": _rank_from_minutes(30),
    "30minutes": _rank_from_minutes(30),
    "halfhour": _rank_from_minutes(30),
    "half-hour": _rank_from_minutes(30),
}


def _tim_res_rank(tim_res: str) -> int:
    """Return the monotonic frequency rank (higher = finer) for a time resolution string."""
    if not tim_res:
        return -1
    key = tim_res.lower().strip()
    rank = _TIM_RES_RANK.get(key)
    if rank is not None:
        return rank
    match = _PERIOD_RE.fullmatch(key)
    if match:
        count = int(match.group(1))
        unit_minutes = _UNIT_MINUTES[match.group(2)]
        return _rank_from_minutes(count * unit_minutes)
    return -1
