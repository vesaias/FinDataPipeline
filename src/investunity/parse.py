"""Value coercion for messy vendor JSON.

Ported from InvestProj/02_bronze_normalize.py. The guiding rule: return None
rather than guess. A wrong number is worse than a missing one.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
)


def to_date(s: Any) -> str | None:
    """Return an ISO date string, or None if it cannot be parsed.

    A bare year like "2021" returns None -- we never invent a month and day.
    """
    if s is None:
        return None
    if isinstance(s, dt.datetime):
        return s.date().isoformat()
    if isinstance(s, dt.date):
        return s.isoformat()
    if not isinstance(s, str):
        return None
    t = s.strip().replace("T00:00:00", "")
    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(t[:19], fmt).date().isoformat()
        except ValueError:
            continue
    return None


def to_float(x: Any) -> float | None:
    """Parse a number, tolerating both European and US thousand separators."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if not isinstance(x, str):
        return None
    t = x.strip()
    if not t:
        return None
    # Whichever separator appears last is the decimal point:
    # "1.234,56" is European (comma last), "1,234.56" is US (dot last).
    # The original InvestProj code tested `count(",") > 0 and count(".") == 0`,
    # which sent "1.234,56" down the US branch and returned 1.23456.
    if t.rfind(",") > t.rfind("."):
        t = t.replace(".", "").replace(",", ".")
    else:
        t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def to_int(x: Any) -> int | None:
    """Parse an integer via to_float, truncating toward zero."""
    f = to_float(x)
    return None if f is None else int(f)
