"""Turn vendor JSON into one long-form table.

EODHD nests statements under Financials.<Statement>.yearly.<date>.<field>.
FMP returns a flat list of period records. Both collapse to one row per fact.
"""
from __future__ import annotations

from typing import Any

import polars as pl

from investunity.parse import to_date, to_float

LONG_SCHEMA: dict[str, Any] = {
    "ticker": pl.Utf8,
    "vendor": pl.Utf8,
    "period_level": pl.Utf8,
    "fiscal_year": pl.Int32,
    "report_end_date": pl.Utf8,
    "field": pl.Utf8,
    "value": pl.Float64,
}

# Keys that describe the period rather than report a fact.
_METADATA_KEYS = {
    "date", "symbol", "period", "fiscalYear", "calendarYear", "cik",
    "link", "finalLink", "reportedCurrency", "currency", "currency_symbol",
    "acceptedDate", "filingDate", "filing_date", "reportDate", "endDate",
}

_EODHD_STATEMENTS = ("Income_Statement", "Balance_Sheet", "Cash_Flow")
_PERIOD_KEYS = {"yearly": "annual", "quarterly": "quarterly"}


def _empty() -> pl.DataFrame:
    return pl.DataFrame(schema=LONG_SCHEMA)


def _rows_to_frame(rows: list[dict]) -> pl.DataFrame:
    if not rows:
        return _empty()
    return pl.DataFrame(rows, schema=LONG_SCHEMA)


def normalize_eodhd(payload: dict, ticker: str) -> pl.DataFrame:
    """Flatten an EODHD fundamentals payload into long form."""
    financials = (payload or {}).get("Financials") or {}
    rows: list[dict] = []
    for statement in _EODHD_STATEMENTS:
        block = financials.get(statement) or {}
        for period_key, period_level in _PERIOD_KEYS.items():
            periods = block.get(period_key) or {}
            for raw_date, record in periods.items():
                if not isinstance(record, dict):
                    continue
                end_date = to_date(record.get("date")) or to_date(raw_date)
                if end_date is None:
                    continue
                year = int(end_date[:4])
                for field, raw_value in record.items():
                    if field in _METADATA_KEYS:
                        continue
                    value = to_float(raw_value)
                    if value is None:
                        continue
                    rows.append({
                        "ticker": ticker,
                        "vendor": "eodhd",
                        "period_level": period_level,
                        "fiscal_year": year,
                        "report_end_date": end_date,
                        "field": field,
                        "value": value,
                    })
    return _rows_to_frame(rows)


def normalize_fmp(payload: list, ticker: str) -> pl.DataFrame:
    """Flatten one FMP statement response into long form."""
    rows: list[dict] = []
    for record in payload or []:
        if not isinstance(record, dict):
            continue
        end_date = to_date(record.get("date"))
        if end_date is None:
            continue
        period = str(record.get("period") or "FY").upper()
        period_level = "annual" if period == "FY" else "quarterly"
        year = int(record.get("fiscalYear") or end_date[:4])
        for field, raw_value in record.items():
            if field in _METADATA_KEYS:
                continue
            value = to_float(raw_value)
            if value is None:
                continue
            rows.append({
                "ticker": ticker,
                "vendor": "fmp",
                "period_level": period_level,
                "fiscal_year": year,
                "report_end_date": end_date,
                "field": field,
                "value": value,
            })
    return _rows_to_frame(rows)
