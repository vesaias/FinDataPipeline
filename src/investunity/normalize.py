"""Turn vendor JSON into one long-form table.

EODHD nests statements under Financials.<Statement>.yearly.<date>.<field>.
FMP returns a flat list of period records. Both collapse to one row per fact.
"""
from __future__ import annotations

import logging
from typing import Any

import polars as pl

from investunity.parse import to_date, to_float

log = logging.getLogger(__name__)

LONG_SCHEMA: dict[str, Any] = {
    "ticker": pl.Utf8,
    "vendor": pl.Utf8,
    "period_level": pl.Utf8,
    "fiscal_year": pl.Int32,
    "report_end_date": pl.Utf8,
    "field": pl.Utf8,
    "value": pl.Float64,
}

# Keys that describe the period rather than report a fact. This also
# includes every key tried as a date *source* (see _EODHD_DATE_KEYS and
# _FMP_DATE_KEYS below) so that a date fallback field never leaks through
# as a fact row in its own right.
_METADATA_KEYS = {
    "date", "symbol", "period", "fiscalYear", "calendarYear", "cik",
    "link", "finalLink", "reportedCurrency", "currency", "currency_symbol",
    "acceptedDate", "filingDate", "filing_date", "reportDate", "endDate",
    "fiscalDateEnding", "fillingDate",
}

_EODHD_STATEMENTS = ("Income_Statement", "Balance_Sheet", "Cash_Flow")
_PERIOD_KEYS = {"yearly": "annual", "quarterly": "quarterly"}

# Date keys are tried in order; the first one that parses wins.
_EODHD_DATE_KEYS = ("date", "endDate", "reportDate")
# "fillingDate" is FMP's own spelling of the field -- not a typo to fix.
_FMP_DATE_KEYS = ("date", "fiscalDateEnding", "fillingDate")


def _empty() -> pl.DataFrame:
    return pl.DataFrame(schema=LONG_SCHEMA)


def _rows_to_frame(rows: list[dict]) -> pl.DataFrame:
    if not rows:
        return _empty()
    return pl.DataFrame(rows, schema=LONG_SCHEMA)


def _first_valid_date(record: dict, keys: tuple[str, ...]) -> str | None:
    """Try each key in order, returning the first value that parses as a date."""
    for key in keys:
        parsed = to_date(record.get(key))
        if parsed is not None:
            return parsed
    return None


def normalize_eodhd(payload: dict, ticker: str) -> pl.DataFrame:
    """Flatten an EODHD fundamentals payload into long form."""
    financials = (payload or {}).get("Financials") or {}
    rows: list[dict] = []
    # (period_level, fiscal_year, report_end_date, field) -> statement that
    # already contributed this fact. Statements are walked in
    # _EODHD_STATEMENTS order (income statement, balance sheet, cash flow)
    # and the first statement to report a given field for a given period
    # wins -- e.g. Cash_Flow's opening "netIncome" reconciliation line never
    # overrides Income_Statement's netIncome for the same period.
    seen: dict[tuple, str] = {}
    counters = {"bad_date": 0, "non_dict": 0, "bad_value": 0, "collisions": 0}

    for statement in _EODHD_STATEMENTS:
        block = financials.get(statement) or {}
        for period_key, period_level in _PERIOD_KEYS.items():
            periods = block.get(period_key) or {}
            for raw_date, record in periods.items():
                if not isinstance(record, dict):
                    counters["non_dict"] += 1
                    continue
                end_date = _first_valid_date(record, _EODHD_DATE_KEYS) or to_date(raw_date)
                if end_date is None:
                    counters["bad_date"] += 1
                    continue
                # fiscal_year is derived from report_end_date only -- see the
                # longer explanation in normalize_fmp, which is where a
                # vendor-supplied year label was actually being used before.
                year = int(end_date[:4])
                for field, raw_value in record.items():
                    if field in _METADATA_KEYS:
                        continue
                    value = to_float(raw_value)
                    if value is None:
                        counters["bad_value"] += 1
                        continue
                    key = (period_level, year, end_date, field)
                    prior_statement = seen.get(key)
                    if prior_statement is not None:
                        counters["collisions"] += 1
                        log.debug(
                            "EODHD field collision for %r at %s/%s: keeping value "
                            "from %s, discarding duplicate from %s",
                            field, end_date, period_level, prior_statement, statement,
                        )
                        continue
                    seen[key] = statement
                    rows.append({
                        "ticker": ticker,
                        "vendor": "eodhd",
                        "period_level": period_level,
                        "fiscal_year": year,
                        "report_end_date": end_date,
                        "field": field,
                        "value": value,
                    })

    log.info(
        "normalize_eodhd(%s): emitted=%d dropped_bad_date=%d dropped_non_dict=%d "
        "dropped_bad_value=%d deduped_collisions=%d",
        ticker, len(rows), counters["bad_date"], counters["non_dict"],
        counters["bad_value"], counters["collisions"],
    )
    return _rows_to_frame(rows)


def normalize_fmp(payload: list, ticker: str) -> pl.DataFrame:
    """Flatten one FMP statement response into long form."""
    rows: list[dict] = []
    counters = {"bad_date": 0, "non_dict": 0, "bad_value": 0}

    for record in payload or []:
        if not isinstance(record, dict):
            counters["non_dict"] += 1
            continue
        end_date = _first_valid_date(record, _FMP_DATE_KEYS)
        if end_date is None:
            counters["bad_date"] += 1
            continue
        period = str(record.get("period") or "FY").upper()
        period_level = "annual" if period == "FY" else "quarterly"
        # fiscal_year is derived from report_end_date for both vendors, never
        # from a vendor-supplied label (FMP's "fiscalYear", EODHD has no
        # equivalent). A later task joins EODHD and FMP rows on
        # (ticker, period_level, fiscal_year, internal_name), deliberately
        # excluding report_end_date because the two vendors' end dates can
        # differ by a day or two. For a company with an off-calendar fiscal
        # year end, this date-derived label may not match what the vendor
        # itself calls the fiscal year -- but a consistent label is what the
        # cross-vendor join requires; a vendor-faithful-but-inconsistent one
        # would silently break it (same real period never pairs up).
        year = int(end_date[:4])
        for field, raw_value in record.items():
            if field in _METADATA_KEYS:
                continue
            value = to_float(raw_value)
            if value is None:
                counters["bad_value"] += 1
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

    log.info(
        "normalize_fmp(%s): emitted=%d dropped_bad_date=%d dropped_non_dict=%d dropped_bad_value=%d",
        ticker, len(rows), counters["bad_date"], counters["non_dict"], counters["bad_value"],
    )
    return _rows_to_frame(rows)
