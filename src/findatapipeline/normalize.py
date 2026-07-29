"""Turn vendor JSON into one long-form table.

EODHD nests statements under Financials.<Statement>.yearly.<date>.<field>.
FMP returns a flat list of period records. Both collapse to one row per fact.
"""
from __future__ import annotations

import logging
from typing import Any

import polars as pl

from findatapipeline.parse import to_date, to_float

log = logging.getLogger(__name__)

LONG_SCHEMA: dict[str, Any] = {
    "ticker": pl.Utf8,
    "vendor": pl.Utf8,
    "period_level": pl.Utf8,
    "fiscal_year": pl.Int32,
    "fiscal_period": pl.Utf8,
    "report_end_date": pl.Utf8,
    "field": pl.Utf8,
    "value": pl.Float64,
}

# fiscal_period discriminates the four quarters of one fiscal_year.
#
# Without it, (ticker, period_level, fiscal_year) is not unique for quarterly
# data -- Q1..Q4 of one year share it and differ only by report_end_date,
# which the cross-vendor grain deliberately excludes. Everything downstream
# that groups on the grain would then keep one quarter and silently drop
# three. Annual rows all carry the single constant ANNUAL_PERIOD, so adding
# this column leaves annual behaviour exactly as it was.
ANNUAL_PERIOD = "FY"
QUARTER_PERIODS = ("Q1", "Q2", "Q3", "Q4")
VALID_PERIODS = frozenset((ANNUAL_PERIOD, *QUARTER_PERIODS))


def fiscal_period_for(period_level: str, report_end_date: str) -> str:
    """The fiscal_period label for one period, derived from its end date.

    Derived from the report end month for *both* vendors, never from a
    vendor-supplied period label -- for exactly the reason fiscal_year is
    (see the long comment in normalize_fmp). fiscal_period is half of the
    cross-vendor join key, so the two vendors must agree on it or the same
    real period never pairs up. FMP labels Apple's quarter ending
    2024-06-29 "Q3" because Apple's fiscal year starts in October; EODHD
    supplies no label at all. Deriving both from the month yields "Q2" on
    both sides: not what Apple calls that quarter, but consistent, which is
    what a join key has to be. The vendor-faithful label is still available
    on the record itself; it is just not what the grain is keyed on.

    Robust to the day-or-two end-date drift between vendors that the grain
    already tolerates, since only the month is consulted.
    """
    if period_level == "annual":
        return ANNUAL_PERIOD
    month = int(report_end_date[5:7])
    return QUARTER_PERIODS[(month - 1) // 3]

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


def _fact_count(record: dict) -> int:
    """How many facts a record would have contributed had it been usable.

    Drop counters are denominated in *facts*, not records: dropping one
    record for an unparseable date loses every field it carried, and
    reporting that as "1" would understate the loss by however wide the
    record was. Metadata keys never become facts, so they are not counted.
    """
    return sum(1 for key in record if key not in _METADATA_KEYS)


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
                    counters["bad_date"] += _fact_count(record)
                    continue
                # fiscal_year is derived from report_end_date only -- see the
                # longer explanation in normalize_fmp, which is where a
                # vendor-supplied year label was actually being used before.
                year = int(end_date[:4])
                period = fiscal_period_for(period_level, end_date)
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
                        "fiscal_period": period,
                        "report_end_date": end_date,
                        "field": field,
                        "value": value,
                    })

    # dropped_non_dict counts records rather than facts: a record that is not
    # a dict has no fields to count.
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
    counters = {"bad_date": 0, "non_dict": 0, "bad_value": 0, "bad_period": 0}

    for record in payload or []:
        if not isinstance(record, dict):
            counters["non_dict"] += 1
            continue
        end_date = _first_valid_date(record, _FMP_DATE_KEYS)
        if end_date is None:
            counters["bad_date"] += _fact_count(record)
            continue
        # FMP's "period" tells us the *level* (annual vs quarterly) directly.
        # Requesting quarterly data makes labels other than FY/Q1-Q4 reachable
        # -- "TTM" most notably, a trailing-twelve-month roll-up that is
        # neither an annual nor a quarterly period and would corrupt the grain
        # if it were forced into either. Anything unrecognised is skipped and
        # counted rather than guessed at.
        vendor_period = str(record.get("period") or ANNUAL_PERIOD).upper()
        if vendor_period not in VALID_PERIODS:
            counters["bad_period"] += _fact_count(record)
            log.debug(
                "normalize_fmp(%s): skipping %s record for %s -- period is "
                "neither %s nor one of %s",
                ticker, vendor_period, end_date, ANNUAL_PERIOD, list(QUARTER_PERIODS),
            )
            continue
        period_level = "annual" if vendor_period == ANNUAL_PERIOD else "quarterly"
        period = fiscal_period_for(period_level, end_date)
        # fiscal_year is derived from report_end_date for both vendors, never
        # from a vendor-supplied label (FMP's "fiscalYear", EODHD has no
        # equivalent). unify/reconcile join EODHD and FMP rows on
        # (ticker, period_level, fiscal_year, fiscal_period, internal_name),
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
                "fiscal_period": period,
                "report_end_date": end_date,
                "field": field,
                "value": value,
            })

    log.info(
        "normalize_fmp(%s): emitted=%d dropped_bad_date=%d dropped_non_dict=%d "
        "dropped_bad_value=%d dropped_bad_period=%d",
        ticker, len(rows), counters["bad_date"], counters["non_dict"],
        counters["bad_value"], counters["bad_period"],
    )
    return _rows_to_frame(rows)
