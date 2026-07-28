import logging

import polars as pl
import pytest

from investunity.mapping import FieldMap, MappingRow
from investunity.tickers import TickerMap, TickerPair
from investunity.unify import harmonize, unify
from investunity.normalize import LONG_SCHEMA


@pytest.fixture
def field_map():
    return FieldMap([
        MappingRow("cfo", "totalCashFromOperatingActivities", "netCashProvidedByOperatingActivities"),
        MappingRow("revenue", "totalRevenue", "revenue"),
        MappingRow("equity", "", "totalEquity"),
    ])


@pytest.fixture
def ticker_map():
    return TickerMap([TickerPair("AAPL.US", "AAPL", "Apple Inc")])


def long_frame(rows):
    return pl.DataFrame(rows, schema=LONG_SCHEMA)


@pytest.fixture
def eodhd_long():
    return long_frame([
        {"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "totalRevenue", "value": 383285.0},
        {"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "unmappedThing", "value": 1.0},
    ])


@pytest.fixture
def fmp_long():
    return long_frame([
        {"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "revenue", "value": 383285.0},
        {"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "totalEquity", "value": 62146.0},
    ])


def test_harmonize_adds_internal_name(eodhd_long, field_map):
    out = harmonize(eodhd_long, field_map)
    assert "internal_name" in out.columns
    assert set(out["internal_name"].to_list()) == {"revenue"}


def test_harmonize_drops_unmapped_fields(eodhd_long, field_map):
    out = harmonize(eodhd_long, field_map)
    assert "unmappedThing" not in set(out["field"].to_list())


def test_harmonize_collapses_vendor_names(eodhd_long, fmp_long, field_map):
    a = harmonize(eodhd_long, field_map)
    b = harmonize(fmp_long, field_map)
    assert "revenue" in a["internal_name"].to_list()
    assert "revenue" in b["internal_name"].to_list()


def test_unify_produces_one_row_per_company_period(eodhd_long, fmp_long, field_map, ticker_map):
    wide, _ = unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 1
    assert wide["ticker"][0] == "AAPL.US"
    assert wide["fiscal_year"][0] == 2023


def test_unify_maps_fmp_ticker_to_eodhd_form(eodhd_long, fmp_long, field_map, ticker_map):
    wide, _ = unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide["ticker"].unique().to_list() == ["AAPL.US"]


def test_unify_fills_gaps_from_secondary_vendor(eodhd_long, fmp_long, field_map, ticker_map):
    # equity exists only at FMP -- it must survive into the unified table.
    wide, _ = unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide["equity"][0] == 62146.0


def test_vendor_priority_decides_the_winner(field_map, ticker_map):
    eod = long_frame([{"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "totalRevenue", "value": 100.0}])
    fmp = long_frame([{"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "revenue", "value": 200.0}])
    eod_first, _ = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    fmp_first, _ = unify(eod, fmp, field_map, ticker_map, ("fmp", "eodhd"))
    assert eod_first["revenue"][0] == 100.0
    assert fmp_first["revenue"][0] == 200.0


def test_provenance_records_the_source_vendor(eodhd_long, fmp_long, field_map, ticker_map):
    _, prov = unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    rev = prov.filter(pl.col("internal_name") == "revenue")
    assert rev["source_vendor"][0] == "eodhd"
    eq = prov.filter(pl.col("internal_name") == "equity")
    assert eq["source_vendor"][0] == "fmp"


def test_unify_handles_one_empty_vendor(eodhd_long, field_map, ticker_map):
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    wide, _ = unify(eodhd_long, empty, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 1
    assert wide["revenue"][0] == 383285.0


def test_unify_handles_both_empty(field_map, ticker_map):
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    wide, prov = unify(empty, empty, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 0
    assert prov.height == 0


# --- Finding 1: GRAIN must not include report_end_date ---------------------

def test_unify_merges_facts_with_differing_report_end_dates(field_map, ticker_map):
    # EODHD and FMP report the same fiscal period with end dates a day
    # apart -- this must still produce one merged company-period row, not
    # two rows each missing the other vendor's fields.
    eod = long_frame([{"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "totalRevenue", "value": 383285.0}])
    fmp = long_frame([{"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-29",
                       "field": "totalEquity", "value": 62146.0}])
    wide, _ = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 1
    assert wide["revenue"][0] == 383285.0
    assert wide["equity"][0] == 62146.0
    assert wide["report_end_date"][0] == "2023-09-30"


# --- Finding 2: a null value from the priority vendor must not win --------

def test_null_value_from_priority_vendor_does_not_beat_real_fallback(field_map, ticker_map):
    eod = long_frame([{"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "totalRevenue", "value": None}])
    fmp = long_frame([{"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "revenue", "value": 200.0}])
    wide, prov = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide["revenue"][0] == 200.0
    rev = prov.filter(pl.col("internal_name") == "revenue")
    assert rev["source_vendor"][0] == "fmp"


# --- Finding 3: an unmapped FMP ticker must be logged, not silent ---------

def test_unmapped_fmp_ticker_is_logged(field_map, ticker_map, caplog):
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    fmp = long_frame([{"ticker": "UNKNOWN", "vendor": "fmp", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "revenue", "value": 100.0}])
    with caplog.at_level(logging.INFO, logger="investunity.unify"):
        unify(empty, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    assert "UNKNOWN" in caplog.text


# --- Finding 4: an internal_name colliding with a grain column must fail --

def test_internal_name_colliding_with_grain_column_raises(ticker_map):
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    bad_map = FieldMap([MappingRow("ticker", "someEodField", "someFmpField")])
    with pytest.raises(ValueError, match="ticker"):
        unify(empty, empty, bad_map, ticker_map, ("eodhd", "fmp"))


# --- Finding 7: harmonize's empty-frame branch, exercised directly --------

def test_harmonize_handles_empty_frame(field_map, eodhd_long):
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    out_empty = harmonize(empty, field_map)
    out_nonempty = harmonize(eodhd_long, field_map)
    assert out_empty.height == 0
    assert out_empty.schema == out_nonempty.schema
