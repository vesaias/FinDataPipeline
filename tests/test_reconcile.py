import logging

import polars as pl
import pytest

from findatapipeline.mapping import FieldMap, MappingRow
from findatapipeline.normalize import LONG_SCHEMA, fiscal_period_for
from findatapipeline.reconcile import (
    KEY,
    RECONCILE_SCHEMA,
    reconcile,
    summarize_coverage,
    summarize_disagreements,
    summarize_fallback,
    summarize_screener_vendors,
)
from findatapipeline.tickers import TickerMap, TickerPair
from findatapipeline.unify import GRAIN, PROVENANCE_SCHEMA


@pytest.fixture
def field_map():
    return FieldMap([
        MappingRow("revenue", "totalRevenue", "revenue"),
        MappingRow("equity", "", "totalEquity"),
        MappingRow("cpltd", "shortLongTermDebt", ""),
    ])


@pytest.fixture
def ticker_map():
    return TickerMap([TickerPair("AAPL.US", "AAPL", "Apple Inc")])


def row(vendor, ticker, field, value, year=2023, period_level="annual", end_date=None):
    end_date = end_date or f"{year}-09-30"
    return {"ticker": ticker, "vendor": vendor, "period_level": period_level,
            "fiscal_year": year,
            "fiscal_period": fiscal_period_for(period_level, end_date),
            "report_end_date": end_date, "field": field, "value": value}


def frame(rows):
    return pl.DataFrame(rows, schema=LONG_SCHEMA)


def test_identical_values_agree(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 100.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 100.0)])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "agree"
    assert out["rel_diff"][0] == 0.0


def test_small_difference_within_tolerance_agrees(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 1000.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 1005.0)])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "agree"


def test_large_difference_disagrees(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 1000.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 2000.0)])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "disagree"
    # 1000 vs 2000: |1000-2000| / max(1000, 2000) = 1000 / 2000 = 0.5.
    # Relative difference is measured against the larger magnitude (see
    # module docstring / reconcile()'s rel_diff comment), which is also
    # what the zero-handling tests below require -- so 0.5, not 1.0, is
    # the value consistent with both the spec and the rest of this suite.
    assert out["rel_diff"][0] == pytest.approx(0.5)


def test_threshold_is_configurable(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 1000.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 1050.0)])
    tight = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    loose = reconcile(eod, fmp, field_map, ticker_map, 0.10)
    assert tight["status"][0] == "disagree"
    assert loose["status"][0] == "agree"


def test_eod_only_status(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "shortLongTermDebt", 50.0)])
    fmp = frame([])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "eod_only"
    assert out["fmp_value"][0] is None


def test_fmp_only_status(field_map, ticker_map):
    eod = frame([])
    fmp = frame([row("fmp", "AAPL", "totalEquity", 62.0)])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "fmp_only"
    assert out["eod_value"][0] is None


def test_rel_diff_null_when_only_one_vendor(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "shortLongTermDebt", 50.0)])
    out = reconcile(eod, frame([]), field_map, ticker_map, 0.01)
    assert out["rel_diff"][0] is None


def test_zero_versus_nonzero_does_not_divide_by_zero(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 0.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 100.0)])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "disagree"
    assert out["rel_diff"][0] is not None


def test_both_zero_agrees(field_map, ticker_map):
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 0.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 0.0)])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert out["status"][0] == "agree"


def test_empty_inputs_return_empty_frame(field_map, ticker_map):
    out = reconcile(frame([]), frame([]), field_map, ticker_map, 0.01)
    assert out.height == 0
    assert "status" in out.columns


def test_coverage_summary_counts_by_field_and_status(field_map, ticker_map):
    eod = frame([
        row("eodhd", "AAPL.US", "totalRevenue", 100.0),
        row("eodhd", "AAPL.US", "shortLongTermDebt", 50.0),
    ])
    fmp = frame([row("fmp", "AAPL", "revenue", 100.0)])
    cov = summarize_coverage(reconcile(eod, fmp, field_map, ticker_map, 0.01))
    assert "internal_name" in cov.columns
    assert "status" in cov.columns
    assert "n" in cov.columns
    assert cov["n"].sum() == 2


def test_disagreements_sorted_by_magnitude(field_map, ticker_map):
    eod = frame([
        row("eodhd", "AAPL.US", "totalRevenue", 1000.0),
        row("eodhd", "AAPL.US", "totalRevenue", 1000.0, year=2022),
    ])
    fmp = frame([
        row("fmp", "AAPL", "revenue", 1100.0),
        row("fmp", "AAPL", "revenue", 5000.0, year=2022),
    ])
    top = summarize_disagreements(reconcile(eod, fmp, field_map, ticker_map, 0.01), top_n=10)
    assert top.height == 2
    assert top["rel_diff"][0] >= top["rel_diff"][1]


def _prov_row(ticker, internal_name, source_vendor, value=1.0, year=2023):
    return {
        "ticker": ticker, "period_level": "annual", "fiscal_year": year,
        "fiscal_period": "FY", "internal_name": internal_name, "value": value,
        "source_vendor": source_vendor, "report_end_date": f"{year}-09-30",
    }


def test_summarize_fallback_counts_by_vendor_and_field():
    provenance = pl.DataFrame(
        [
            _prov_row("AAPL.US", "revenue", "eodhd"),
            _prov_row("AAPL.US", "equity", "fmp"),
            _prov_row("MSFT.US", "revenue", "eodhd"),
            _prov_row("MSFT.US", "equity", "eodhd"),
        ],
        schema=PROVENANCE_SCHEMA,
    )
    by_vendor, by_field = summarize_fallback(provenance)

    vendor_counts = dict(zip(by_vendor["source_vendor"].to_list(), by_vendor["n"].to_list()))
    assert vendor_counts == {"eodhd": 3, "fmp": 1}

    field_counts = {
        (r["internal_name"], r["source_vendor"]): r["n"] for r in by_field.to_dicts()
    }
    assert field_counts == {
        ("equity", "eodhd"): 1,
        ("equity", "fmp"): 1,
        ("revenue", "eodhd"): 2,
    }


# --- C2: quarters must reconcile separately, annual must be unchanged -----


def test_two_quarters_of_one_fiscal_year_reconcile_separately(field_map, ticker_map):
    # Both quarters end in calendar 2024 and share (ticker, period_level,
    # fiscal_year). Each must produce its own reconciliation row: collapsing
    # them reported one quarter's agreement as if it covered the year.
    eod = frame([
        row("eodhd", "AAPL.US", "totalRevenue", 90753.0,
            year=2024, period_level="quarterly", end_date="2024-03-30"),
        row("eodhd", "AAPL.US", "totalRevenue", 85777.0,
            year=2024, period_level="quarterly", end_date="2024-06-29"),
    ])
    fmp = frame([
        row("fmp", "AAPL", "revenue", 90753.0,
            year=2024, period_level="quarterly", end_date="2024-03-30"),
        # A disagreement in Q2 only -- it must not be hidden by Q1 agreeing.
        row("fmp", "AAPL", "revenue", 99999.0,
            year=2024, period_level="quarterly", end_date="2024-06-29"),
    ])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)

    assert out.height == 2
    assert out["fiscal_period"].to_list() == ["Q1", "Q2"]
    assert out["status"].to_list() == ["agree", "disagree"]
    assert out.select(KEY).n_unique() == out.height


def test_annual_reconciliation_is_unchanged_by_fiscal_period(field_map, ticker_map):
    eod = frame([
        row("eodhd", "AAPL.US", "totalRevenue", 1000.0, year=2023),
        row("eodhd", "AAPL.US", "totalRevenue", 900.0, year=2022),
    ])
    fmp = frame([
        row("fmp", "AAPL", "revenue", 1000.0, year=2023),
        row("fmp", "AAPL", "revenue", 2000.0, year=2022),
    ])
    out = reconcile(eod, fmp, field_map, ticker_map, 0.01)

    assert out["fiscal_period"].unique().to_list() == ["FY"]
    assert out.drop("fiscal_period").to_dicts() == [
        {"ticker": "AAPL.US", "period_level": "annual", "fiscal_year": 2022,
         "internal_name": "revenue", "eod_value": 900.0, "fmp_value": 2000.0,
         "status": "disagree", "rel_diff": 0.55},
        {"ticker": "AAPL.US", "period_level": "annual", "fiscal_year": 2023,
         "internal_name": "revenue", "eod_value": 1000.0, "fmp_value": 1000.0,
         "status": "agree", "rel_diff": 0.0},
    ]


def test_key_is_derived_from_the_unify_grain(field_map, ticker_map):
    # I6: reconcile must not restate the grain. If unify.GRAIN changes and
    # this module does not follow, the two stop describing the same period.
    assert KEY == GRAIN + ["internal_name"]
    for column in KEY:
        assert column in RECONCILE_SCHEMA


def test_summarize_fallback_empty_frame_returns_schema():
    empty = pl.DataFrame(schema=PROVENANCE_SCHEMA)
    by_vendor, by_field = summarize_fallback(empty)
    assert by_vendor.height == 0
    assert set(by_vendor.columns) == {"source_vendor", "n"}
    assert by_field.height == 0
    assert set(by_field.columns) == {"internal_name", "source_vendor", "n"}


# --- collision counter: a genuine grain collision must be logged, loudly --

def test_grain_collision_is_logged(field_map, ticker_map, caplog):
    # AMD's real FY2022 quarter end dates -- see unify.py's test of the
    # same case for why 2022-10-01 and 2022-12-31 both derive "Q4".
    # _side()'s group_by(KEY).agg(...first()) collapses them the same way
    # unify()'s does, so it needs the same warning.
    eod = frame([
        row("eodhd", "AMD.US", "totalRevenue", 1135.0, year=2022,
            period_level="quarterly", end_date="2022-04-02"),
        row("eodhd", "AMD.US", "totalRevenue", 1323.0, year=2022,
            period_level="quarterly", end_date="2022-07-02"),
        row("eodhd", "AMD.US", "totalRevenue", 1670.0, year=2022,
            period_level="quarterly", end_date="2022-10-01"),
        row("eodhd", "AMD.US", "totalRevenue", 1183.0, year=2022,
            period_level="quarterly", end_date="2022-12-31"),
    ])
    with caplog.at_level(logging.WARNING, logger="findatapipeline.reconcile"):
        out = reconcile(eod, frame([]), field_map, ticker_map, 0.01)

    # Not fixed here -- only made visible. Three quarters come out, not four.
    assert out.height == 3
    assert "AMD.US" in caplog.text
    assert "2022-10-01" in caplog.text
    assert "2022-12-31" in caplog.text
    assert caplog.records[0].levelname == "WARNING"


def test_no_collision_warning_for_calendar_aligned_quarters_reconcile(field_map, ticker_map, caplog):
    # Same regression guard as unify.py's version: an ordinary
    # calendar-aligned company must never trip this warning.
    eod = frame([
        row("eodhd", "AAPL.US", "totalRevenue", 1.0, year=2024,
            period_level="quarterly", end_date="2024-03-31"),
        row("eodhd", "AAPL.US", "totalRevenue", 2.0, year=2024,
            period_level="quarterly", end_date="2024-06-30"),
        row("eodhd", "AAPL.US", "totalRevenue", 3.0, year=2024,
            period_level="quarterly", end_date="2024-09-30"),
        row("eodhd", "AAPL.US", "totalRevenue", 4.0, year=2024,
            period_level="quarterly", end_date="2024-12-31"),
    ])
    with caplog.at_level(logging.WARNING, logger="findatapipeline.reconcile"):
        reconcile(eod, frame([]), field_map, ticker_map, 0.01)
    assert "collision" not in caplog.text


def test_no_collision_warning_when_vendors_agree_on_report_end_date_reconcile(field_map, ticker_map, caplog):
    # Same period, same report_end_date, two vendors -- normal priority
    # resolution, not a collision.
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 100.0)])
    fmp = frame([row("fmp", "AAPL", "revenue", 100.0)])
    with caplog.at_level(logging.WARNING, logger="findatapipeline.reconcile"):
        reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert "collision" not in caplog.text


# --- F1: reconcile.py shares warn_on_collisions with unify.py -- same fix --


def test_no_warning_for_cross_vendor_drift_one_day_apart_reconcile(field_map, ticker_map, caplog):
    # EODHD and FMP one day apart for the same period is ordinary drift, not
    # a collision, whether observed in unify()'s combined frame or here in
    # reconcile()'s two independent per-vendor calls.
    eod = frame([row("eodhd", "AAPL.US", "totalRevenue", 383285.0, end_date="2023-09-30")])
    fmp = frame([row("fmp", "AAPL", "revenue", 383285.0, end_date="2023-09-29")])
    with caplog.at_level(logging.WARNING, logger="findatapipeline.reconcile"):
        reconcile(eod, fmp, field_map, ticker_map, 0.01)
    assert "collision" not in caplog.text


def test_single_vendor_collision_alongside_cross_vendor_drift_reconcile(field_map, ticker_map, caplog):
    # AMD's real FY2022 quarters give EODHD a genuine same-vendor collision
    # on Q4, in the same reconcile() call as an ordinary AAPL annual figure
    # that drifts a day across vendors. Only the real collision may be
    # reported; the drifting pair must not appear in the warning.
    eod = frame([
        row("eodhd", "AMD.US", "totalRevenue", 1135.0, year=2022,
            period_level="quarterly", end_date="2022-04-02"),
        row("eodhd", "AMD.US", "totalRevenue", 1323.0, year=2022,
            period_level="quarterly", end_date="2022-07-02"),
        row("eodhd", "AMD.US", "totalRevenue", 1670.0, year=2022,
            period_level="quarterly", end_date="2022-10-01"),
        row("eodhd", "AMD.US", "totalRevenue", 1183.0, year=2022,
            period_level="quarterly", end_date="2022-12-31"),
        row("eodhd", "AAPL.US", "totalRevenue", 383285.0, end_date="2023-09-30"),
    ])
    fmp = frame([row("fmp", "AAPL", "revenue", 383285.0, end_date="2023-09-29")])
    with caplog.at_level(logging.WARNING, logger="findatapipeline.reconcile"):
        reconcile(eod, fmp, field_map, ticker_map, 0.01)

    assert "AMD.US" in caplog.text
    assert "2022-10-01" in caplog.text
    assert "2022-12-31" in caplog.text
    assert "2023-09-29" not in caplog.text
    assert "AAPL.US" not in caplog.text


# --- G1: the screener companion table -- which vendor supplied each field --


def _screener_row(ticker, year=2023, **fields):
    row = {"ticker": ticker, "period_level": "annual", "fiscal_year": year,
           "fiscal_period": "FY", "report_end_date": f"{year}-09-30"}
    row.update(fields)
    return row


def test_summarize_screener_vendors_reports_the_right_vendor_per_field():
    result = pl.DataFrame([
        _screener_row("AAPL.US", revenue=383285.0, equity=62146.0),
        _screener_row("MSFT.US", year=2023, revenue=211915.0, equity=166542.0),
    ])
    provenance = pl.DataFrame(
        [
            _prov_row("AAPL.US", "revenue", "eodhd"),
            # Same company-period, two fields from two different vendors.
            _prov_row("AAPL.US", "equity", "fmp"),
            _prov_row("MSFT.US", "revenue", "eodhd"),
            _prov_row("MSFT.US", "equity", "eodhd"),
        ],
        schema=PROVENANCE_SCHEMA,
    )
    out = summarize_screener_vendors(result, provenance, ["revenue", "equity"])

    by_ticker = {row["ticker"]: row for row in out.to_dicts()}
    assert by_ticker["AAPL.US"]["revenue"] == "eodhd"
    assert by_ticker["AAPL.US"]["equity"] == "fmp"
    assert by_ticker["MSFT.US"]["revenue"] == "eodhd"
    assert by_ticker["MSFT.US"]["equity"] == "eodhd"


def test_summarize_screener_vendors_empty_result_returns_empty_with_schema():
    result = pl.DataFrame(schema={
        "ticker": pl.Utf8, "period_level": pl.Utf8, "fiscal_year": pl.Int32,
        "fiscal_period": pl.Utf8, "report_end_date": pl.Utf8,
    })
    provenance = pl.DataFrame(
        [_prov_row("AAPL.US", "revenue", "eodhd")], schema=PROVENANCE_SCHEMA
    )
    out = summarize_screener_vendors(result, provenance, ["revenue"])
    assert out.height == 0
    assert set(out.columns) == set(GRAIN) | {"revenue"}


def test_summarize_screener_vendors_field_absent_from_provenance_does_not_crash():
    result = pl.DataFrame([_screener_row("AAPL.US", revenue=383285.0, madeUpField=1.0)])
    provenance = pl.DataFrame(
        [_prov_row("AAPL.US", "revenue", "eodhd")], schema=PROVENANCE_SCHEMA
    )
    out = summarize_screener_vendors(result, provenance, ["revenue", "madeUpField"])
    assert out.height == 1
    assert out["revenue"][0] == "eodhd"
    assert out["madeUpField"][0] is None
