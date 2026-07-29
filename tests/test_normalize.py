import json
import logging
from pathlib import Path

import polars as pl
import pytest

from findatapipeline.normalize import (
    LONG_SCHEMA,
    fiscal_period_for,
    normalize_eodhd,
    normalize_fmp,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def eodhd_payload():
    return json.loads((FIXTURES / "eodhd_fundamentals.json").read_text(encoding="utf-8"))


@pytest.fixture
def fmp_payload():
    return json.loads((FIXTURES / "fmp_income_statement.json").read_text(encoding="utf-8"))


def test_eodhd_produces_long_schema(eodhd_payload):
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    assert set(df.columns) == set(LONG_SCHEMA)
    assert df.height > 0


def test_eodhd_unnests_yearly_statements(eodhd_payload):
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    # period_level is part of the filter because fiscal_year alone no longer
    # isolates the annual row: the fixture's quarter ending 2023-12-30 also
    # derives fiscal_year 2023.
    rev = df.filter(
        (pl.col("field") == "totalRevenue")
        & (pl.col("fiscal_year") == 2023)
        & (pl.col("period_level") == "annual")
    )
    assert rev.height == 1
    assert rev["value"][0] == 383285000000.0


def test_eodhd_string_numbers_become_floats(eodhd_payload):
    # Assert an actual coerced value, not just the declared dtype -- the
    # dtype is guaranteed by schema=LONG_SCHEMA regardless of whether
    # coercion from string actually ran.
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    rev = df.filter(
        (pl.col("field") == "totalRevenue")
        & (pl.col("fiscal_year") == 2023)
        & (pl.col("period_level") == "annual")
    )
    assert rev["value"][0] == 383285000000.0
    assert df.schema["value"] == pl.Float64


def test_eodhd_covers_multiple_statements(eodhd_payload):
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    fields = set(df["field"].to_list())
    assert "totalRevenue" in fields
    assert "totalCashFromOperatingActivities" in fields


def test_eodhd_drops_the_date_field_itself(eodhd_payload):
    # "date" is metadata, not a fact -- it must not become a row.
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    assert "date" not in set(df["field"].to_list())


def test_eodhd_tags_vendor_and_ticker(eodhd_payload):
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    assert df["vendor"].unique().to_list() == ["eodhd"]
    assert df["ticker"].unique().to_list() == ["AAPL.US"]


def test_fmp_produces_long_schema(fmp_payload):
    df = normalize_fmp(fmp_payload, "AAPL")
    assert set(df.columns) == set(LONG_SCHEMA)
    assert df.height > 0


def test_fmp_extracts_values(fmp_payload):
    df = normalize_fmp(fmp_payload, "AAPL")
    rev = df.filter((pl.col("field") == "revenue") & (pl.col("fiscal_year") == 2023))
    assert rev["value"][0] == 383285000000.0


def test_fmp_drops_non_numeric_metadata(fmp_payload):
    df = normalize_fmp(fmp_payload, "AAPL")
    fields = set(df["field"].to_list())
    for meta in ("symbol", "date", "period", "fiscalYear"):
        assert meta not in fields


def test_fmp_tags_vendor(fmp_payload):
    df = normalize_fmp(fmp_payload, "AAPL")
    assert df["vendor"].unique().to_list() == ["fmp"]


def test_empty_payloads_return_empty_frame_not_error():
    assert normalize_eodhd({}, "AAPL.US").height == 0
    assert normalize_fmp([], "AAPL").height == 0
    assert set(normalize_eodhd({}, "AAPL.US").columns) == set(LONG_SCHEMA)


def test_both_vendors_are_concatenable(eodhd_payload, fmp_payload):
    a = normalize_eodhd(eodhd_payload, "AAPL.US")
    b = normalize_fmp(fmp_payload, "AAPL")
    combined = pl.concat([a, b.select(a.columns)])
    assert combined.height == a.height + b.height


# --- Fixes from code review ------------------------------------------------


def test_fmp_fiscal_year_derived_from_report_end_date_not_vendor_label():
    # A January-FYE company: FMP's own "fiscalYear" label (2023) disagrees
    # with the calendar year of the report end date (2024). fiscal_year
    # must come from report_end_date only, so it matches what EODHD would
    # produce for the same end date and the cross-vendor join still pairs.
    payload = [
        {
            "symbol": "RETAILCO",
            "date": "2024-01-31",
            "fiscalYear": "2023",
            "period": "FY",
            "revenue": 1000.0,
        }
    ]
    df = normalize_fmp(payload, "RETAILCO")
    rev = df.filter(pl.col("field") == "revenue")
    assert rev["fiscal_year"][0] == 2024


def test_eodhd_dedupes_field_collisions_across_statements(eodhd_payload):
    # The fixture's Cash_Flow 2023-09-30 block repeats "netIncome" (a
    # reconciliation line) with a different value than Income_Statement's
    # netIncome for the same period. Income_Statement must win.
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    rows = df.filter(
        (pl.col("field") == "netIncome")
        & (pl.col("fiscal_year") == 2023)
        & (pl.col("period_level") == "annual")
    )
    assert rows.height == 1
    assert rows["value"][0] == 96995000000.0


def test_fmp_falls_back_to_fiscal_date_ending():
    payload = [
        {
            "symbol": "AAPL",
            "fiscalDateEnding": "2023-09-30",
            "period": "FY",
            "revenue": 500.0,
        }
    ]
    df = normalize_fmp(payload, "AAPL")
    assert df.height == 1
    assert df["report_end_date"][0] == "2023-09-30"
    assert df["fiscal_year"][0] == 2023
    # The fallback key itself must never show up as a fact.
    assert "fiscalDateEnding" not in set(df["field"].to_list())


def test_eodhd_falls_back_through_date_keys():
    # No "date" key present: falls back to "endDate", then to the dict key
    # itself when no date-like field exists at all.
    payload = {
        "Financials": {
            "Balance_Sheet": {
                "yearly": {
                    "2023-09-30": {"endDate": "2023-09-30", "totalAssets": "1000"},
                    "2022-09-30": {"totalAssets": "2000"},
                }
            }
        }
    }
    df = normalize_eodhd(payload, "AAPL.US")
    dates = set(df["report_end_date"].to_list())
    assert dates == {"2023-09-30", "2022-09-30"}


def test_quarterly_period_level_agrees_across_vendors(eodhd_payload, fmp_payload):
    eodhd_df = normalize_eodhd(eodhd_payload, "AAPL.US")
    fmp_df = normalize_fmp(fmp_payload, "AAPL")

    eodhd_q = eodhd_df.filter(pl.col("period_level") == "quarterly")
    fmp_q = fmp_df.filter(pl.col("period_level") == "quarterly")

    assert eodhd_q.height > 0
    assert fmp_q.height > 0
    assert set(eodhd_q["period_level"].unique().to_list()) == {"quarterly"}
    assert set(fmp_q["period_level"].unique().to_list()) == {"quarterly"}


# --- C2: fiscal_period ------------------------------------------------------


def test_fiscal_period_for_maps_annual_to_fy_and_months_to_quarters():
    assert fiscal_period_for("annual", "2023-09-30") == "FY"
    for month, expected in (
        (1, "Q1"), (2, "Q1"), (3, "Q1"),
        (4, "Q2"), (5, "Q2"), (6, "Q2"),
        (7, "Q3"), (8, "Q3"), (9, "Q3"),
        (10, "Q4"), (11, "Q4"), (12, "Q4"),
    ):
        assert fiscal_period_for("quarterly", f"2024-{month:02d}-15") == expected


def test_eodhd_annual_rows_all_carry_fy(eodhd_payload):
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    annual = df.filter(pl.col("period_level") == "annual")
    assert annual.height > 0
    assert annual["fiscal_period"].unique().to_list() == ["FY"]


def test_eodhd_quarters_get_distinct_fiscal_periods(eodhd_payload):
    # The fixture's three quarters end in Dec, Mar and Jun. Two of them share
    # fiscal_year 2024 and are only told apart by fiscal_period.
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
    quarterly = df.filter(
        (pl.col("period_level") == "quarterly") & (pl.col("field") == "totalRevenue")
    ).sort("report_end_date")
    assert quarterly["report_end_date"].to_list() == [
        "2023-12-30", "2024-03-30", "2024-06-29",
    ]
    assert quarterly["fiscal_period"].to_list() == ["Q4", "Q1", "Q2"]
    assert quarterly["fiscal_year"].to_list() == [2023, 2024, 2024]


def test_fmp_fiscal_period_comes_from_the_month_not_the_vendor_label(fmp_payload):
    # FMP labels the quarter ending 2024-06-29 "Q3" because Apple's fiscal
    # year starts in October. EODHD supplies no label at all, so the join key
    # is derived from the month on both sides -- "Q2" here. A vendor-faithful
    # label would be correct in isolation and useless as a join key.
    df = normalize_fmp(fmp_payload, "AAPL")
    q3 = df.filter(
        (pl.col("report_end_date") == "2024-06-29") & (pl.col("field") == "revenue")
    )
    assert q3.height == 1
    assert q3["fiscal_period"][0] == "Q2"


def test_fmp_annual_rows_all_carry_fy(fmp_payload):
    df = normalize_fmp(fmp_payload, "AAPL")
    annual = df.filter(pl.col("period_level") == "annual")
    assert annual.height > 0
    assert annual["fiscal_period"].unique().to_list() == ["FY"]


# --- I3: an unrecognised FMP period must be skipped, not guessed at --------


def test_fmp_skips_ttm_records(fmp_payload):
    # TTM becomes reachable as soon as quarterly data is requested. It is
    # neither an annual nor a quarterly period; forcing it into either would
    # corrupt the grain.
    df = normalize_fmp(fmp_payload, "AAPL")
    assert 385603000000.0 not in df["value"].to_list()
    assert set(df["period_level"].unique().to_list()) == {"annual", "quarterly"}


def test_fmp_logs_skipped_periods(caplog):
    payload = [
        {"symbol": "AAPL", "date": "2024-06-29", "period": "TTM",
         "revenue": 1.0, "netIncome": 2.0},
        {"symbol": "AAPL", "date": "2024-06-29", "period": "Q3", "revenue": 3.0},
    ]
    with caplog.at_level(logging.INFO, logger="findatapipeline.normalize"):
        df = normalize_fmp(payload, "AAPL")
    assert df.height == 1
    summary = [r.message for r in caplog.records if "normalize_fmp" in r.message]
    assert summary
    # Both of the TTM record's facts are counted, not the record.
    assert "dropped_bad_period=2" in summary[0]


# --- Minor: drop counters are denominated in facts, not records -----------


def test_bad_date_counter_counts_the_fields_it_lost(caplog):
    payload = {
        "Financials": {
            "Income_Statement": {
                "yearly": {
                    "not-a-date": {
                        "totalRevenue": "1", "costOfRevenue": "2", "netIncome": "3",
                        "symbol": "AAPL",  # metadata, never a fact, never counted
                    }
                }
            }
        }
    }
    with caplog.at_level(logging.INFO, logger="findatapipeline.normalize"):
        result = normalize_eodhd(payload, "AAPL.US")
    assert result.height == 0
    summary = [r.message for r in caplog.records if "normalize_eodhd" in r.message]
    # Three facts were lost with that one record, not "1".
    assert "dropped_bad_date=3" in summary[0]


def test_eodhd_logs_drop_summary(caplog):
    payload = {
        "Financials": {
            "Income_Statement": {
                "yearly": {
                    "bad-date": {"totalRevenue": "100"},
                    "2023-09-30": "not-a-record",
                    "2022-09-30": {"date": "2022-09-30", "totalRevenue": "not-a-number"},
                }
            }
        }
    }
    with caplog.at_level(logging.INFO, logger="findatapipeline.normalize"):
        result = normalize_eodhd(payload, "AAPL.US")

    assert result.height == 0
    summary = [r.message for r in caplog.records if "dropped_bad_date=1" in r.message]
    assert summary, "expected a log.info drop summary from normalize_eodhd"
    assert "dropped_non_dict=1" in summary[0]
    assert "dropped_bad_value=1" in summary[0]
    assert "emitted=0" in summary[0]
