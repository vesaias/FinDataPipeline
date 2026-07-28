import json
from pathlib import Path

import polars as pl
import pytest

from investunity.normalize import normalize_eodhd, normalize_fmp, LONG_SCHEMA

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
    rev = df.filter(
        (pl.col("field") == "totalRevenue") & (pl.col("fiscal_year") == 2023)
    )
    assert rev.height == 1
    assert rev["value"][0] == 383285000000.0


def test_eodhd_string_numbers_become_floats(eodhd_payload):
    df = normalize_eodhd(eodhd_payload, "AAPL.US")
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
