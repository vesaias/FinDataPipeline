import json
import logging
import re
from pathlib import Path

import polars as pl
import pytest

from findatapipeline.config import Settings
from findatapipeline.normalize import LONG_SCHEMA, normalize_eodhd, normalize_fmp
from findatapipeline.pipeline import (
    _write_json,
    load_long,
    run_fetch,
    run_normalize,
    run_reconcile,
    run_unify,
)
from findatapipeline.vendors import eodhd, fmp

FIXTURES = Path(__file__).parent / "fixtures"

MAPPING_CSV = """internal_name;eod_field;fmp_field
revenue;totalRevenue;revenue
netIncome;netIncome;netIncome
cfo;totalCashFromOperatingActivities;
"""

TICKERS_CSV = """eodhd_ticker,fmp_ticker,name
AAPL.US,AAPL,Apple Inc
"""


@pytest.fixture
def settings(tmp_path) -> Settings:
    data_dir = tmp_path / "data"
    mapping_file = tmp_path / "mapping.csv"
    mapping_file.write_text(MAPPING_CSV, encoding="utf-8")
    ticker_file = tmp_path / "tickers.csv"
    ticker_file.write_text(TICKERS_CSV, encoding="utf-8")
    return Settings(
        eodhd_api_token="t",
        fmp_api_key="k",
        data_dir=data_dir,
        raw_dir=data_dir / "raw",
        normalized_dir=data_dir / "normalized",
        output_dir=data_dir / "output",
        mapping_file=mapping_file,
        ticker_file=ticker_file,
    )


@pytest.fixture
def eodhd_payload():
    return json.loads((FIXTURES / "eodhd_fundamentals.json").read_text(encoding="utf-8"))


@pytest.fixture
def fmp_payload():
    return json.loads((FIXTURES / "fmp_income_statement.json").read_text(encoding="utf-8"))


def _write_raw(settings: Settings, eodhd_payload=None, fmp_payload=None) -> None:
    if eodhd_payload is not None:
        p = settings.raw_dir / "eodhd" / "fundamentals" / "AAPL.US.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(eodhd_payload), encoding="utf-8")
    if fmp_payload is not None:
        p = settings.raw_dir / "fmp" / "income-statement" / "AAPL.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(fmp_payload), encoding="utf-8")


# --- _write_json -------------------------------------------------------


def test_write_json_creates_a_readable_file_with_no_leftovers(tmp_path):
    target = tmp_path / "sub" / "AAPL.json"
    _write_json(target, {"a": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}
    # Atomic write: nothing but the final file should remain.
    assert list(target.parent.iterdir()) == [target]


# --- run_normalize -------------------------------------------------------


def test_run_normalize_writes_long_parquet_per_vendor(settings, eodhd_payload, fmp_payload):
    _write_raw(settings, eodhd_payload, fmp_payload)
    run_normalize(settings)

    eod_out = pl.read_parquet(settings.normalized_dir / "eodhd_long.parquet")
    fmp_out = pl.read_parquet(settings.normalized_dir / "fmp_long.parquet")

    expected_eod = normalize_eodhd(eodhd_payload, "AAPL.US")
    expected_fmp = normalize_fmp(fmp_payload, "AAPL")

    assert set(eod_out.columns) == set(LONG_SCHEMA)
    assert set(fmp_out.columns) == set(LONG_SCHEMA)
    assert eod_out.height == expected_eod.height
    assert fmp_out.height == expected_fmp.height

    sort_cols = ["field", "fiscal_year", "period_level"]
    assert eod_out.sort(sort_cols).equals(expected_eod.sort(sort_cols))
    assert fmp_out.sort(sort_cols).equals(expected_fmp.sort(sort_cols))


def test_run_normalize_on_missing_raw_dir_writes_empty_schema_not_error(settings):
    run_normalize(settings)  # settings.raw_dir does not even exist yet

    eod_out = pl.read_parquet(settings.normalized_dir / "eodhd_long.parquet")
    fmp_out = pl.read_parquet(settings.normalized_dir / "fmp_long.parquet")

    empty_schema = pl.DataFrame(schema=LONG_SCHEMA).schema
    assert eod_out.height == 0
    assert fmp_out.height == 0
    assert eod_out.schema == empty_schema
    assert fmp_out.schema == empty_schema


def test_run_normalize_warns_when_a_raw_dir_is_missing(settings, caplog):
    with caplog.at_level(logging.WARNING, logger="findatapipeline.pipeline"):
        run_normalize(settings)
    assert "does not exist" in caplog.text


def test_run_normalize_does_not_warn_when_a_raw_dir_exists_but_is_empty(settings, caplog):
    (settings.raw_dir / "eodhd" / "fundamentals").mkdir(parents=True)
    (settings.raw_dir / "fmp" / "income-statement").mkdir(parents=True)
    (settings.raw_dir / "fmp" / "balance-sheet-statement").mkdir(parents=True)
    (settings.raw_dir / "fmp" / "cash-flow-statement").mkdir(parents=True)
    with caplog.at_level(logging.WARNING, logger="findatapipeline.pipeline"):
        run_normalize(settings)
    assert "does not exist" not in caplog.text


def test_run_normalize_corrupt_json_raises_valueerror_naming_the_file(settings):
    bad = settings.raw_dir / "eodhd" / "fundamentals" / "BAD.US.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValueError, match=re.escape(str(bad))):
        run_normalize(settings)


def test_run_normalize_survives_one_corrupt_file_and_keeps_the_rest(
    settings, eodhd_payload, fmp_payload
):
    # run_fetch goes to some trouble to survive one bad ticker; this stage
    # used to throw away every other file's work on the first bad one.
    _write_raw(settings, eodhd_payload, fmp_payload)
    bad = settings.raw_dir / "eodhd" / "fundamentals" / "BAD.US.json"
    bad.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValueError, match=re.escape(str(bad))):
        run_normalize(settings)

    # The good file was still normalized and written before the raise.
    eod_out = pl.read_parquet(settings.normalized_dir / "eodhd_long.parquet")
    assert eod_out.height == normalize_eodhd(eodhd_payload, "AAPL.US").height
    assert eod_out["ticker"].unique().to_list() == ["AAPL.US"]


def test_run_normalize_reads_fmp_files_nested_under_a_period_dir(settings, fmp_payload):
    # FMP needs one request per period, so raw files land in
    # raw/fmp/<endpoint>/<period>/<ticker>.json. The scan must reach them.
    nested = settings.raw_dir / "fmp" / "income-statement" / "quarterly" / "AAPL.json"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_text(json.dumps(fmp_payload), encoding="utf-8")

    run_normalize(settings)

    out = pl.read_parquet(settings.normalized_dir / "fmp_long.parquet")
    assert out.height == normalize_fmp(fmp_payload, "AAPL").height
    assert out["ticker"].unique().to_list() == ["AAPL"]


# --- run_fetch -----------------------------------------------------------


def _stub_vendors(monkeypatch, eod_result, fmp_result):
    monkeypatch.setattr(eodhd, "fetch_ticker", lambda s, t: eod_result)
    monkeypatch.setattr(fmp, "fetch_ticker", lambda s, t: fmp_result)


def test_run_fetch_counts_a_ticker_that_fetched_nothing_as_failed(
    settings, monkeypatch, caplog
):
    # I2: fetch_ticker returns {} on total failure and never raises, so the
    # pair was not recorded as a failure and the summary called it fetched.
    #
    # F3: every ticker in the run failing must also raise -- a scripted or
    # cron-driven run cannot detect a total fetch failure from the exit code
    # otherwise. The log lines are still emitted before the raise.
    _stub_vendors(
        monkeypatch,
        ({}, ["fundamentals (status 500)"]),
        ({}, ["income-statement/annual (status 500)"]),
    )
    with caplog.at_level(logging.INFO, logger="findatapipeline.pipeline"):
        with pytest.raises(ValueError, match="AAPL"):
            run_fetch(settings)

    assert "fetched 0 of 1 tickers" in caplog.text
    assert "1 of 1 ticker(s) failed to fetch" in caplog.text


def test_run_fetch_reports_a_partial_fetch(settings, monkeypatch, caplog):
    _stub_vendors(
        monkeypatch,
        ({"fundamentals": {"Financials": {}}}, []),
        ({}, ["income-statement/quarterly (status 429)"]),
    )
    with caplog.at_level(logging.INFO, logger="findatapipeline.pipeline"):
        run_fetch(settings)

    assert "fetched 1 of 1 tickers (1 partial)" in caplog.text
    assert "income-statement/quarterly (status 429)" in caplog.text


def test_run_fetch_counts_a_successful_ticker_as_fetched(settings, monkeypatch, caplog):
    _stub_vendors(
        monkeypatch,
        ({"fundamentals": {"Financials": {}}}, []),
        ({"income-statement/annual": []}, []),
    )
    with caplog.at_level(logging.INFO, logger="findatapipeline.pipeline"):
        run_fetch(settings)

    assert "fetched 1 of 1 tickers (0 partial)" in caplog.text
    assert "failed to fetch" not in caplog.text


def test_run_fetch_writes_fmp_files_under_their_period_dir(settings, monkeypatch):
    _stub_vendors(
        monkeypatch,
        ({}, []),
        ({"income-statement/quarterly": [{"date": "2024-06-29"}]}, []),
    )
    run_fetch(settings)
    assert (settings.raw_dir / "fmp" / "income-statement" / "quarterly" / "AAPL.json").exists()


def test_run_fetch_rejects_an_unmatched_ticker(settings):
    # "fetch --ticker WRONGFORM" logged "0 of 0" and exited 0.
    with pytest.raises(ValueError, match="WRONGFORM"):
        run_fetch(settings, ["WRONGFORM"])


def test_run_fetch_some_succeed_some_fail_does_not_raise_and_reports_both(
    tmp_path, monkeypatch, caplog
):
    # F3: a partial failure across the *set* of tickers (as opposed to a
    # partial failure of endpoints within one ticker, covered above) must
    # stay non-fatal -- only a total wipeout raises. The failure is still
    # visible in the summary either way.
    data_dir = tmp_path / "data"
    mapping_file = tmp_path / "mapping.csv"
    mapping_file.write_text(MAPPING_CSV, encoding="utf-8")
    ticker_file = tmp_path / "tickers.csv"
    ticker_file.write_text(
        "eodhd_ticker,fmp_ticker,name\n"
        "AAPL.US,AAPL,Apple Inc\n"
        "MSFT.US,MSFT,Microsoft Corp\n",
        encoding="utf-8",
    )
    two_ticker_settings = Settings(
        eodhd_api_token="t",
        fmp_api_key="k",
        data_dir=data_dir,
        raw_dir=data_dir / "raw",
        normalized_dir=data_dir / "normalized",
        output_dir=data_dir / "output",
        mapping_file=mapping_file,
        ticker_file=ticker_file,
    )

    def fake_eodhd_fetch(s, ticker):
        if ticker == "AAPL.US":
            return {}, ["fundamentals (status 500)"]
        return {"fundamentals": {"Financials": {}}}, []

    def fake_fmp_fetch(s, ticker):
        if ticker == "AAPL":
            return {}, ["income-statement/annual (status 500)"]
        return {"income-statement/annual": []}, []

    monkeypatch.setattr(eodhd, "fetch_ticker", fake_eodhd_fetch)
    monkeypatch.setattr(fmp, "fetch_ticker", fake_fmp_fetch)

    with caplog.at_level(logging.INFO, logger="findatapipeline.pipeline"):
        run_fetch(two_ticker_settings)  # must not raise -- one ticker still succeeded

    assert "fetched 1 of 2 tickers" in caplog.text
    assert "1 of 2 ticker(s) failed to fetch" in caplog.text
    assert "AAPL.US" in caplog.text


def test_run_fetch_accepts_either_vendor_form(settings, monkeypatch):
    _stub_vendors(monkeypatch, ({"fundamentals": {}}, []), ({}, []))
    run_fetch(settings, ["AAPL.US"])
    run_fetch(settings, ["AAPL"])


def test_run_normalize_is_rerunnable(settings, eodhd_payload, fmp_payload):
    _write_raw(settings, eodhd_payload, fmp_payload)
    run_normalize(settings)
    first = pl.read_parquet(settings.normalized_dir / "eodhd_long.parquet")
    run_normalize(settings)
    second = pl.read_parquet(settings.normalized_dir / "eodhd_long.parquet")
    assert first.sort(["field", "fiscal_year"]).equals(second.sort(["field", "fiscal_year"]))


# --- load_long -------------------------------------------------------------


def test_load_long_returns_empty_schema_when_file_absent(settings):
    out = load_long(settings, "eodhd")
    assert out.height == 0
    assert set(out.columns) == set(LONG_SCHEMA)


# --- run_unify ---------------------------------------------------------


def test_run_unify_writes_silver_and_provenance(settings, eodhd_payload, fmp_payload):
    _write_raw(settings, eodhd_payload, fmp_payload)
    run_normalize(settings)
    run_unify(settings)

    silver = pl.read_parquet(settings.output_dir / "silver.parquet")
    provenance = pl.read_parquet(settings.output_dir / "provenance.parquet")

    # One row per (ticker, period_level, fiscal_year, fiscal_period):
    # annual FY2023, annual FY2022, and the three quarters in the fixtures
    # (2023-12-30 -> 2023/Q4, 2024-03-30 -> 2024/Q1, 2024-06-29 -> 2024/Q2).
    # The FMP ticker "AAPL" must have unified onto the EODHD form "AAPL.US"
    # for these to merge instead of duplicating.
    assert silver.height == 5
    assert silver["ticker"].unique().to_list() == ["AAPL.US"]
    assert "revenue" in silver.columns

    rev_2023 = silver.filter(
        (pl.col("period_level") == "annual") & (pl.col("fiscal_year") == 2023)
    )
    assert rev_2023["revenue"][0] == 383285000000.0

    # The two quarters that share fiscal_year 2024 must both survive. Before
    # fiscal_period joined the grain they collapsed into a single row.
    q_2024 = silver.filter(
        (pl.col("period_level") == "quarterly") & (pl.col("fiscal_year") == 2024)
    ).sort("fiscal_period")
    assert q_2024["fiscal_period"].to_list() == ["Q1", "Q2"]
    assert q_2024["revenue"].to_list() == [90753000000.0, 85777000000.0]

    assert provenance.height > 0
    assert set(provenance["source_vendor"].unique().to_list()) <= {"eodhd", "fmp"}


def test_run_unify_honours_fuzzy_threshold_from_settings(tmp_path, eodhd_payload, fmp_payload):
    # G2: the fallback threshold must come from Settings, not a literal
    # baked into unify()/canonical_ticker(). tickers.csv here carries no
    # explicit AAPL.US<->AAPL pair, only two single-sided rows whose names
    # score ~67 against each other (see tests/test_unify.py for the same
    # pair scored directly) -- strict enough to reject at 90, loose enough
    # to accept at 50.
    data_dir = tmp_path / "data"
    mapping_file = tmp_path / "mapping.csv"
    mapping_file.write_text(MAPPING_CSV, encoding="utf-8")
    ticker_file = tmp_path / "tickers.csv"
    ticker_file.write_text(
        "eodhd_ticker,fmp_ticker,name\n"
        "AAPL.US,,Apple Inc\n"
        ",AAPL,Apple Incorporated\n",
        encoding="utf-8",
    )
    common = dict(
        eodhd_api_token="t", fmp_api_key="k", data_dir=data_dir,
        raw_dir=data_dir / "raw", normalized_dir=data_dir / "normalized",
        output_dir=data_dir / "output", mapping_file=mapping_file, ticker_file=ticker_file,
    )
    strict = Settings(**common, fuzzy_threshold=90)
    loose = Settings(**common, fuzzy_threshold=50)

    _write_raw(strict, eodhd_payload, fmp_payload)
    run_normalize(strict)

    run_unify(strict)
    strict_silver = pl.read_parquet(strict.output_dir / "silver.parquet")
    assert set(strict_silver["ticker"].unique().to_list()) == {"AAPL.US", "AAPL"}

    run_unify(loose)
    loose_silver = pl.read_parquet(loose.output_dir / "silver.parquet")
    assert loose_silver["ticker"].unique().to_list() == ["AAPL.US"]


def test_run_unify_is_rerunnable(settings, eodhd_payload, fmp_payload):
    _write_raw(settings, eodhd_payload, fmp_payload)
    run_normalize(settings)
    run_unify(settings)
    first = pl.read_parquet(settings.output_dir / "silver.parquet")
    run_unify(settings)
    second = pl.read_parquet(settings.output_dir / "silver.parquet")
    assert first.equals(second)


# --- run_reconcile -------------------------------------------------------


def test_run_reconcile_writes_expected_statuses(settings, eodhd_payload, fmp_payload):
    _write_raw(settings, eodhd_payload, fmp_payload)
    run_normalize(settings)
    run_reconcile(settings)

    recon = pl.read_parquet(settings.output_dir / "reconcile.parquet")
    assert recon.height > 0
    assert set(recon["status"].unique().to_list()) <= {"agree", "disagree", "eod_only", "fmp_only"}

    # revenue and netIncome are reported by both vendors with the same
    # value for FY2023 in the fixtures, so they must agree.
    for field in ("revenue", "netIncome"):
        row = recon.filter(
            (pl.col("internal_name") == field)
            & (pl.col("period_level") == "annual")
            & (pl.col("fiscal_year") == 2023)
        )
        assert row.height == 1
        assert row["status"][0] == "agree"

    # cfo is only mapped on the EODHD side (fmp_field is blank in mapping.csv).
    cfo = recon.filter(
        (pl.col("internal_name") == "cfo")
        & (pl.col("period_level") == "annual")
        & (pl.col("fiscal_year") == 2023)
    )
    assert cfo.height == 1
    assert cfo["status"][0] == "eod_only"
