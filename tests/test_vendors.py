import pytest
from pathlib import Path
from investunity.config import Settings
from investunity.vendors import eodhd, fmp


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        eodhd_api_token="EOD_TOKEN",
        fmp_api_key="FMP_KEY",
        eodhd_prices_token="EOD_PRICES",
        data_dir=tmp_path,
        raw_dir=tmp_path / "raw",
        normalized_dir=tmp_path / "normalized",
        output_dir=tmp_path / "output",
        mapping_file=tmp_path / "mapping.csv",
        ticker_file=tmp_path / "tickers.csv",
    )


def test_eodhd_fundamentals_url(settings):
    url, params = eodhd.build_url(settings, "fundamentals", "AAPL.US")
    assert url == "https://eodhd.com/api/fundamentals/AAPL.US"
    assert params["api_token"] == "EOD_TOKEN"
    assert params["fmt"] == "json"


def test_eodhd_url_honours_configured_base(settings):
    s = dataclass_replace(settings, eodhd_base_url="https://example.test/api")
    url, _ = eodhd.build_url(s, "fundamentals", "AAPL.US")
    assert url.startswith("https://example.test/api")


def test_fmp_statement_urls(settings):
    url, params = fmp.build_url(settings, "income-statement", "AAPL")
    assert url == "https://financialmodelingprep.com/stable/income-statement"
    assert params["symbol"] == "AAPL"
    assert params["apikey"] == "FMP_KEY"


def test_endpoints_are_fundamentals_only():
    # Scope guard: prices, dividends, splits, ESG must not creep in.
    assert eodhd.ENDPOINTS == ("fundamentals",)
    assert set(fmp.ENDPOINTS) == {
        "income-statement", "balance-sheet-statement", "cash-flow-statement",
    }


def test_no_token_appears_in_url_itself(settings):
    url, _ = eodhd.build_url(settings, "fundamentals", "AAPL.US")
    assert "EOD_TOKEN" not in url


def dataclass_replace(s: Settings, **kw) -> Settings:
    import dataclasses
    return dataclasses.replace(s, **kw)
