import pytest
from investunity.config import MissingCredentialError, Settings
from investunity.vendors import eodhd, fmp
from investunity.vendors.base import _redact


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


def test_no_fmp_key_appears_in_url_itself(settings):
    url, _ = fmp.build_url(settings, "income-statement", "AAPL")
    assert "FMP_KEY" not in url


def test_eodhd_build_url_raises_when_token_empty(settings):
    s = dataclass_replace(settings, eodhd_api_token="")
    with pytest.raises(MissingCredentialError):
        eodhd.build_url(s, "fundamentals", "AAPL.US")


def test_fmp_build_url_raises_when_key_empty(settings):
    s = dataclass_replace(settings, fmp_api_key="")
    with pytest.raises(MissingCredentialError):
        fmp.build_url(s, "income-statement", "AAPL")


def test_redact_api_token():
    """Redact api_token parameter value while preserving other parameters."""
    text = "Max retries exceeded with url: /api/fundamentals/AAPL.US?api_token=SECRET123&fmt=json (Caused by ...)"
    redacted = _redact(text)
    assert "SECRET123" not in redacted
    assert "***" in redacted
    assert "fmt=json" in redacted
    assert "AAPL.US" in redacted


def test_redact_apikey():
    """Redact apikey parameter value."""
    text = "Connection error: ?apikey=SECRET456&symbol=AAPL (error text)"
    redacted = _redact(text)
    assert "SECRET456" not in redacted
    assert "apikey=***" in redacted
    assert "symbol=AAPL" in redacted


def test_redact_case_insensitive():
    """Redact API_TOKEN in uppercase."""
    text = "Error: ?API_TOKEN=SECRET789&fmt=json"
    redacted = _redact(text)
    assert "SECRET789" not in redacted
    assert "API_TOKEN=***" in redacted


def test_redact_no_parameters():
    """Pass through strings with no query parameters unchanged."""
    text = "Simple error message with no parameters"
    redacted = _redact(text)
    assert redacted == text


def dataclass_replace(s: Settings, **kw) -> Settings:
    import dataclasses
    return dataclasses.replace(s, **kw)
