import dataclasses

import pytest

import requests

from findatapipeline.config import MissingCredentialError, Settings
from findatapipeline.vendors import base, eodhd, fmp
from findatapipeline.vendors.base import TOO_MANY_REQUESTS, _redact, fetch_json


class FakeResponse:
    def __init__(self, status_code: int, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


@pytest.fixture
def http(monkeypatch):
    """Drive fetch_json without a network, recording calls and sleeps.

    The network layer is deliberately untested end to end, but the retry
    classification and the pacing are pure logic and are exactly where the
    reported bugs were.
    """
    class Recorder:
        def __init__(self):
            self.responses = []
            self.requests = []
            self.sleeps = []

        def get(self, url, params=None, timeout=None):
            self.requests.append((url, dict(params or {})))
            if not self.responses:
                raise AssertionError("more requests than queued responses")
            nxt = self.responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    rec = Recorder()
    monkeypatch.setattr(base.requests, "get", rec.get)
    monkeypatch.setattr(base.time, "sleep", rec.sleeps.append)
    return rec


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        eodhd_api_token="EOD_TOKEN",
        fmp_api_key="FMP_KEY",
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
    s = dataclasses.replace(settings, eodhd_base_url="https://example.test/api")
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
    s = dataclasses.replace(settings, eodhd_api_token="")
    with pytest.raises(MissingCredentialError):
        eodhd.build_url(s, "fundamentals", "AAPL.US")


def test_fmp_build_url_raises_when_key_empty(settings):
    s = dataclasses.replace(settings, fmp_api_key="")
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


# --- I7: rate limiting must be real, and 429 must be retryable ------------


def test_successful_call_is_followed_by_the_configured_delay(settings, http):
    http.responses = [FakeResponse(200, {"ok": True})]
    ok, payload, status = fetch_json("http://x/y", {}, settings)
    assert (ok, payload, status) == (True, {"ok": True}, 200)
    # The delay used to run only inside the retry loop, so a healthy run
    # never paused and a parallel fetch walked into the vendors' limits.
    assert http.sleeps == [settings.sleep_between_calls]


def test_rate_limit_is_retried_not_treated_as_a_terminal_4xx(settings, http):
    s = dataclasses.replace(settings, retries=3)
    http.responses = [
        FakeResponse(TOO_MANY_REQUESTS),
        FakeResponse(TOO_MANY_REQUESTS),
        FakeResponse(200, {"ok": True}),
    ]
    ok, payload, status = fetch_json("http://x/y", {}, s)
    assert ok is True
    assert payload == {"ok": True}
    assert len(http.requests) == 3, "429 must not end the attempt loop"


def test_other_4xx_is_still_not_retried(settings, http):
    s = dataclasses.replace(settings, retries=3)
    http.responses = [FakeResponse(404)]
    ok, _, status = fetch_json("http://x/y", {}, s)
    assert ok is False
    assert status == 404
    assert len(http.requests) == 1


def test_5xx_is_retried_until_retries_are_exhausted(settings, http):
    s = dataclasses.replace(settings, retries=2)
    http.responses = [FakeResponse(500), FakeResponse(500)]
    ok, _, status = fetch_json("http://x/y", {}, s)
    assert ok is False
    assert status == 500
    assert len(http.requests) == 2


def test_transport_error_is_retried(settings, http):
    s = dataclasses.replace(settings, retries=2)
    http.responses = [requests.ConnectionError("boom"), FakeResponse(200, [1])]
    ok, payload, _ = fetch_json("http://x/y", {}, s)
    assert ok is True
    assert payload == [1]


# --- I2: a failed endpoint must be reported, not silently dropped ---------


def test_eodhd_fetch_ticker_reports_failed_endpoints(settings, http):
    http.responses = [FakeResponse(500)] * settings.retries
    payload, failed = eodhd.fetch_ticker(settings, "AAPL.US")
    assert payload == {}
    assert len(failed) == 1
    assert "fundamentals" in failed[0]
    assert "500" in failed[0]


def test_eodhd_fetch_ticker_reports_no_failures_on_success(settings, http):
    http.responses = [FakeResponse(200, {"Financials": {}})]
    payload, failed = eodhd.fetch_ticker(settings, "AAPL.US")
    assert failed == []
    assert set(payload) == {"fundamentals"}


# --- I3: FMP must be asked for every configured period --------------------


def test_fmp_fetch_ticker_requests_every_configured_period(settings, http):
    s = dataclasses.replace(settings, fmp_periods=("annual", "quarterly"))
    http.responses = [FakeResponse(200, [{"date": "2023-09-30"}])] * (len(fmp.ENDPOINTS) * 2)
    payload, failed = fmp.fetch_ticker(s, "AAPL")

    assert failed == []
    # One request per (endpoint, period), and the period actually reaches the
    # query string -- quarterly data was never being asked for at all.
    assert len(http.requests) == len(fmp.ENDPOINTS) * 2
    periods = [params["period"] for _, params in http.requests]
    assert sorted(set(periods)) == ["annual", "quarterly"]
    # Keys carry the period, or the second period would overwrite the first.
    assert set(payload) == {f"{e}/{p}" for e in fmp.ENDPOINTS for p in ("annual", "quarterly")}


def test_fmp_fetch_ticker_honours_a_narrowed_period_list(settings, http):
    s = dataclasses.replace(settings, fmp_periods=("quarterly",))
    http.responses = [FakeResponse(200, [])] * len(fmp.ENDPOINTS)
    payload, _ = fmp.fetch_ticker(s, "AAPL")
    assert {params["period"] for _, params in http.requests} == {"quarterly"}
    assert set(payload) == {f"{e}/quarterly" for e in fmp.ENDPOINTS}
