import pytest
from investunity.tickers import load_ticker_map, match_by_name

FIXTURE = """eodhd_ticker,fmp_ticker,name
AAPL.US,AAPL,Apple Inc
SAP.XETRA,SAP,SAP SE
NESN.SW,NESN.SW,Nestle SA
"""


@pytest.fixture
def tm(tmp_path):
    p = tmp_path / "tickers.csv"
    p.write_text(FIXTURE, encoding="utf-8")
    return load_ticker_map(p)


def test_maps_fmp_to_eodhd(tm):
    assert tm.fmp_to_eodhd("AAPL") == "AAPL.US"
    assert tm.fmp_to_eodhd("SAP") == "SAP.XETRA"


def test_maps_eodhd_to_fmp(tm):
    assert tm.eodhd_to_fmp("SAP.XETRA") == "SAP"


def test_unknown_ticker_returns_none(tm):
    assert tm.fmp_to_eodhd("NOSUCH") is None
    assert tm.eodhd_to_fmp("NOSUCH.US") is None


def test_unified_prefers_eodhd_form(tm):
    assert tm.unified("AAPL.US", "AAPL") == "AAPL.US"


def test_unified_falls_back_when_eodhd_absent(tm):
    assert tm.unified(None, "AAPL") == "AAPL.US"


def test_unified_uses_raw_fmp_when_unmapped(tm):
    assert tm.unified(None, "UNMAPPED") == "UNMAPPED"


def test_pairs_count(tm):
    assert len(tm.pairs) == 3


def test_fuzzy_matches_close_company_names():
    result = match_by_name(["Apple Inc"], ["Apple Inc."], threshold=70)
    assert len(result) == 1
    assert result[0][0] == "Apple Inc"
    assert result[0][1] == "Apple Inc."
    assert result[0][2] >= 70


def test_fuzzy_rejects_unrelated_names():
    assert match_by_name(["Apple Inc"], ["Zurich Insurance"], threshold=70) == []


def test_fuzzy_threshold_is_respected():
    loose = match_by_name(["Apple Inc"], ["Apple Computer"], threshold=50)
    strict = match_by_name(["Apple Inc"], ["Apple Computer"], threshold=99)
    assert len(loose) >= len(strict)
