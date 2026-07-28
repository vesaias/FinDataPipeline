import re

import pytest
from investunity.tickers import load_ticker_map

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


def test_unified_raises_when_both_missing(tm):
    with pytest.raises(ValueError):
        tm.unified(None, None)


def test_pairs_count(tm):
    assert len(tm.pairs) == 3


def test_rejects_duplicate_eodhd_ticker(tmp_path):
    p = tmp_path / "dup_eod.csv"
    p.write_text("""eodhd_ticker,fmp_ticker,name
AAPL.US,AAPL,Apple Inc
AAPL.US,AAPLX,Apple Inc Duplicate
""", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate eodhd_ticker: 'AAPL.US'"):
        load_ticker_map(p)


def test_rejects_duplicate_fmp_ticker(tmp_path):
    p = tmp_path / "dup_fmp.csv"
    p.write_text("""eodhd_ticker,fmp_ticker,name
AAPL.US,AAPL,Apple Inc
AAPL2.US,AAPL,Apple Inc Duplicate
""", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate fmp_ticker: 'AAPL'"):
        load_ticker_map(p)


def test_allows_multiple_blanks_on_same_side(tmp_path):
    p = tmp_path / "multi_blank.csv"
    p.write_text("""eodhd_ticker,fmp_ticker,name
AAPL.US,,Apple Inc Only EODHD
MSFT.US,,Microsoft Only EODHD
,SAP,SAP Only FMP
,NESN,Nestle Only FMP
""", encoding="utf-8")
    loaded = load_ticker_map(p)
    assert len(loaded.pairs) == 4


def test_empty_file_raises(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("eodhd_ticker,fmp_ticker,name\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(str(p))):
        load_ticker_map(p)

