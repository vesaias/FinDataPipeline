import re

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


def test_fuzzy_matches_close_company_names():
    result = match_by_name(["Apple Inc"], ["Apple Inc."], threshold=70)
    assert len(result) == 1
    assert result[0][0] == "Apple Inc"
    assert result[0][1] == "Apple Inc."
    assert result[0][2] >= 70


def test_fuzzy_rejects_unrelated_names():
    assert match_by_name(["Apple Inc"], ["Zurich Insurance"], threshold=70) == []


def test_fuzzy_threshold_is_respected():
    # Measured: fuzz.token_sort_ratio("Apple Inc", "Apple Computer") ~= 52.17
    loose = match_by_name(["Apple Inc"], ["Apple Computer"], threshold=50)
    strict = match_by_name(["Apple Inc"], ["Apple Computer"], threshold=60)
    assert len(loose) == 1
    assert loose[0][2] >= 50
    assert strict == []


def test_fuzzy_matching_is_one_to_one():
    result = match_by_name(
        ["Apple Inc", "Apple Holdings"], ["Apple Inc."], threshold=50
    )
    assert len(result) == 1
    # "Apple Inc" scores higher against "Apple Inc." than "Apple Holdings" does,
    # so it must be the one that claims the only right-hand candidate.
    assert result[0][0] == "Apple Inc"
    assert result[0][1] == "Apple Inc."


def test_fuzzy_matching_clean_one_to_one_matches_everything():
    result = match_by_name(
        ["Apple Inc", "Zurich Insurance"],
        ["Apple Inc.", "Zurich Insurance Group"],
        threshold=50,
    )
    assert len(result) == 2
    matched = {(a, b) for a, b, _ in result}
    assert matched == {("Apple Inc", "Apple Inc."), ("Zurich Insurance", "Zurich Insurance Group")}


def test_fuzzy_matching_is_order_independent():
    forward = match_by_name(
        ["Apple Inc", "Apple Holdings"], ["Apple Inc."], threshold=50
    )
    backward = match_by_name(
        ["Apple Holdings", "Apple Inc"], ["Apple Inc."], threshold=50
    )
    assert forward == backward
