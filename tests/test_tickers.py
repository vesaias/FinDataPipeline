import logging
import re

import pytest
from findatapipeline.tickers import TickerMap, TickerPair, fuzzy_match_pairs, load_ticker_map, match_by_name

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


# --- F4: unsafe tickers must be rejected at load time -----------------------


def test_rejects_dot_dot_traversal_in_eodhd_ticker(tmp_path):
    p = tmp_path / "traversal.csv"
    p.write_text(
        "eodhd_ticker,fmp_ticker,name\n../../etc/passwd,AAPL,Evil\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=re.escape("../../etc/passwd")):
        load_ticker_map(p)


def test_rejects_path_separator_in_fmp_ticker(tmp_path):
    p = tmp_path / "sep.csv"
    p.write_text(
        "eodhd_ticker,fmp_ticker,name\nAAPL.US,sub/dir,Evil\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=re.escape("sub/dir")):
        load_ticker_map(p)


def test_rejects_backslash_path_separator(tmp_path):
    p = tmp_path / "backslash.csv"
    bs = chr(92)
    p.write_text(
        f"eodhd_ticker,fmp_ticker,name\nAAPL.US,..{bs}win,Evil\n", encoding="utf-8"
    )
    with pytest.raises(ValueError):
        load_ticker_map(p)


def test_rejects_url_significant_characters(tmp_path):
    p = tmp_path / "url.csv"
    p.write_text(
        "eodhd_ticker,fmp_ticker,name\nAAPL.US?x=1,AAPL,Evil\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=re.escape("AAPL.US?x=1")):
        load_ticker_map(p)


@pytest.mark.parametrize("eod,fmp", [
    ("AAPL.US", "AAPL"),
    ("BRK-B", "BRK-B"),
    ("SAP.XETRA", "SAP"),
    ("BRK.B", "BRK.B"),
])
def test_real_world_symbol_formats_still_load(tmp_path, eod, fmp):
    p = tmp_path / "real.csv"
    p.write_text(f"eodhd_ticker,fmp_ticker,name\n{eod},{fmp},Some Co\n", encoding="utf-8")
    tm = load_ticker_map(p)
    assert tm.pairs[0].eodhd_ticker == eod
    assert tm.pairs[0].fmp_ticker == fmp


# --- G2: match_by_name, recovered from git history (src/investunity/tickers.py
# before commit 4834afd) -- one-to-one greedy assignment, deterministic
# tie-breaking. Recovered rather than rewritten; logging of accepted and
# rejected candidates is the one addition, since the earlier review flagged
# the silent loser-drop as a deferred finding. ------------------------------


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


def test_fuzzy_match_is_logged_at_info(caplog):
    with caplog.at_level(logging.INFO, logger="findatapipeline.tickers"):
        match_by_name(["Apple Inc"], ["Apple Inc."], threshold=70)
    assert "Apple Inc" in caplog.text
    assert "Apple Inc." in caplog.text
    assert caplog.records[0].levelname == "INFO"


def test_fuzzy_match_loser_is_logged(caplog):
    # Two lefts competing for one right: "Apple Inc" wins, "Apple Holdings"
    # loses the one-to-one assignment and must still show up in the log --
    # the silent version of this drop is exactly what an earlier review
    # flagged.
    with caplog.at_level(logging.INFO, logger="findatapipeline.tickers"):
        result = match_by_name(
            ["Apple Inc", "Apple Holdings"], ["Apple Inc."], threshold=50
        )
    assert len(result) == 1
    assert "Apple Holdings" in caplog.text
    assert "lost the one-to-one assignment" in caplog.text


# --- G2: fuzzy_match_pairs -- the ticker-map-level wrapper used by both the
# unify() fallback and the dashboard's ticker-mapping view. -----------------


def _tm(pairs):
    return TickerMap([TickerPair(*p) for p in pairs])


def test_fuzzy_match_pairs_ignores_explicit_full_pairs():
    # A row with both tickers filled is already an explicit pair and must
    # never be treated as fuzzy-matching material, however similar its name
    # is to some other row.
    tm = _tm([
        ("AAPL.US", "AAPL", "Apple Inc"),
        ("", "AAPLX", "Apple Inc Duplicate"),
    ])
    out = fuzzy_match_pairs(tm, threshold=50)
    assert "AAPL" not in out["fmp_ticker"].to_list()


def test_fuzzy_match_pairs_pairs_single_sided_rows_by_name():
    tm = _tm([
        ("SAP.XETRA", "", "SAP SE"),
        ("", "SAP", "SAP SE Group"),
    ])
    out = fuzzy_match_pairs(tm, threshold=50)
    assert out.height == 1
    assert out["eodhd_ticker"][0] == "SAP.XETRA"
    assert out["fmp_ticker"][0] == "SAP"
    assert out["score"][0] >= 50


def test_fuzzy_match_pairs_no_candidate_above_threshold_stays_unmatched():
    tm = _tm([
        ("SAP.XETRA", "", "SAP SE"),
        ("", "ZURN", "Zurich Insurance Group"),
    ])
    out = fuzzy_match_pairs(tm, threshold=70)
    assert out.height == 0


def test_fuzzy_match_pairs_flags_low_confidence_scores():
    # threshold=50 -> margin is (50 + 100) / 2 = 75. A score just above the
    # threshold but below the margin must be flagged; a near-perfect score
    # must not.
    tm = _tm([
        ("A.US", "", "Apple Inc"),
        ("", "AC", "Apple Computer"),
        ("B.US", "", "Zurich Insurance"),
        ("", "ZI", "Zurich Insurance Group"),
    ])
    out = fuzzy_match_pairs(tm, threshold=50)
    by_fmp = {row["fmp_ticker"]: row for row in out.to_dicts()}
    assert by_fmp["AC"]["score"] < 75
    assert by_fmp["AC"]["low_confidence"] is True
    assert by_fmp["ZI"]["score"] >= 75
    assert by_fmp["ZI"]["low_confidence"] is False


def test_fuzzy_match_pairs_empty_when_one_side_has_no_single_sided_rows():
    tm = _tm([("AAPL.US", "AAPL", "Apple Inc")])
    out = fuzzy_match_pairs(tm, threshold=50)
    assert out.height == 0
    assert set(out.columns) == {
        "eodhd_ticker", "fmp_ticker", "name_eodhd", "name_fmp", "score", "low_confidence",
    }



def _write_ticker_file(tmp_path, rows: str, name: str = "t.csv"):
    p = tmp_path / name
    p.write_text("eodhd_ticker,fmp_ticker,name\n" + rows, encoding="utf-8")
    return p


def test_duplicate_name_on_unmapped_rows_is_skipped_not_resolved_arbitrarily(tmp_path, caplog):
    # Two eodhd-only rows share a name, so neither can be identified by name.
    # Picking one would merge a company's facts into a different company's
    # row -- exactly what match_by_name's one-to-one guard exists to prevent,
    # except this collapse happened before that guard could run.
    p = _write_ticker_file(
        tmp_path,
        "APLE.US,,Apple Inc\nAAPL.US,,Apple Inc\n,AAPL,Apple Inc\n",
    )
    with caplog.at_level(logging.WARNING, logger="findatapipeline.tickers"):
        out = fuzzy_match_pairs(load_ticker_map(p), 70)
    assert out.height == 0
    assert "Apple Inc" in caplog.text
    assert "cannot be matched by name" in caplog.text


def test_duplicate_name_result_does_not_depend_on_row_order(tmp_path):
    a = _write_ticker_file(
        tmp_path, "APLE.US,,Apple Inc\nAAPL.US,,Apple Inc\n,AAPL,Apple Inc\n", "a.csv"
    )
    b = _write_ticker_file(
        tmp_path, "AAPL.US,,Apple Inc\nAPLE.US,,Apple Inc\n,AAPL,Apple Inc\n", "b.csv"
    )
    assert fuzzy_match_pairs(load_ticker_map(a), 70).equals(
        fuzzy_match_pairs(load_ticker_map(b), 70)
    )


def test_unambiguous_names_still_match_when_another_name_is_ambiguous(tmp_path):
    # The skip must be scoped to the ambiguous name, not disable matching.
    p = _write_ticker_file(
        tmp_path,
        "APLE.US,,Apple Inc\nAAPL.US,,Apple Inc\n,AAPL,Apple Inc\n"
        "SAP.XETRA,,SAP SE\n,SAP,SAP SE\n",
    )
    out = fuzzy_match_pairs(load_ticker_map(p), 70)
    assert out["eodhd_ticker"].to_list() == ["SAP.XETRA"]
    assert out["fmp_ticker"].to_list() == ["SAP"]
