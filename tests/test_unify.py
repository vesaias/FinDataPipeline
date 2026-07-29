import logging

import polars as pl
import pytest

from findatapipeline.mapping import FieldMap, MappingRow
from findatapipeline.tickers import TickerMap, TickerPair
from findatapipeline.unify import GRAIN, canonical_ticker, harmonize, unify
from findatapipeline.normalize import LONG_SCHEMA, fiscal_period_for


@pytest.fixture
def field_map():
    return FieldMap([
        MappingRow("cfo", "totalCashFromOperatingActivities", "netCashProvidedByOperatingActivities"),
        MappingRow("revenue", "totalRevenue", "revenue"),
        MappingRow("equity", "", "totalEquity"),
    ])


@pytest.fixture
def ticker_map():
    return TickerMap([TickerPair("AAPL.US", "AAPL", "Apple Inc")])


def long_frame(rows):
    """Build a long-form frame, deriving fiscal_period the way normalize does.

    Tests state the interesting columns and let fiscal_period follow from
    period_level and report_end_date, exactly as both normalizers do -- a
    test that hand-typed it could disagree with production and still pass.
    """
    filled = [
        {**r, "fiscal_period": r.get("fiscal_period")
         or fiscal_period_for(r["period_level"], r["report_end_date"])}
        for r in rows
    ]
    return pl.DataFrame(filled, schema=LONG_SCHEMA)


@pytest.fixture
def eodhd_long():
    return long_frame([
        {"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "totalRevenue", "value": 383285.0},
        {"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "unmappedThing", "value": 1.0},
    ])


@pytest.fixture
def fmp_long():
    return long_frame([
        {"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "revenue", "value": 383285.0},
        {"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "totalEquity", "value": 62146.0},
    ])


def test_harmonize_adds_internal_name(eodhd_long, field_map):
    out = harmonize(eodhd_long, field_map)
    assert "internal_name" in out.columns
    assert set(out["internal_name"].to_list()) == {"revenue"}


def test_harmonize_drops_unmapped_fields(eodhd_long, field_map):
    out = harmonize(eodhd_long, field_map)
    assert "unmappedThing" not in set(out["field"].to_list())


def test_harmonize_collapses_vendor_names(eodhd_long, fmp_long, field_map):
    a = harmonize(eodhd_long, field_map)
    b = harmonize(fmp_long, field_map)
    assert "revenue" in a["internal_name"].to_list()
    assert "revenue" in b["internal_name"].to_list()


def test_unify_produces_one_row_per_company_period(eodhd_long, fmp_long, field_map, ticker_map):
    wide, _ = unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 1
    assert wide["ticker"][0] == "AAPL.US"
    assert wide["fiscal_year"][0] == 2023


def test_unify_maps_fmp_ticker_to_eodhd_form(eodhd_long, fmp_long, field_map, ticker_map):
    wide, _ = unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide["ticker"].unique().to_list() == ["AAPL.US"]


def test_unify_fills_gaps_from_secondary_vendor(eodhd_long, fmp_long, field_map, ticker_map):
    # equity exists only at FMP -- it must survive into the unified table.
    wide, _ = unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide["equity"][0] == 62146.0


def test_vendor_priority_decides_the_winner(field_map, ticker_map):
    eod = long_frame([{"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "totalRevenue", "value": 100.0}])
    fmp = long_frame([{"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "revenue", "value": 200.0}])
    eod_first, _ = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    fmp_first, _ = unify(eod, fmp, field_map, ticker_map, ("fmp", "eodhd"))
    assert eod_first["revenue"][0] == 100.0
    assert fmp_first["revenue"][0] == 200.0


def test_provenance_records_the_source_vendor(eodhd_long, fmp_long, field_map, ticker_map):
    _, prov = unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    rev = prov.filter(pl.col("internal_name") == "revenue")
    assert rev["source_vendor"][0] == "eodhd"
    eq = prov.filter(pl.col("internal_name") == "equity")
    assert eq["source_vendor"][0] == "fmp"


def test_unify_handles_one_empty_vendor(eodhd_long, field_map, ticker_map):
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    wide, _ = unify(eodhd_long, empty, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 1
    assert wide["revenue"][0] == 383285.0


def test_unify_handles_both_empty(field_map, ticker_map):
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    wide, prov = unify(empty, empty, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 0
    assert prov.height == 0


# --- Finding 1: GRAIN must not include report_end_date ---------------------

def test_unify_merges_facts_with_differing_report_end_dates(field_map, ticker_map):
    # EODHD and FMP report the same fiscal period with end dates a day
    # apart -- this must still produce one merged company-period row, not
    # two rows each missing the other vendor's fields.
    eod = long_frame([{"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "totalRevenue", "value": 383285.0}])
    fmp = long_frame([{"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-29",
                       "field": "totalEquity", "value": 62146.0}])
    wide, _ = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 1
    assert wide["revenue"][0] == 383285.0
    assert wide["equity"][0] == 62146.0
    assert wide["report_end_date"][0] == "2023-09-30"


# --- Finding 2: a null value from the priority vendor must not win --------

def test_null_value_from_priority_vendor_does_not_beat_real_fallback(field_map, ticker_map):
    eod = long_frame([{"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "totalRevenue", "value": None}])
    fmp = long_frame([{"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "revenue", "value": 200.0}])
    wide, prov = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide["revenue"][0] == 200.0
    rev = prov.filter(pl.col("internal_name") == "revenue")
    assert rev["source_vendor"][0] == "fmp"


# --- I1: the unmapped-field drop must be counted, not silent --------------


def test_harmonize_logs_the_fields_it_drops(eodhd_long, field_map, caplog):
    with caplog.at_level(logging.INFO, logger="findatapipeline.unify"):
        harmonize(eodhd_long, field_map)
    assert "dropped_unmapped=1" in caplog.text
    # The vendor field name must be named, so a mapping.csv typo or a vendor
    # rename is diagnosable from the log alone.
    assert "eodhd:unmappedThing" in caplog.text


def test_harmonize_is_silent_when_nothing_is_dropped(fmp_long, field_map, caplog):
    with caplog.at_level(logging.INFO, logger="findatapipeline.unify"):
        harmonize(fmp_long, field_map)
    assert "dropped_unmapped" not in caplog.text


def test_unify_reports_dropped_fields_through_prepare(eodhd_long, fmp_long, field_map,
                                                      ticker_map, caplog):
    with caplog.at_level(logging.INFO, logger="findatapipeline.unify"):
        unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    assert "dropped_unmapped=1" in caplog.text


# --- Finding 3: an unmapped FMP ticker must be logged, not silent ---------

def test_unmapped_fmp_ticker_is_logged(field_map, ticker_map, caplog):
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    fmp = long_frame([{"ticker": "UNKNOWN", "vendor": "fmp", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "revenue", "value": 100.0}])
    with caplog.at_level(logging.INFO, logger="findatapipeline.unify"):
        unify(empty, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    assert "UNKNOWN" in caplog.text


# --- Finding 4: an internal_name colliding with a grain column must fail --

def test_internal_name_colliding_with_grain_column_raises(ticker_map):
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    bad_map = FieldMap([MappingRow("ticker", "someEodField", "someFmpField")])
    with pytest.raises(ValueError, match="ticker"):
        unify(empty, empty, bad_map, ticker_map, ("eodhd", "fmp"))


# --- C2: quarters of one fiscal year must not collapse into one row -------


def _quarter_rows(vendor, ticker, eod_field, end_dates_and_values):
    return [
        {"ticker": ticker, "vendor": vendor, "period_level": "quarterly",
         "fiscal_year": int(end_date[:4]), "report_end_date": end_date,
         "field": eod_field, "value": value}
        for end_date, value in end_dates_and_values
    ]


def test_two_quarters_of_one_fiscal_year_survive_as_separate_rows(field_map, ticker_map):
    # Both quarters end in calendar 2024 and are therefore the same
    # (ticker, period_level, fiscal_year). With fiscal_year as the only
    # period discriminator the group_by kept one and silently discarded the
    # other; both must now survive, carrying their own values.
    eod = long_frame(_quarter_rows(
        "eodhd", "AAPL.US", "totalRevenue",
        [("2024-03-30", 90753.0), ("2024-06-29", 85777.0)],
    ))
    fmp = long_frame(_quarter_rows(
        "fmp", "AAPL", "revenue",
        [("2024-03-30", 90753.0), ("2024-06-29", 85777.0)],
    ))
    wide, prov = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))

    assert wide.height == 2
    assert wide["fiscal_period"].to_list() == ["Q1", "Q2"]
    assert wide["revenue"].to_list() == [90753.0, 85777.0]

    # And the grain really is unique now, not merely wider.
    assert wide.select(GRAIN).n_unique() == wide.height
    assert prov.select(GRAIN + ["internal_name"]).n_unique() == prov.height


def test_all_four_quarters_of_one_year_survive(field_map, ticker_map):
    eod = long_frame(_quarter_rows(
        "eodhd", "AAPL.US", "totalRevenue",
        [("2024-03-31", 1.0), ("2024-06-30", 2.0), ("2024-09-30", 3.0), ("2024-12-31", 4.0)],
    ))
    wide, _ = unify(eod, pl.DataFrame(schema=LONG_SCHEMA), field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 4
    assert wide["fiscal_period"].to_list() == ["Q1", "Q2", "Q3", "Q4"]
    assert wide["revenue"].to_list() == [1.0, 2.0, 3.0, 4.0]


def test_quarters_pair_across_vendors_despite_differing_vendor_labels(field_map, ticker_map):
    # Apple's fiscal year starts in October, so FMP calls the quarter ending
    # 2024-06-29 "Q3" while EODHD supplies no label at all. fiscal_period is
    # derived from the end month on both sides precisely so the same real
    # period still pairs up: one row, both vendors' fields present.
    eod = long_frame(_quarter_rows("eodhd", "AAPL.US", "totalRevenue", [("2024-06-29", 85777.0)]))
    fmp = long_frame(_quarter_rows("fmp", "AAPL", "totalEquity", [("2024-06-30", 66708.0)]))
    wide, _ = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    assert wide.height == 1
    assert wide["fiscal_period"][0] == "Q2"
    assert wide["revenue"][0] == 85777.0
    assert wide["equity"][0] == 66708.0


def test_annual_behaviour_is_unchanged_by_fiscal_period(field_map, ticker_map):
    # Annual rows all carry the same constant fiscal_period, so adding it to
    # the grain cannot change how they group. Two fiscal years in, two rows
    # out, each still merging both vendors -- and dropping the new column
    # reproduces the pre-change table exactly.
    eod = long_frame([
        {"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "totalRevenue", "value": 383285.0},
        {"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
         "fiscal_year": 2022, "report_end_date": "2022-09-30",
         "field": "totalRevenue", "value": 394328.0},
    ])
    fmp = long_frame([
        {"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
         "fiscal_year": 2023, "report_end_date": "2023-09-30",
         "field": "totalEquity", "value": 62146.0},
        {"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
         "fiscal_year": 2022, "report_end_date": "2022-09-30",
         "field": "totalEquity", "value": 50672.0},
    ])
    wide, prov = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))

    assert wide["fiscal_period"].unique().to_list() == ["FY"]
    legacy = wide.drop("fiscal_period")
    assert legacy.columns == ["ticker", "period_level", "fiscal_year", "report_end_date",
                              "revenue", "equity"]
    assert legacy.to_dicts() == [
        {"ticker": "AAPL.US", "period_level": "annual", "fiscal_year": 2022,
         "report_end_date": "2022-09-30", "revenue": 394328.0, "equity": 50672.0},
        {"ticker": "AAPL.US", "period_level": "annual", "fiscal_year": 2023,
         "report_end_date": "2023-09-30", "revenue": 383285.0, "equity": 62146.0},
    ]
    assert prov["fiscal_period"].unique().to_list() == ["FY"]


# --- Finding 7: harmonize's empty-frame branch, exercised directly --------

def test_harmonize_handles_empty_frame(field_map, eodhd_long):
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    out_empty = harmonize(empty, field_map)
    out_nonempty = harmonize(eodhd_long, field_map)
    assert out_empty.height == 0
    assert out_empty.schema == out_nonempty.schema


# --- collision counter: a genuine grain collision must be logged, loudly --

def test_grain_collision_is_logged(field_map, ticker_map, caplog):
    # AMD's real FY2022 quarter end dates. fiscal_period_for derives the
    # quarter from the report end month, which assumes a quarter ends
    # inside its own calendar quarter -- true for calendar-aligned filers,
    # false for AMD's 52/53-week calendar. 2022-10-01 and 2022-12-31 both
    # derive "Q4": four distinct periods go into unify(), and without this
    # warning the December quarter would vanish with no trace.
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    amd = long_frame(_quarter_rows(
        "eodhd", "AMD.US", "totalRevenue",
        [
            ("2022-04-02", 1135.0),
            ("2022-07-02", 1323.0),
            ("2022-10-01", 1670.0),
            ("2022-12-31", 1183.0),
        ],
    ))
    with caplog.at_level(logging.WARNING, logger="findatapipeline.unify"):
        wide, _ = unify(amd, empty, field_map, ticker_map, ("eodhd", "fmp"))

    # The collision is not fixed here -- only made visible. The December
    # quarter is still collapsed into the October one.
    assert wide.height == 3
    assert "AMD.US" in caplog.text
    assert "2022-10-01" in caplog.text
    assert "2022-12-31" in caplog.text
    assert caplog.records[0].levelname == "WARNING"


def test_no_collision_warning_for_calendar_aligned_quarters(field_map, ticker_map, caplog):
    # The regression guard that matters most: an ordinary calendar-aligned
    # company must never trip this warning. A false positive on every
    # normal filer would be worse than the silent discard it replaces.
    eod = long_frame(_quarter_rows(
        "eodhd", "AAPL.US", "totalRevenue",
        [("2024-03-31", 1.0), ("2024-06-30", 2.0), ("2024-09-30", 3.0), ("2024-12-31", 4.0)],
    ))
    empty = pl.DataFrame(schema=LONG_SCHEMA)
    with caplog.at_level(logging.WARNING, logger="findatapipeline.unify"):
        unify(eod, empty, field_map, ticker_map, ("eodhd", "fmp"))
    assert "collision" not in caplog.text


def test_no_collision_warning_when_vendors_agree_on_report_end_date(
    eodhd_long, fmp_long, field_map, ticker_map, caplog
):
    # Two vendors reporting the same period with the same report_end_date
    # is normal priority resolution, not a collision -- it must stay silent.
    with caplog.at_level(logging.WARNING, logger="findatapipeline.unify"):
        unify(eodhd_long, fmp_long, field_map, ticker_map, ("eodhd", "fmp"))
    assert "collision" not in caplog.text


# --- F1: warn_on_collisions must evaluate collisions per vendor, not on ----
# --- the combined two-vendor frame -----------------------------------------


def test_no_warning_for_cross_vendor_drift_one_day_apart(field_map, ticker_map, caplog):
    # EODHD and FMP reporting the same period a day apart is exactly the
    # drift that motivated removing report_end_date from the grain -- it
    # must never warn, however the collision check is implemented.
    eod = long_frame([{"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "totalRevenue", "value": 383285.0}])
    fmp = long_frame([{"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-29",
                       "field": "revenue", "value": 383285.0}])
    with caplog.at_level(logging.WARNING, logger="findatapipeline.unify"):
        unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    assert "collision" not in caplog.text


def test_single_vendor_collision_inside_two_vendor_frame_warns_only_about_it(
    field_map, ticker_map, caplog
):
    # The mixed case that distinguishes a per-vendor check from a
    # combined-frame check: AMD's real FY2022 quarters give EODHD a genuine
    # same-vendor collision on Q4 (2022-10-01 vs 2022-12-31), while AAPL's
    # ordinary FY2023 annual figure drifts by a day across vendors in the
    # very same frame. Only the real collision may be reported; the drifting
    # pair must not appear anywhere in the warning.
    eod = long_frame(
        _quarter_rows(
            "eodhd", "AMD.US", "totalRevenue",
            [
                ("2022-04-02", 1135.0),
                ("2022-07-02", 1323.0),
                ("2022-10-01", 1670.0),
                ("2022-12-31", 1183.0),
            ],
        )
        + [{"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
            "fiscal_year": 2023, "report_end_date": "2023-09-30",
            "field": "totalRevenue", "value": 383285.0}]
    )
    fmp = long_frame([{"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-29",
                       "field": "revenue", "value": 383285.0}])
    with caplog.at_level(logging.WARNING, logger="findatapipeline.unify"):
        wide, _ = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))

    assert "AMD.US" in caplog.text
    assert "2022-10-01" in caplog.text
    assert "2022-12-31" in caplog.text
    # The drifting AAPL pair must be entirely absent from the warning.
    assert "2023-09-29" not in caplog.text
    assert "AAPL.US" not in caplog.text
    # And the merge itself still produced one row for the drifting period.
    aapl_rows = wide.filter(pl.col("ticker") == "AAPL.US")
    assert aapl_rows.height == 1


def test_no_warning_for_calendar_aligned_quarters_across_two_vendors(
    field_map, ticker_map, caplog
):
    # Same regression guard as the single-vendor version, but with both
    # vendors present and drifting by a day on every quarter -- an ordinary
    # calendar-aligned company covered by both vendors must never warn.
    eod = long_frame(_quarter_rows(
        "eodhd", "AAPL.US", "totalRevenue",
        [("2024-03-31", 1.0), ("2024-06-30", 2.0), ("2024-09-30", 3.0), ("2024-12-31", 4.0)],
    ))
    fmp = long_frame(_quarter_rows(
        "fmp", "AAPL", "revenue",
        [("2024-03-30", 1.0), ("2024-06-29", 2.0), ("2024-09-29", 3.0), ("2024-12-30", 4.0)],
    ))
    with caplog.at_level(logging.WARNING, logger="findatapipeline.unify"):
        unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    assert "collision" not in caplog.text


# --- G2: the fuzzy name-matching fallback, wired in at canonical_ticker ----


def _fmp_row(ticker, value=100.0):
    return long_frame([{"ticker": ticker, "vendor": "fmp", "period_level": "annual",
                        "fiscal_year": 2023, "report_end_date": "2023-09-30",
                        "field": "revenue", "value": value}])


def test_fuzzy_threshold_none_disables_the_fallback_entirely():
    # The default -- every caller that predates the fallback must see the
    # exact old behaviour: an unmapped ticker passes through unchanged.
    ticker_map = TickerMap([TickerPair("AAPI.US", "", "Apple Inc")])
    out = canonical_ticker(_fmp_row("AAPLZ"), ticker_map)
    assert out["ticker"][0] == "AAPLZ"


def test_explicit_pair_is_never_overridden_by_a_fuzzy_candidate():
    ticker_map = TickerMap([
        TickerPair("AAPL.US", "AAPL", "Apple Inc"),   # explicit full pair
        TickerPair("AAPI.US", "", "Apple Inc"),        # single-sided, same name
        TickerPair("", "AAPLX", "Apple Inc"),          # single-sided, unmapped ticker
    ])
    df = pl.concat([_fmp_row("AAPL"), _fmp_row("AAPLX")])
    out = canonical_ticker(df, ticker_map, fuzzy_threshold=50)

    by_ticker = dict(zip(df["ticker"].to_list(), out["ticker"].to_list()))
    # AAPL has an explicit mapping to AAPL.US and must keep it, even though
    # AAPI.US is an equally good (identical) name match.
    assert by_ticker["AAPL"] == "AAPL.US"
    # AAPLX has no explicit mapping, so it falls back to the fuzzy match.
    assert by_ticker["AAPLX"] == "AAPI.US"


def test_unmapped_ticker_with_close_name_match_is_paired_and_logged(caplog):
    ticker_map = TickerMap([
        TickerPair("SAP.XETRA", "", "SAP SE"),
        TickerPair("", "SAP", "SAP SE Group"),
    ])
    with caplog.at_level(logging.INFO, logger="findatapipeline.unify"):
        out = canonical_ticker(_fmp_row("SAP"), ticker_map, fuzzy_threshold=50)

    assert out["ticker"][0] == "SAP.XETRA"
    assert "fuzzy fallback" in caplog.text
    assert "SAP->SAP.XETRA" in caplog.text


def test_unmapped_ticker_with_no_candidate_above_threshold_stays_unmatched():
    ticker_map = TickerMap([
        TickerPair("SAP.XETRA", "", "SAP SE"),
        TickerPair("", "ZURN", "Zurich Insurance Group"),
    ])
    out = canonical_ticker(_fmp_row("ZURN"), ticker_map, fuzzy_threshold=70)
    # No forced pairing: the ticker passes through exactly as it arrived.
    assert out["ticker"][0] == "ZURN"


def test_unify_wires_the_fuzzy_fallback_through_to_the_merged_table(field_map):
    # End-to-end: an FMP ticker unify() would otherwise leave un-unified
    # merges with its EODHD counterpart once a threshold is supplied.
    ticker_map = TickerMap([
        TickerPair("AAPL.US", "", "Apple Inc"),
        TickerPair("", "AAPL", "Apple Incorporated"),
    ])
    eod = long_frame([{"ticker": "AAPL.US", "vendor": "eodhd", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "totalRevenue", "value": 383285.0}])
    fmp = long_frame([{"ticker": "AAPL", "vendor": "fmp", "period_level": "annual",
                       "fiscal_year": 2023, "report_end_date": "2023-09-30",
                       "field": "revenue", "value": 383285.0}])

    without_fuzzy, _ = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"))
    with_fuzzy, _ = unify(eod, fmp, field_map, ticker_map, ("eodhd", "fmp"), fuzzy_threshold=50)

    # Without the fallback the two tickers never unify -- two rows, one
    # missing the other vendor's field entirely.
    assert without_fuzzy.height == 2
    # With it, the same real company merges into one row with both fields.
    assert with_fuzzy.height == 1
    assert with_fuzzy["ticker"][0] == "AAPL.US"
    assert with_fuzzy["revenue"][0] == 383285.0
