"""Harmonize both vendors into one schema and merge them.

Two steps that are worth keeping separate: harmonize renames vendor fields to
internal names; unify picks a winner per fact and pivots to a wide table.
"""
from __future__ import annotations

import logging

import polars as pl

from findatapipeline.mapping import FieldMap
from findatapipeline.normalize import LONG_SCHEMA
from findatapipeline.tickers import TickerMap, fuzzy_match_pairs

log = logging.getLogger(__name__)

# The company-period grain that ties EODHD and FMP facts together.
#
# report_end_date is deliberately excluded from the grain: the two vendors'
# end dates for the same period can differ by a day or two (e.g. EODHD's
# 2023-09-30 vs FMP's 2023-09-29 for the same fiscal year), and keying on it
# would split what should be one unified company-period into two rows, each
# missing the other vendor's fields. reconcile.KEY is derived from this list
# rather than restating it, so the two can never drift apart.
#
# fiscal_period is what makes the grain unique. Excluding report_end_date
# without it left Q1..Q4 of one fiscal_year indistinguishable, and the
# group_by below kept one quarter and discarded the other three in silence.
# It is constant ("FY") for annual rows, so it changes nothing there.
GRAIN = ["ticker", "period_level", "fiscal_year", "fiscal_period"]

# internal_name values that would collide with a grain (or grain-adjacent)
# column name when unify() pivots facts into the wide table.
_RESERVED_INTERNAL_NAMES = set(GRAIN) | {"report_end_date"}

# report_end_date is still carried, but as an attribute rather than a key:
# per-fact in provenance (the date from whichever row won that fact), and
# per-company-period on the wide table (the date from the highest-priority
# vendor present for that period).
PROVENANCE_SCHEMA = {
    "ticker": pl.Utf8,
    "period_level": pl.Utf8,
    "fiscal_year": pl.Int32,
    "fiscal_period": pl.Utf8,
    "internal_name": pl.Utf8,
    "value": pl.Float64,
    "source_vendor": pl.Utf8,
    "report_end_date": pl.Utf8,
}

_WIDE_EMPTY_SCHEMA = {c: LONG_SCHEMA[c] for c in GRAIN} | {
    "report_end_date": LONG_SCHEMA["report_end_date"]
}


# How many distinct names to name in a "dropped" log line before truncating.
_LOG_SAMPLE = 10


def warn_on_collisions(df: pl.DataFrame, key: list[str], logger: logging.Logger) -> None:
    """Warn when a group_by(key).agg(...first()) is about to discard a row.

    fiscal_period_for derives the quarter from the report end month, which
    assumes a quarter ends inside its own calendar quarter. 52/53-week
    filers, and companies that change their fiscal year end, break that
    assumption -- e.g. AMD's FY2022 quarters end 2022-04-02, 2022-07-02,
    2022-10-01 and 2022-12-31, and the last two both derive "Q4". Four
    distinct periods go into unify()/reconcile()'s group_by(GRAIN +
    ["internal_name"]).agg(pl.col("value").first()); three come out, and the
    fourth is discarded with no counter, no log, no error -- unless this
    runs first.

    The collision check is evaluated **per vendor**, not on the combined
    frame. Two different vendors reporting the same period with
    report_end_date a day or two apart is normal drift -- precisely why
    report_end_date was excluded from the grain in the first place -- and
    must never warn, no matter how many rows share the grain. It is only a
    genuine collision when a *single* vendor has two rows sharing `key` that
    disagree on report_end_date: that vendor reported two distinct periods
    which collapsed onto one label, and data is really being discarded.
    Evaluating the combined two-vendor frame conflated these and warned on
    nearly every real company, burying the rare genuine collision under
    routine cross-vendor drift.

    This does not fix the derivation (that needs the quarter keyed off
    ordinal position within the fiscal year, a larger change, out of
    scope here); it only turns the silent discard into a logged one.
    """
    collisions = (
        df.group_by(key + ["vendor"], maintain_order=True)
        .agg(
            pl.col("report_end_date").unique(maintain_order=True).alias("_dates"),
            pl.col("report_end_date").first().alias("_winner"),
        )
        .filter(pl.col("_dates").list.len() > 1)
    )
    if collisions.height == 0:
        return

    examples = [
        "{}/{}/{}/{} ({}): {} -> kept {!r}".format(
            row["ticker"], row["fiscal_year"], row["fiscal_period"], row["internal_name"],
            row["vendor"], sorted(row["_dates"]), row["_winner"],
        )
        for row in collisions.head(_LOG_SAMPLE).to_dicts()
    ]
    logger.warning(
        "%d grain collision(s): single-vendor row(s) sharing (%s) disagreed "
        "on report_end_date -- distinct periods reported by the same vendor "
        "are being collapsed into one row and the rest discarded (showing "
        "up to %d): %s",
        collisions.height, ", ".join(key), _LOG_SAMPLE, "; ".join(examples),
    )


def harmonize(long_df: pl.DataFrame, field_map: FieldMap) -> pl.DataFrame:
    """Add internal_name; drop rows whose vendor field is not in the mapping.

    This inner join is the largest data-discarding operation in the project:
    a real vendor payload carries several hundred fields against a mapping of
    a few dozen, and a vendor renaming a field -- or a typo in mapping.csv --
    makes a column vanish from the unified table. That is precisely the class
    of silent loss this project exists to expose, so the drop is counted and
    the vendor field names are named, the same way normalize() reports what
    it drops and canonical_ticker() reports unmapped tickers.
    """
    if long_df.height == 0:
        return long_df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("internal_name"))

    lookup = pl.DataFrame(
        [
            {"vendor": vendor, "field": row.field_for(vendor), "internal_name": row.internal_name}
            for row in field_map.rows
            for vendor in ("eodhd", "fmp")
            if row.field_for(vendor)
        ],
        schema={"vendor": pl.Utf8, "field": pl.Utf8, "internal_name": pl.Utf8},
    )
    mapped = long_df.join(lookup, on=["vendor", "field"], how="inner")

    dropped = long_df.height - mapped.height
    if dropped:
        unmapped = sorted(
            long_df.join(lookup, on=["vendor", "field"], how="anti")
            .select(pl.concat_str("vendor", pl.lit(":"), "field").alias("vf"))["vf"]
            .unique()
            .to_list()
        )
        log.info(
            "harmonize: dropped_unmapped=%d row(s) across %d vendor field(s) "
            "with no mapping.csv entry (showing up to %d): %s",
            dropped, len(unmapped), _LOG_SAMPLE, ", ".join(unmapped[:_LOG_SAMPLE]),
        )
    return mapped


def canonical_ticker(
    df: pl.DataFrame, ticker_map: TickerMap, fuzzy_threshold: int | None = None
) -> pl.DataFrame:
    """Rewrite FMP tickers into the EODHD form so both vendors align.

    An explicit tickers.csv row always wins: the remap built from full
    pairs is computed first and never overwritten by a fuzzy candidate.

    fuzzy_threshold is the fallback, not the primary path -- it only ever
    applies to an FMP ticker with no explicit mapping entry, and only when
    the caller passes a threshold at all. None (the default) disables it
    entirely, which is what every caller that predates this fallback still
    gets: unify() and reconcile() are the only callers, and both now read
    the threshold from Settings rather than hardcoding one.

    An FMP ticker that fuzzy matching cannot rescue -- because no candidate
    scored above the threshold, or because neither vendor's row in
    tickers.csv carries a name to match on -- passes through unchanged,
    same as before: it never synthesises a suffix, and that ticker will
    coexist as its own, un-unified "company". That failure mode is silent
    unless logged, so it's logged here, naming the count and up to ten of
    the tickers, same as always.
    """
    if df.height == 0:
        return df
    remap = {p.fmp_ticker: p.eodhd_ticker for p in ticker_map.pairs if p.fmp_ticker and p.eodhd_ticker}

    unmapped = sorted(
        df.filter((pl.col("vendor") == "fmp") & ~pl.col("ticker").is_in(list(remap)))[
            "ticker"
        ]
        .unique()
        .to_list()
    )

    if fuzzy_threshold is not None and unmapped:
        fuzzy = fuzzy_match_pairs(ticker_map, fuzzy_threshold)
        fuzzy_remap = {
            row["fmp_ticker"]: row["eodhd_ticker"]
            for row in fuzzy.to_dicts()
            if row["fmp_ticker"] in unmapped
        }
        if fuzzy_remap:
            log.info(
                "%d FMP ticker(s) matched an EODHD counterpart by company name "
                "(fuzzy fallback, threshold=%d), showing up to %d: %s",
                len(fuzzy_remap), fuzzy_threshold, _LOG_SAMPLE,
                ", ".join(f"{fmp}->{eod}" for fmp, eod in list(sorted(fuzzy_remap.items()))[:_LOG_SAMPLE]),
            )
        # Explicit pairs were computed first and are never overwritten: a
        # fuzzy candidate can only fill a key remap does not already have.
        remap = {**fuzzy_remap, **remap}
        unmapped = sorted(set(unmapped) - set(fuzzy_remap))

    if unmapped:
        log.info(
            "%d FMP ticker(s) had no entry in the ticker map and passed through "
            "unchanged, so they will not unify with an EODHD counterpart: %s",
            len(unmapped),
            ", ".join(unmapped[:_LOG_SAMPLE]),
        )

    return df.with_columns(
        pl.when(pl.col("vendor") == "fmp")
        .then(pl.col("ticker").replace_strict(remap, default=pl.col("ticker")))
        .otherwise(pl.col("ticker"))
        .alias("ticker")
    )


def prepare(
    long_df: pl.DataFrame,
    field_map: FieldMap,
    ticker_map: TickerMap,
    fuzzy_threshold: int | None = None,
) -> pl.DataFrame:
    """Long-form vendor rows, ready to be keyed on the grain.

    Canonicalise the ticker, attach internal_name, then drop null values.
    unify() and reconcile() both need exactly this and previously each
    carried its own copy, comment included.

    The null filter matters to both: a null value from the priority vendor
    must not beat a real value from the fallback vendor in unify(), and must
    not be reported as that vendor "having" a fact in reconcile(). normalize()
    never emits a null value today, but LONG_SCHEMA permits one and neither
    caller should rely on that silently.
    """
    harmonized = harmonize(
        canonical_ticker(long_df.select(list(LONG_SCHEMA)), ticker_map, fuzzy_threshold), field_map
    )
    return harmonized.filter(pl.col("value").is_not_null())


def unify(
    eodhd_long: pl.DataFrame,
    fmp_long: pl.DataFrame,
    field_map: FieldMap,
    ticker_map: TickerMap,
    vendor_priority: tuple[str, ...],
    fuzzy_threshold: int | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (wide silver table, provenance table).

    fuzzy_threshold, when given, lets an FMP ticker with no explicit
    tickers.csv entry still unify with its EODHD counterpart via a
    company-name match -- see canonical_ticker(). Omitting it (the default)
    reproduces the exact pre-fallback behaviour.
    """
    for name in field_map.internal_names():
        if name in _RESERVED_INTERNAL_NAMES:
            raise ValueError(
                f"mapping internal_name {name!r} collides with a grain column "
                f"({sorted(_RESERVED_INTERNAL_NAMES)}); the pivot in unify() "
                "would produce a duplicate column name. Rename it in mapping.csv."
            )

    frames = [f for f in (eodhd_long, fmp_long) if f.height > 0]
    if not frames:
        return (
            pl.DataFrame(schema=_WIDE_EMPTY_SCHEMA),
            pl.DataFrame(schema=PROVENANCE_SCHEMA),
        )

    combined = pl.concat([f.select(list(LONG_SCHEMA)) for f in frames])
    harmonized = prepare(combined, field_map, ticker_map, fuzzy_threshold)

    if harmonized.height == 0:
        return (
            pl.DataFrame(schema=_WIDE_EMPTY_SCHEMA),
            pl.DataFrame(schema=PROVENANCE_SCHEMA),
        )

    # Lower rank wins. Sorting by rank and taking the first row per fact
    # implements "EODHD primary, FMP fallback" without special-casing either.
    # maintain_order=True keeps the sort itself deterministic; without it,
    # same-vendor duplicate rows within a group tie-break arbitrarily.
    rank = {vendor: i for i, vendor in enumerate(vendor_priority)}
    ranked = harmonized.with_columns(
        pl.col("vendor").replace_strict(rank, default=99, return_dtype=pl.Int64).alias("_rank")
    ).sort("_rank", maintain_order=True)

    warn_on_collisions(ranked, GRAIN + ["internal_name"], log)

    provenance = (
        ranked.group_by(GRAIN + ["internal_name"], maintain_order=True)
        .agg(
            [
                pl.col("value").first().alias("value"),
                pl.col("vendor").first().alias("source_vendor"),
                pl.col("report_end_date").first().alias("report_end_date"),
            ]
        )
        .select(list(PROVENANCE_SCHEMA))
    )

    # The wide table's report_end_date is not tied to any single fact: it's
    # the date from the highest-priority vendor present for the
    # company-period as a whole, picked the same way (rank, then first) as
    # any individual fact is -- deterministic and consistent with how
    # values are chosen.
    grain_dates = ranked.group_by(GRAIN, maintain_order=True).agg(
        pl.col("report_end_date").first().alias("report_end_date")
    )

    wide = (
        provenance.pivot(values="value", index=GRAIN, on="internal_name", aggregate_function="first")
        .join(grain_dates, on=GRAIN, how="left")
        .sort(GRAIN)
    )
    fact_columns = [c for c in wide.columns if c not in GRAIN and c != "report_end_date"]
    wide = wide.select(GRAIN + ["report_end_date"] + fact_columns)

    return wide, provenance
