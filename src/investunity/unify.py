"""Harmonize both vendors into one schema and merge them.

Two steps that are worth keeping separate: harmonize renames vendor fields to
internal names; unify picks a winner per fact and pivots to a wide table.
"""
from __future__ import annotations

import logging

import polars as pl

from investunity.mapping import FieldMap
from investunity.normalize import LONG_SCHEMA
from investunity.tickers import TickerMap

log = logging.getLogger(__name__)

# The company-period grain that ties EODHD and FMP facts together.
#
# report_end_date is deliberately excluded from the grain: the two vendors'
# end dates for the same period can differ by a day or two (e.g. EODHD's
# 2023-09-30 vs FMP's 2023-09-29 for the same fiscal year), and keying on it
# would split what should be one unified company-period into two rows, each
# missing the other vendor's fields. Task 8's reconcile module joins on
# exactly this grain.
GRAIN = ["ticker", "period_level", "fiscal_year"]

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
    "internal_name": pl.Utf8,
    "value": pl.Float64,
    "source_vendor": pl.Utf8,
    "report_end_date": pl.Utf8,
}

_WIDE_EMPTY_SCHEMA = {c: LONG_SCHEMA[c] for c in GRAIN} | {
    "report_end_date": LONG_SCHEMA["report_end_date"]
}


def harmonize(long_df: pl.DataFrame, field_map: FieldMap) -> pl.DataFrame:
    """Add internal_name; drop rows whose vendor field is not in the mapping."""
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
    return long_df.join(lookup, on=["vendor", "field"], how="inner")


def canonical_ticker(df: pl.DataFrame, ticker_map: TickerMap) -> pl.DataFrame:
    """Rewrite FMP tickers into the EODHD form so both vendors align.

    An FMP ticker with no mapping entry passes through unchanged -- that is
    correct (we never synthesise a suffix), but it means that ticker will
    coexist as its own, un-unified "company" instead of merging with its
    EODHD counterpart. That failure mode is silent unless logged, so it's
    logged once here, naming the count and up to ten of the tickers.
    """
    if df.height == 0:
        return df
    remap = {p.fmp_ticker: p.eodhd_ticker for p in ticker_map.pairs if p.fmp_ticker}

    unmapped = sorted(
        df.filter((pl.col("vendor") == "fmp") & ~pl.col("ticker").is_in(list(remap)))[
            "ticker"
        ]
        .unique()
        .to_list()
    )
    if unmapped:
        log.info(
            "%d FMP ticker(s) had no entry in the ticker map and passed through "
            "unchanged, so they will not unify with an EODHD counterpart: %s",
            len(unmapped),
            ", ".join(unmapped[:10]),
        )

    return df.with_columns(
        pl.when(pl.col("vendor") == "fmp")
        .then(pl.col("ticker").replace_strict(remap, default=pl.col("ticker")))
        .otherwise(pl.col("ticker"))
        .alias("ticker")
    )


def unify(
    eodhd_long: pl.DataFrame,
    fmp_long: pl.DataFrame,
    field_map: FieldMap,
    ticker_map: TickerMap,
    vendor_priority: tuple[str, ...],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (wide silver table, provenance table)."""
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
    combined = canonical_ticker(combined, ticker_map)
    harmonized = harmonize(combined, field_map)

    # A null value from the priority vendor must not beat a real value from
    # the fallback vendor. normalize() never emits a null value today, but
    # LONG_SCHEMA permits one and nothing here should rely on that silently
    # -- so drop null values before ranking, leaving only real values to
    # compete for each fact.
    harmonized = harmonized.filter(pl.col("value").is_not_null())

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
