"""Harmonize both vendors into one schema and merge them.

Two steps that are worth keeping separate: harmonize renames vendor fields to
internal names; unify picks a winner per fact and pivots to a wide table.
"""
from __future__ import annotations

import polars as pl

from investunity.mapping import FieldMap
from investunity.normalize import LONG_SCHEMA
from investunity.tickers import TickerMap

GRAIN = ["ticker", "period_level", "fiscal_year", "report_end_date"]

PROVENANCE_SCHEMA = {
    "ticker": pl.Utf8,
    "period_level": pl.Utf8,
    "fiscal_year": pl.Int32,
    "report_end_date": pl.Utf8,
    "internal_name": pl.Utf8,
    "value": pl.Float64,
    "source_vendor": pl.Utf8,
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
    """Rewrite FMP tickers into the EODHD form so both vendors align."""
    if df.height == 0:
        return df
    remap = {p.fmp_ticker: p.eodhd_ticker for p in ticker_map.pairs if p.fmp_ticker}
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
    vendor_priority: tuple[str, ...] = ("eodhd", "fmp"),
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (wide silver table, provenance table)."""
    frames = [f for f in (eodhd_long, fmp_long) if f.height > 0]
    if not frames:
        return (
            pl.DataFrame(schema={c: LONG_SCHEMA[c] for c in GRAIN}),
            pl.DataFrame(schema=PROVENANCE_SCHEMA),
        )

    combined = pl.concat([f.select(list(LONG_SCHEMA)) for f in frames])
    combined = canonical_ticker(combined, ticker_map)
    harmonized = harmonize(combined, field_map)

    if harmonized.height == 0:
        return (
            pl.DataFrame(schema={c: LONG_SCHEMA[c] for c in GRAIN}),
            pl.DataFrame(schema=PROVENANCE_SCHEMA),
        )

    # Lower rank wins. Sorting by rank and taking the first row per fact
    # implements "EODHD primary, FMP fallback" without special-casing either.
    rank = {vendor: i for i, vendor in enumerate(vendor_priority)}
    provenance = (
        harmonized
        .with_columns(pl.col("vendor").replace_strict(rank, default=99, return_dtype=pl.Int64).alias("_rank"))
        .sort("_rank")
        .group_by(GRAIN + ["internal_name"], maintain_order=True)
        .agg([
            pl.col("value").first().alias("value"),
            pl.col("vendor").first().alias("source_vendor"),
        ])
        .select(list(PROVENANCE_SCHEMA))
    )

    wide = provenance.pivot(
        values="value", index=GRAIN, on="internal_name", aggregate_function="first"
    ).sort(GRAIN)

    return wide, provenance
