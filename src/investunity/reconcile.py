"""Compare the two vendors fact by fact.

This is the module that justifies the project: given the same company, year,
and field from two independent sources, do they agree?
"""
from __future__ import annotations

import polars as pl

from investunity.mapping import FieldMap
from investunity.normalize import LONG_SCHEMA
from investunity.tickers import TickerMap
from investunity.unify import canonical_ticker, harmonize

KEY = ["ticker", "period_level", "fiscal_year", "internal_name"]

RECONCILE_SCHEMA = {
    "ticker": pl.Utf8,
    "period_level": pl.Utf8,
    "fiscal_year": pl.Int32,
    "internal_name": pl.Utf8,
    "eod_value": pl.Float64,
    "fmp_value": pl.Float64,
    "status": pl.Utf8,
    "rel_diff": pl.Float64,
}


def _side(df: pl.DataFrame, field_map: FieldMap, ticker_map: TickerMap, alias: str) -> pl.DataFrame:
    if df.height == 0:
        return pl.DataFrame(schema={**{k: RECONCILE_SCHEMA[k] for k in KEY}, alias: pl.Float64})
    out = harmonize(canonical_ticker(df.select(list(LONG_SCHEMA)), ticker_map), field_map)
    # harmonize() no longer drops null-value rows itself (that filter now
    # lives in unify(), which this module does not call). A null value from
    # a vendor must still be treated as "this vendor has no fact here" --
    # otherwise it would survive into the join as a real row with a null
    # eod_value/fmp_value, producing a misleading eod_only/fmp_only status
    # for a vendor that doesn't actually have the value either. Filter here
    # the same way unify() does, for the same reason.
    out = out.filter(pl.col("value").is_not_null())
    if out.height == 0:
        return pl.DataFrame(schema={**{k: RECONCILE_SCHEMA[k] for k in KEY}, alias: pl.Float64})
    return (
        out.group_by(KEY, maintain_order=True)
        .agg(pl.col("value").first().alias(alias))
    )


def reconcile(
    eodhd_long: pl.DataFrame,
    fmp_long: pl.DataFrame,
    field_map: FieldMap,
    ticker_map: TickerMap,
    rel_diff_threshold: float = 0.01,
) -> pl.DataFrame:
    """One row per (ticker, period, field) seen by at least one vendor."""
    left = _side(eodhd_long, field_map, ticker_map, "eod_value")
    right = _side(fmp_long, field_map, ticker_map, "fmp_value")

    if left.height == 0 and right.height == 0:
        return pl.DataFrame(schema=RECONCILE_SCHEMA)

    joined = left.join(right, on=KEY, how="full", coalesce=True)

    # Relative difference against the larger magnitude, so it is symmetric and
    # safe when one side is zero. Both zero yields 0.0, not a division error.
    denom = pl.max_horizontal(pl.col("eod_value").abs(), pl.col("fmp_value").abs())
    rel_diff = (
        pl.when(denom == 0)
        .then(pl.lit(0.0))
        .otherwise((pl.col("eod_value") - pl.col("fmp_value")).abs() / denom)
    )

    return (
        joined
        .with_columns(
            pl.when(pl.col("eod_value").is_not_null() & pl.col("fmp_value").is_not_null())
            .then(rel_diff)
            .otherwise(None)
            .alias("rel_diff")
        )
        .with_columns(
            pl.when(pl.col("eod_value").is_null())
            .then(pl.lit("fmp_only"))
            .when(pl.col("fmp_value").is_null())
            .then(pl.lit("eod_only"))
            .when(pl.col("rel_diff") <= rel_diff_threshold)
            .then(pl.lit("agree"))
            .otherwise(pl.lit("disagree"))
            .alias("status")
        )
        .select(list(RECONCILE_SCHEMA))
        .sort(KEY)
    )


def summarize_coverage(recon: pl.DataFrame) -> pl.DataFrame:
    """Row count per field per status -- the coverage view's source."""
    if recon.height == 0:
        return pl.DataFrame(schema={"internal_name": pl.Utf8, "status": pl.Utf8, "n": pl.UInt32})
    return (
        recon.group_by(["internal_name", "status"])
        .agg(pl.len().alias("n"))
        .sort(["internal_name", "status"])
    )


def summarize_disagreements(recon: pl.DataFrame, top_n: int = 100) -> pl.DataFrame:
    """The worst vendor disagreements, largest relative difference first."""
    if recon.height == 0:
        return pl.DataFrame(schema=RECONCILE_SCHEMA)
    return (
        recon.filter(pl.col("status") == "disagree")
        .sort("rel_diff", descending=True)
        .head(top_n)
    )


FALLBACK_BY_VENDOR_SCHEMA = {"source_vendor": pl.Utf8, "n": pl.UInt32}
FALLBACK_BY_FIELD_SCHEMA = {"internal_name": pl.Utf8, "source_vendor": pl.Utf8, "n": pl.UInt32}


def summarize_fallback(provenance: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """How often each vendor supplied a fact -- the vendor-fallback view's source.

    Returns (by_vendor, by_field): by_vendor is the coarse total per source
    vendor (drives the pie chart); by_field breaks the same counts down per
    internal_name as well (drives the detail table). Kept here rather than
    in the view so the dashboard never runs a group_by of its own.
    """
    if provenance.height == 0:
        return (
            pl.DataFrame(schema=FALLBACK_BY_VENDOR_SCHEMA),
            pl.DataFrame(schema=FALLBACK_BY_FIELD_SCHEMA),
        )
    by_vendor = (
        provenance.group_by("source_vendor")
        .agg(pl.len().alias("n"))
        .sort("source_vendor")
    )
    by_field = (
        provenance.group_by(["internal_name", "source_vendor"])
        .agg(pl.len().alias("n"))
        .sort(["internal_name", "source_vendor"])
    )
    return by_vendor, by_field
