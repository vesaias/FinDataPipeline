"""Compare the two vendors fact by fact.

This is the module that justifies the project: given the same company, year,
and field from two independent sources, do they agree?
"""
from __future__ import annotations

import logging

import polars as pl

from findatapipeline.mapping import FieldMap
from findatapipeline.normalize import LONG_SCHEMA
from findatapipeline.tickers import TickerMap
from findatapipeline.unify import GRAIN, prepare, warn_on_collisions

log = logging.getLogger(__name__)

# Derived from unify.GRAIN rather than restated: the two must describe the
# same company-period or a change to one silently stops matching the other.
KEY = GRAIN + ["internal_name"]

RECONCILE_SCHEMA = {
    "ticker": pl.Utf8,
    "period_level": pl.Utf8,
    "fiscal_year": pl.Int32,
    "fiscal_period": pl.Utf8,
    "internal_name": pl.Utf8,
    "eod_value": pl.Float64,
    "fmp_value": pl.Float64,
    "status": pl.Utf8,
    "rel_diff": pl.Float64,
}


def _side(
    df: pl.DataFrame,
    field_map: FieldMap,
    ticker_map: TickerMap,
    alias: str,
    fuzzy_threshold: int | None = None,
) -> pl.DataFrame:
    if df.height == 0:
        return pl.DataFrame(schema={**{k: RECONCILE_SCHEMA[k] for k in KEY}, alias: pl.Float64})
    out = prepare(df, field_map, ticker_map, fuzzy_threshold)
    if out.height == 0:
        return pl.DataFrame(schema={**{k: RECONCILE_SCHEMA[k] for k in KEY}, alias: pl.Float64})
    warn_on_collisions(out, KEY, log)
    return (
        out.group_by(KEY, maintain_order=True)
        .agg(pl.col("value").first().alias(alias))
    )


def reconcile(
    eodhd_long: pl.DataFrame,
    fmp_long: pl.DataFrame,
    field_map: FieldMap,
    ticker_map: TickerMap,
    rel_diff_threshold: float,
    fuzzy_threshold: int | None = None,
) -> pl.DataFrame:
    """One row per (ticker, period, field) seen by at least one vendor.

    fuzzy_threshold is plumbed through to canonical_ticker() the same way
    unify() uses it, via the shared prepare() -- see unify.canonical_ticker
    for what it does. Omitting it (the default) reproduces the exact
    pre-fallback behaviour.
    """
    left = _side(eodhd_long, field_map, ticker_map, "eod_value", fuzzy_threshold)
    right = _side(fmp_long, field_map, ticker_map, "fmp_value", fuzzy_threshold)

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


def summarize_disagreements(recon: pl.DataFrame, top_n: int) -> pl.DataFrame:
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


def summarize_screener_vendors(
    result: pl.DataFrame, provenance: pl.DataFrame, fields: list[str]
) -> pl.DataFrame:
    """Which vendor supplied each displayed field, for the screener's survivors.

    Keyed the same way as the screener result (GRAIN), one column per
    requested field holding the source_vendor name instead of the value --
    a companion table the view can display right under the results, so
    "AAPL.US, 2023, revenue=383285.0" is never shown without also saying
    which vendor that 383285.0 came from.

    result is the screener output *after* filtering, not the full silver
    table: attribution is only computed for company-periods that actually
    survived the user's filters, otherwise a wide screen of unrelated
    companies would compute provenance for rows nobody asked to see.

    A field that is in `fields` (because it is a silver column) but never
    appears in `provenance` at all -- possible if a mapping.csv entry maps
    a field that unify() happened to drop for every row -- still gets a
    column, filled with nulls, rather than crashing the pivot the way a
    plain `.pivot()` would if that internal_name were simply absent.
    """
    grain_schema = {c: LONG_SCHEMA[c] for c in GRAIN}
    schema = grain_schema | {f: pl.Utf8 for f in fields}

    if result.height == 0 or not fields:
        return pl.DataFrame(schema=schema)

    keys = result.select(GRAIN).unique(maintain_order=True)
    matched = provenance.filter(pl.col("internal_name").is_in(fields)).join(
        keys, on=GRAIN, how="inner"
    )

    pivoted = (
        matched.pivot(values="source_vendor", index=GRAIN, on="internal_name", aggregate_function="first")
        if matched.height > 0
        else pl.DataFrame(schema=grain_schema)
    )

    missing = [f for f in fields if f not in pivoted.columns]
    if missing:
        pivoted = pivoted.with_columns([pl.lit(None, dtype=pl.Utf8).alias(f) for f in missing])

    return keys.join(pivoted, on=GRAIN, how="left").select(list(schema)).sort(GRAIN)
