"""Dashboard views. All computation lives in apply_filters and the
findatapipeline package -- the render functions only draw."""
from __future__ import annotations

from dataclasses import dataclass

import plotly.express as px
import polars as pl
import streamlit as st

from findatapipeline.reconcile import summarize_screener_vendors

OPERATORS = ("gt", "lt", "between", "top_n")


@dataclass(frozen=True)
class Filter:
    field: str
    op: str
    value: float
    value2: float | None = None


def apply_filters(df: pl.DataFrame, filters: list[Filter]) -> pl.DataFrame:
    """Apply screener filters, combined with AND.

    Nulls never pass a filter: a missing value is unknown, not zero.

    gt/lt/between are pure predicates and commute with each other, but
    top_n is a sort-and-head over whatever rows remain -- it does not
    commute with the others, and applying it in raw list order would let
    the same set of rules produce different companies depending on the
    order the caller (in practice, the UI) happened to add them in. To
    keep that from happening, every non-top_n filter is applied first, in
    their given order, then every top_n filter, in their given order:
    "top_n always means top N of what survived the other filters,"
    regardless of where it appeared in the caller's list.
    """
    for f in filters:
        if f.field not in df.columns:
            raise ValueError(f"unknown field {f.field!r}")
        if f.op not in OPERATORS:
            raise ValueError(f"unknown operator {f.op!r}; expected one of {OPERATORS}")
        if f.op == "between" and f.value2 is None:
            raise ValueError("'between' requires value2")
        if f.op == "top_n" and f.value < 1:
            raise ValueError(f"'top_n' requires a value of at least 1, got {f.value!r}")

    ordered = [f for f in filters if f.op != "top_n"] + [f for f in filters if f.op == "top_n"]

    out = df
    for f in ordered:
        col = pl.col(f.field)
        if f.op == "gt":
            out = out.filter(col.is_not_null() & (col > f.value))
        elif f.op == "lt":
            out = out.filter(col.is_not_null() & (col < f.value))
        elif f.op == "between":
            out = out.filter(col.is_not_null() & (col >= f.value) & (col <= f.value2))
        elif f.op == "top_n":
            out = out.filter(col.is_not_null()).sort(f.field, descending=True).head(int(f.value))
    return out


def render_coverage(coverage: pl.DataFrame) -> None:
    st.subheader("Field coverage by vendor")
    st.caption("How many facts each vendor supplies, per field.")
    if coverage.height == 0:
        st.info("No reconciliation data yet. Run `findatapipeline reconcile`.")
        return
    fig = px.bar(
        coverage, x="internal_name", y="n", color="status",
        title="Facts per field, by reconciliation status",
    )
    fig.update_layout(xaxis_tickangle=-60, height=600)
    st.plotly_chart(fig, use_container_width=True)


def render_disagreements(disagreements: pl.DataFrame) -> None:
    st.subheader("Where the vendors disagree")
    st.caption("Largest relative differences first.")
    if disagreements.height == 0:
        st.success("No disagreements above the configured tolerance.")
        return
    st.dataframe(disagreements, use_container_width=True)


def render_fallback(by_vendor: pl.DataFrame, by_field: pl.DataFrame) -> None:
    st.subheader("Which vendor supplied each value")
    st.caption("How often the fallback vendor fills a gap left by the primary.")
    if by_field.height == 0:
        st.info("No provenance data yet. Run `findatapipeline unify`.")
        return
    fig = px.pie(by_vendor, names="source_vendor", values="n")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(by_field, use_container_width=True)


def render_ticker_mapping(pairs: pl.DataFrame, fuzzy_matches: pl.DataFrame) -> None:
    st.subheader("Ticker mapping")
    st.caption("EODHD carries an exchange suffix; FMP usually does not.")

    st.write("Explicit pairs (tickers.csv)")
    st.dataframe(pairs, use_container_width=True)

    st.write("Fuzzy matches — company-name fallback for tickers with no explicit pair")
    st.caption(
        "low_confidence marks a score in the lower half of the range above the "
        "configured threshold; a match like that deserves a manual entry in "
        "tickers.csv rather than staying on the fallback."
    )
    if fuzzy_matches.height == 0:
        st.info("No fuzzy matches to show.")
        return
    st.dataframe(fuzzy_matches, use_container_width=True)


def render_ticker_mapping_unavailable(ticker_file, example_file, error: Exception) -> None:
    """The ticker file is the user's own list, so a fresh clone has none.

    Every other view degrades to an st.info when its input is missing; this
    one used to let the error escape and take the whole page down.
    """
    st.subheader("Ticker mapping")
    st.caption("EODHD carries an exchange suffix; FMP usually does not.")
    st.info(
        f"No ticker list to show yet. Create `{ticker_file}` listing the "
        f"companies you want — copy `{example_file}` for the format.\n\n"
        f"Details: {error}"
    )


def render_screener(silver: pl.DataFrame, numeric_fields: list[str], provenance: pl.DataFrame) -> None:
    st.subheader("Screener")
    st.caption("Filter on raw vendor fields. No derived indicators.")
    if silver.height == 0:
        st.info("No unified data yet. Run `findatapipeline unify`.")
        return

    n = st.number_input("Number of rules", min_value=0, max_value=5, value=1)
    filters: list[Filter] = []
    for i in range(int(n)):
        c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
        field = c1.selectbox("Field", numeric_fields, key=f"f{i}")
        op = c2.selectbox("Operator", OPERATORS, key=f"o{i}")
        # top_n's value is a row count, not a threshold: it must be at
        # least 1, unlike gt/lt/between which are meaningful at any value.
        #
        # The operator is part of the widget key because the widget's own
        # constraints change with it. Session state is keyed on the widget
        # key, so a plain "v{i}" kept the previous operator's value -- and a
        # value left over from gt could sit below top_n's new minimum.
        value = c3.number_input(
            "Value",
            value=1.0 if op == "top_n" else 0.0,
            min_value=1.0 if op == "top_n" else None,
            key=f"v{i}_{op}",
        )
        value2 = (
            c4.number_input("Upper", value=0.0, key=f"w{i}_{op}") if op == "between" else None
        )
        filters.append(Filter(field, op, value, value2))

    result = apply_filters(silver, filters)
    st.write(f"{result.height} of {silver.height} companies match")
    st.dataframe(result, use_container_width=True)

    st.caption("Which vendor supplied each field above, for the same companies and periods.")
    st.dataframe(
        summarize_screener_vendors(result, provenance, numeric_fields), use_container_width=True
    )
