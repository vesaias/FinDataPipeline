"""Dashboard views. All computation lives in apply_filters and the
investunity package -- the render functions only draw."""
from __future__ import annotations

from dataclasses import dataclass

import plotly.express as px
import polars as pl
import streamlit as st

OPERATORS = ("gt", "lt", "between", "top_n")


@dataclass(frozen=True)
class Filter:
    field: str
    op: str
    value: float
    value2: float | None = None


def apply_filters(df: pl.DataFrame, filters: list[Filter]) -> pl.DataFrame:
    """Apply screener filters in order, combined with AND.

    Nulls never pass a filter: a missing value is unknown, not zero.
    """
    out = df
    for f in filters:
        if f.field not in df.columns:
            raise ValueError(f"unknown field {f.field!r}")
        if f.op not in OPERATORS:
            raise ValueError(f"unknown operator {f.op!r}; expected one of {OPERATORS}")
        col = pl.col(f.field)
        if f.op == "gt":
            out = out.filter(col.is_not_null() & (col > f.value))
        elif f.op == "lt":
            out = out.filter(col.is_not_null() & (col < f.value))
        elif f.op == "between":
            if f.value2 is None:
                raise ValueError("'between' requires value2")
            out = out.filter(col.is_not_null() & (col >= f.value) & (col <= f.value2))
        elif f.op == "top_n":
            out = out.filter(col.is_not_null()).sort(f.field, descending=True).head(int(f.value))
    return out


def render_coverage(coverage: pl.DataFrame) -> None:
    st.subheader("Field coverage by vendor")
    st.caption("How many facts each vendor supplies, per field.")
    if coverage.height == 0:
        st.info("No reconciliation data yet. Run `investunity reconcile`.")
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


def render_fallback(provenance: pl.DataFrame) -> None:
    st.subheader("Which vendor supplied each value")
    st.caption("How often the fallback vendor fills a gap left by the primary.")
    if provenance.height == 0:
        st.info("No provenance data yet. Run `investunity unify`.")
        return
    counts = provenance.group_by("source_vendor").agg(pl.len().alias("n"))
    fig = px.pie(counts, names="source_vendor", values="n")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        provenance.group_by(["internal_name", "source_vendor"]).agg(pl.len().alias("n")).sort("internal_name"),
        use_container_width=True,
    )


def render_ticker_mapping(pairs: pl.DataFrame) -> None:
    st.subheader("Ticker mapping")
    st.caption("EODHD carries an exchange suffix; FMP usually does not.")
    st.dataframe(pairs, use_container_width=True)


def render_screener(silver: pl.DataFrame, numeric_fields: list[str]) -> None:
    st.subheader("Screener")
    st.caption("Filter on raw vendor fields. No derived indicators.")
    if silver.height == 0:
        st.info("No unified data yet. Run `investunity unify`.")
        return

    n = st.number_input("Number of rules", min_value=0, max_value=5, value=1)
    filters: list[Filter] = []
    for i in range(int(n)):
        c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
        field = c1.selectbox("Field", numeric_fields, key=f"f{i}")
        op = c2.selectbox("Operator", OPERATORS, key=f"o{i}")
        value = c3.number_input("Value", value=0.0, key=f"v{i}")
        value2 = c4.number_input("Upper", value=0.0, key=f"w{i}") if op == "between" else None
        filters.append(Filter(field, op, value, value2))

    result = apply_filters(silver, filters)
    st.write(f"{result.height} of {silver.height} companies match")
    st.dataframe(result, use_container_width=True)
