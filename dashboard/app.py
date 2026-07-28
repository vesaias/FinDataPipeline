"""Streamlit entry point. Read-only: it renders what the CLI has produced."""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from investunity.config import MissingCredentialError, load_settings  # noqa: E402
from investunity.reconcile import summarize_coverage, summarize_disagreements  # noqa: E402
from investunity.tickers import load_ticker_map  # noqa: E402
from dashboard import views  # noqa: E402

st.set_page_config(page_title="InvestUnity", layout="wide")


@st.cache_data
def _read(path_str: str) -> pl.DataFrame:
    path = Path(path_str)
    return pl.read_parquet(path) if path.exists() else pl.DataFrame()


def main() -> None:
    st.title("InvestUnity")
    st.caption("EODHD and FMP fundamentals, reconciled into one schema.")

    # The dashboard only reads local parquet files that an earlier
    # `investunity` CLI run already produced -- it never calls a vendor API,
    # so it has no business demanding an EODHD and FMP key just to view
    # already-fetched data. require_credentials=False skips that check.
    try:
        settings = load_settings(Path("settings.toml"), require_credentials=False)
    except MissingCredentialError as exc:
        st.error(str(exc))
        st.stop()

    silver = _read(str(settings.output_dir / "silver.parquet"))
    recon = _read(str(settings.output_dir / "reconcile.parquet"))
    provenance = _read(str(settings.output_dir / "provenance.parquet"))

    page = st.sidebar.radio(
        "View",
        ["Coverage", "Disagreements", "Vendor fallback", "Ticker mapping", "Screener"],
    )

    if page == "Coverage":
        views.render_coverage(summarize_coverage(recon) if recon.height else recon)
    elif page == "Disagreements":
        views.render_disagreements(summarize_disagreements(recon, 200) if recon.height else recon)
    elif page == "Vendor fallback":
        views.render_fallback(provenance)
    elif page == "Ticker mapping":
        pairs = load_ticker_map(settings.ticker_file)
        views.render_ticker_mapping(pl.DataFrame([vars(p) for p in pairs.pairs]))
    else:
        # investunity.unify.GRAIN plus report_end_date: the wide silver
        # table's non-fact columns (Task 7). Every other column is a raw
        # unified field eligible for the screener.
        grain = {"ticker", "period_level", "fiscal_year", "report_end_date"}
        numeric = [c for c in silver.columns if c not in grain]
        views.render_screener(silver, numeric)


main()
