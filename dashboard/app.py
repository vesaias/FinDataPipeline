"""Streamlit entry point. Read-only: it renders what the CLI has produced."""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import streamlit as st

# Both the repo root and src/ go on sys.path, and the repo root is what makes
# `streamlit run dashboard/app.py` work at all: Streamlit puts the *script's*
# directory (dashboard/) on sys.path and never the repo root, while
# `pip install -e .` publishes only src/. Inserting src/ alone left
# `from dashboard import views` unimportable, so the README's headline command
# failed outright. The tests passed regardless because pytest prepends rootdir.
REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from findatapipeline.config import DEFAULT_CONFIG_FILENAME, load_settings  # noqa: E402
from findatapipeline.reconcile import summarize_coverage, summarize_disagreements, summarize_fallback  # noqa: E402
from findatapipeline.tickers import fuzzy_match_pairs, load_ticker_map  # noqa: E402
from findatapipeline.unify import GRAIN  # noqa: E402
from dashboard import views  # noqa: E402

st.set_page_config(page_title="FinDataPipeline", layout="wide")


@st.cache_data
def _read(path_str: str, mtime: float) -> pl.DataFrame:
    """Read a parquet file, cached on both its path and its mtime.

    mtime is unused in the body and load-bearing in the signature: caching on
    the path alone meant a re-run of `findatapipeline unify` was never picked up,
    because the cache key had not changed.
    """
    path = Path(path_str)
    return pl.read_parquet(path) if path.exists() else pl.DataFrame()


def _load(path: Path) -> pl.DataFrame:
    return _read(str(path), path.stat().st_mtime if path.exists() else 0.0)


def main() -> None:
    st.title("FinDataPipeline")
    st.caption("EODHD and FMP fundamentals, reconciled into one schema.")

    # The dashboard only reads local parquet files that an earlier
    # `findatapipeline` CLI run already produced -- it never calls a vendor API,
    # so it has no business demanding an EODHD and FMP key just to view
    # already-fetched data. require_credentials=False skips that check and
    # cannot raise MissingCredentialError, so there is nothing to catch here.
    #
    # The config path is anchored to the repo root rather than left relative
    # to the working directory, so the dashboard finds the same settings file
    # however it was launched.
    settings = load_settings(REPO_ROOT / DEFAULT_CONFIG_FILENAME, require_credentials=False)

    silver = _load(settings.output_dir / "silver.parquet")
    recon = _load(settings.output_dir / "reconcile.parquet")
    provenance = _load(settings.output_dir / "provenance.parquet")

    page = st.sidebar.radio(
        "View",
        ["Coverage", "Disagreements", "Vendor fallback", "Ticker mapping", "Screener"],
    )

    if page == "Coverage":
        views.render_coverage(summarize_coverage(recon))
    elif page == "Disagreements":
        views.render_disagreements(summarize_disagreements(recon, settings.dashboard_top_disagreements))
    elif page == "Vendor fallback":
        by_vendor, by_field = summarize_fallback(provenance)
        views.render_fallback(by_vendor, by_field)
    elif page == "Ticker mapping":
        # data/tickers.csv is not in the repository -- it is the user's own
        # list of companies -- so on a fresh clone this raises. Every other
        # view degrades to an st.info; this one used to crash the page.
        try:
            pairs = load_ticker_map(settings.ticker_file)
        except (OSError, ValueError) as exc:
            views.render_ticker_mapping_unavailable(
                settings.ticker_file, REPO_ROOT / "data" / "tickers.example.csv", exc
            )
        else:
            fuzzy = fuzzy_match_pairs(pairs, settings.fuzzy_threshold)
            views.render_ticker_mapping(pl.DataFrame([vars(p) for p in pairs.pairs]), fuzzy)
    else:
        # findatapipeline.unify.GRAIN plus report_end_date: the wide silver
        # table's non-fact columns. Every other column is a raw unified
        # field eligible for the screener. Derived from GRAIN itself rather
        # than hand-typed, so a grain change (fiscal_period, most recently)
        # cannot silently leave a key column exposed as a screener field.
        grain = set(GRAIN) | {"report_end_date"}
        numeric = [c for c in silver.columns if c not in grain]
        views.render_screener(silver, numeric, provenance)


# Streamlit execs this file as a module named "__main__", so this guard still
# runs the app under `streamlit run` while leaving the module importable --
# which is what lets a test verify that these imports actually resolve.
if __name__ == "__main__":
    main()
