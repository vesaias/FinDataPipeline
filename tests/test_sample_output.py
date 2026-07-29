"""The committed sample output must stay in step with the code.

`data/output/sample/` holds a tiny silver/provenance/reconcile set built from
tests/fixtures/ and the real mapping, so a visitor with no vendor keys has
something for the dashboard to render. Committed data rots silently, so it is
not hand-made: this module regenerates it from the fixtures through the same
functions the pipeline uses and asserts the result matches byte for byte in
content.

To refresh it after an intentional schema change:

    python -m tests.test_sample_output
"""
import json
from pathlib import Path

import polars as pl
import pytest

from findatapipeline.mapping import load_field_map
from findatapipeline.normalize import normalize_eodhd, normalize_fmp
from findatapipeline.reconcile import reconcile
from findatapipeline.tickers import load_ticker_map
from findatapipeline.unify import unify

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_DIR = ROOT / "data" / "output" / "sample"

# The sample is generated with the project's own defaults so it shows the
# same behaviour a real run would.
VENDOR_PRIORITY = ("eodhd", "fmp")
REL_DIFF_THRESHOLD = 0.01


def build_sample() -> dict[str, pl.DataFrame]:
    """Produce the sample tables from the fixtures and the real mapping."""
    field_map = load_field_map(ROOT / "data" / "mapping.csv")
    ticker_map = load_ticker_map(ROOT / "data" / "tickers.example.csv")

    eodhd_long = normalize_eodhd(
        json.loads((FIXTURES / "eodhd_fundamentals.json").read_text(encoding="utf-8")),
        "AAPL.US",
    )
    fmp_long = normalize_fmp(
        json.loads((FIXTURES / "fmp_income_statement.json").read_text(encoding="utf-8")),
        "AAPL",
    )

    wide, provenance = unify(eodhd_long, fmp_long, field_map, ticker_map, VENDOR_PRIORITY)
    recon = reconcile(eodhd_long, fmp_long, field_map, ticker_map, REL_DIFF_THRESHOLD)
    return {"silver": wide, "provenance": provenance, "reconcile": recon}


def write_sample() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in build_sample().items():
        df.write_parquet(SAMPLE_DIR / f"{name}.parquet")


@pytest.mark.parametrize("name", ["silver", "provenance", "reconcile"])
def test_sample_file_exists(name):
    path = SAMPLE_DIR / f"{name}.parquet"
    assert path.exists(), (
        f"{path} is missing. The README points visitors at this sample; "
        f"regenerate it with `python -m tests.test_sample_output`."
    )


@pytest.mark.parametrize("name", ["silver", "provenance", "reconcile"])
def test_sample_matches_what_the_current_code_produces(name):
    # Guards against the sample going stale after a schema change -- exactly
    # the sort of drift that makes committed sample data worse than none.
    committed = pl.read_parquet(SAMPLE_DIR / f"{name}.parquet")
    expected = build_sample()[name]
    assert committed.schema == expected.schema, (
        f"data/output/sample/{name}.parquet is stale; regenerate it with "
        f"`python -m tests.test_sample_output`."
    )
    assert committed.equals(expected), (
        f"data/output/sample/{name}.parquet is stale; regenerate it with "
        f"`python -m tests.test_sample_output`."
    )


def test_sample_is_not_empty_so_the_dashboard_has_something_to_draw():
    for name in ("silver", "provenance", "reconcile"):
        assert pl.read_parquet(SAMPLE_DIR / f"{name}.parquet").height > 0


def test_sample_covers_every_reconciliation_status_the_dashboard_shows():
    # The point of the sample is to demonstrate the reconciliation, so it
    # must contain actual disagreement and actual one-sided coverage.
    recon = pl.read_parquet(SAMPLE_DIR / "reconcile.parquet")
    statuses = set(recon["status"].unique().to_list())
    assert {"agree", "disagree", "eod_only"} <= statuses


def test_sample_contains_quarterly_rows():
    silver = pl.read_parquet(SAMPLE_DIR / "silver.parquet")
    assert "quarterly" in set(silver["period_level"].to_list())
    assert "fiscal_period" in silver.columns


if __name__ == "__main__":
    write_sample()
    print(f"wrote sample output to {SAMPLE_DIR}")
