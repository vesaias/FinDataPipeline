"""Stage orchestration. Each stage reads from disk and writes to disk, so
stages can be run independently and re-run without refetching."""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

from investunity.config import Settings
from investunity.mapping import load_field_map
from investunity.normalize import LONG_SCHEMA, normalize_eodhd, normalize_fmp
from investunity.reconcile import reconcile
from investunity.tickers import load_ticker_map
from investunity.unify import unify
from investunity.vendors import eodhd, fmp

log = logging.getLogger(__name__)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def run_fetch(settings: Settings, tickers: list[str] | None = None) -> None:
    """Download raw vendor JSON for every ticker in the ticker file."""
    tmap = load_ticker_map(settings.ticker_file)
    pairs = tmap.pairs
    if tickers:
        wanted = set(tickers)
        pairs = [p for p in pairs if p.eodhd_ticker in wanted or p.fmp_ticker in wanted]

    def one(pair) -> None:
        if pair.eodhd_ticker:
            payload = eodhd.fetch_ticker(settings, pair.eodhd_ticker)
            for endpoint, body in payload.items():
                _write_json(settings.raw_dir / "eodhd" / endpoint / f"{pair.eodhd_ticker}.json", body)
        if pair.fmp_ticker:
            payload = fmp.fetch_ticker(settings, pair.fmp_ticker)
            for endpoint, body in payload.items():
                _write_json(settings.raw_dir / "fmp" / endpoint / f"{pair.fmp_ticker}.json", body)

    with ThreadPoolExecutor(max_workers=settings.max_workers) as pool:
        list(pool.map(one, pairs))
    log.info("fetched %s tickers", len(pairs))


def run_normalize(settings: Settings) -> None:
    """Convert every raw JSON file into long-form parquet, one file per vendor."""
    settings.normalized_dir.mkdir(parents=True, exist_ok=True)

    eod_frames = []
    for path in sorted((settings.raw_dir / "eodhd" / "fundamentals").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        eod_frames.append(normalize_eodhd(payload, path.stem))

    fmp_frames = []
    for endpoint in fmp.ENDPOINTS:
        for path in sorted((settings.raw_dir / "fmp" / endpoint).glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            fmp_frames.append(normalize_fmp(payload, path.stem))

    for vendor, frames in (("eodhd", eod_frames), ("fmp", fmp_frames)):
        df = pl.concat(frames) if frames else pl.DataFrame(schema=LONG_SCHEMA)
        df.write_parquet(settings.normalized_dir / f"{vendor}_long.parquet")
        log.info("normalized %s: %s rows", vendor, df.height)


def load_long(settings: Settings, vendor: str) -> pl.DataFrame:
    path = settings.normalized_dir / f"{vendor}_long.parquet"
    if not path.exists():
        return pl.DataFrame(schema=LONG_SCHEMA)
    return pl.read_parquet(path)


def run_unify(settings: Settings) -> None:
    field_map = load_field_map(settings.mapping_file)
    ticker_map = load_ticker_map(settings.ticker_file)
    wide, provenance = unify(
        load_long(settings, "eodhd"),
        load_long(settings, "fmp"),
        field_map,
        ticker_map,
        settings.vendor_priority,
    )
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    wide.write_parquet(settings.output_dir / "silver.parquet")
    provenance.write_parquet(settings.output_dir / "provenance.parquet")
    log.info("unified %s company-periods", wide.height)


def run_reconcile(settings: Settings) -> None:
    field_map = load_field_map(settings.mapping_file)
    ticker_map = load_ticker_map(settings.ticker_file)
    recon = reconcile(
        load_long(settings, "eodhd"),
        load_long(settings, "fmp"),
        field_map,
        ticker_map,
        settings.rel_diff_threshold,
    )
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    recon.write_parquet(settings.output_dir / "reconcile.parquet")
    log.info("reconciled %s facts", recon.height)
