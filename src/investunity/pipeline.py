"""Stage orchestration. Each stage reads from disk and writes to disk, so
stages can be run independently and re-run without refetching."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    """Write JSON atomically: build the file in a same-directory temp file,
    then os.replace it into place. A crash mid-write must never leave a
    truncated file behind for run_normalize to trip over later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload))
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _read_json(path: Path):
    """Parse one raw JSON file. On corruption, raise a ValueError naming the
    file -- a bare traceback that doesn't say which file is useless to a user
    with a raw_dir holding thousands of them."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"corrupt JSON in {path}: {exc}") from exc


def run_fetch(settings: Settings, tickers: list[str] | None = None) -> None:
    """Download raw vendor JSON for every ticker in the ticker file.

    Each pair is fetched independently. One ticker's failure is recorded and
    the rest of the run keeps going -- for a fetch over hundreds of tickers,
    one bad symbol must not destroy the whole run.
    """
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

    failures: list[tuple[str, BaseException]] = []
    with ThreadPoolExecutor(max_workers=settings.max_workers) as pool:
        future_to_pair = {pool.submit(one, pair): pair for pair in pairs}
        for future in as_completed(future_to_pair):
            pair = future_to_pair[future]
            label = pair.eodhd_ticker or pair.fmp_ticker
            try:
                future.result()
            except Exception as exc:  # one bad ticker must not abort the run
                failures.append((label, exc))
                log.warning("fetch failed for %s: %s: %s", label, type(exc).__name__, exc)

    if failures:
        names = ", ".join(name for name, _ in failures[:10])
        log.error(
            "%d of %d ticker(s) failed to fetch (showing up to 10): %s",
            len(failures), len(pairs), names,
        )
    log.info("fetched %s of %s tickers", len(pairs) - len(failures), len(pairs))


def run_normalize(settings: Settings) -> None:
    """Convert every raw JSON file into long-form parquet, one file per vendor."""
    settings.normalized_dir.mkdir(parents=True, exist_ok=True)

    eod_frames = []
    for endpoint in eodhd.ENDPOINTS:
        endpoint_dir = settings.raw_dir / "eodhd" / endpoint
        if not endpoint_dir.exists():
            log.warning("EODHD raw directory does not exist, skipping: %s", endpoint_dir)
            continue
        for path in sorted(endpoint_dir.glob("*.json")):
            eod_frames.append(normalize_eodhd(_read_json(path), path.stem))

    fmp_frames = []
    for endpoint in fmp.ENDPOINTS:
        endpoint_dir = settings.raw_dir / "fmp" / endpoint
        if not endpoint_dir.exists():
            log.warning("FMP raw directory does not exist, skipping: %s", endpoint_dir)
            continue
        for path in sorted(endpoint_dir.glob("*.json")):
            fmp_frames.append(normalize_fmp(_read_json(path), path.stem))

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
