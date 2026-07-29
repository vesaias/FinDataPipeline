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

from findatapipeline.config import Settings
from findatapipeline.mapping import load_field_map
from findatapipeline.normalize import LONG_SCHEMA, normalize_eodhd, normalize_fmp
from findatapipeline.reconcile import reconcile
from findatapipeline.tickers import load_ticker_map
from findatapipeline.unify import unify
from findatapipeline.vendors import eodhd, fmp

log = logging.getLogger(__name__)

# How many names to list before truncating a failure summary.
_LOG_SAMPLE = 10


class FetchError(RuntimeError):
    """Raised when a ticker yielded no data at all from any endpoint."""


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
        known = {t for p in pairs for t in (p.eodhd_ticker, p.fmp_ticker) if t}
        # A --ticker nobody recognises is a typo, not an empty result set.
        # Reporting "fetched 0 of 0" and exiting 0 looked like success.
        unknown = sorted(wanted - known)
        if unknown:
            raise ValueError(
                f"--ticker matched no entry in {settings.ticker_file}: "
                f"{', '.join(unknown)}. Use the EODHD form (AAPL.US) or the "
                f"FMP form (AAPL) exactly as it appears in that file."
            )
        pairs = [p for p in pairs if p.eodhd_ticker in wanted or p.fmp_ticker in wanted]

    def one(pair) -> list[str]:
        """Fetch one pair. Returns the endpoints that failed.

        Raises FetchError if nothing at all came back, so that a ticker whose
        every endpoint failed is counted as a failure rather than reported as
        fetched -- fetch_ticker returns an empty dict and never raises.
        """
        failed: list[str] = []
        fetched = 0
        if pair.eodhd_ticker:
            payload, bad = eodhd.fetch_ticker(settings, pair.eodhd_ticker)
            for endpoint, body in payload.items():
                _write_json(settings.raw_dir / "eodhd" / endpoint / f"{pair.eodhd_ticker}.json", body)
            failed += [f"eodhd/{name}" for name in bad]
            fetched += len(payload)
        if pair.fmp_ticker:
            payload, bad = fmp.fetch_ticker(settings, pair.fmp_ticker)
            for endpoint, body in payload.items():
                _write_json(settings.raw_dir / "fmp" / endpoint / f"{pair.fmp_ticker}.json", body)
            failed += [f"fmp/{name}" for name in bad]
            fetched += len(payload)
        if fetched == 0:
            raise FetchError(f"no endpoint returned data ({'; '.join(failed) or 'none attempted'})")
        return failed

    failures: list[tuple[str, BaseException]] = []
    partial: list[str] = []
    with ThreadPoolExecutor(max_workers=settings.max_workers) as pool:
        future_to_pair = {pool.submit(one, pair): pair for pair in pairs}
        for future in as_completed(future_to_pair):
            pair = future_to_pair[future]
            label = pair.eodhd_ticker or pair.fmp_ticker
            try:
                failed = future.result()
            except Exception as exc:  # one bad ticker must not abort the run
                failures.append((label, exc))
                log.warning("fetch failed for %s: %s: %s", label, type(exc).__name__, exc)
            else:
                if failed:
                    partial.append(label)
                    log.warning(
                        "%s fetched partially; %d endpoint(s) failed: %s",
                        label, len(failed), "; ".join(failed),
                    )

    if failures:
        names = ", ".join(name for name, _ in failures[:_LOG_SAMPLE])
        log.error(
            "%d of %d ticker(s) failed to fetch (showing up to %d): %s",
            len(failures), len(pairs), _LOG_SAMPLE, names,
        )
    if partial:
        log.error(
            "%d of %d ticker(s) fetched only some endpoints (showing up to %d): %s",
            len(partial), len(pairs), _LOG_SAMPLE, ", ".join(partial[:_LOG_SAMPLE]),
        )
    log.info(
        "fetched %s of %s tickers (%s partial)",
        len(pairs) - len(failures), len(pairs), len(partial),
    )

    # A partial failure stays non-fatal (already reported above); a total
    # failure -- every ticker in the run failed -- must not exit 0. Before
    # this, run_normalize raised after partial output while run_fetch logged
    # "fetched 0 of N" at ERROR and returned normally, so the two stages
    # disagreed on what "failed" means and a scripted or cron-driven run
    # could not detect a total fetch failure from the exit code. ValueError
    # rather than FetchError because cli.main already catches ValueError and
    # OSError and turns them into "error: ..." plus a non-zero exit; a new
    # exception type would need a new except clause to avoid a bare traceback.
    if pairs and len(failures) == len(pairs):
        names = ", ".join(name for name, _ in failures[:_LOG_SAMPLE])
        raise ValueError(
            f"fetch failed for all {len(pairs)} ticker(s) (showing up to "
            f"{_LOG_SAMPLE}): {names}"
        )


def run_normalize(settings: Settings) -> None:
    """Convert every raw JSON file into long-form parquet, one file per vendor.

    One corrupt file no longer aborts the stage. run_fetch goes to some
    trouble to survive a single bad ticker and this did not, throwing away
    the work done for every other file the moment it hit one. Failures are
    collected, the good data is written, and only then does the stage raise
    with every offending file named -- so the run still exits non-zero and
    still says exactly what was wrong.
    """
    settings.normalized_dir.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    def collect(vendor_dir: Path, endpoints, normalizer, label: str) -> list[pl.DataFrame]:
        frames = []
        for endpoint in endpoints:
            endpoint_dir = vendor_dir / endpoint
            if not endpoint_dir.exists():
                log.warning("%s raw directory does not exist, skipping: %s", label, endpoint_dir)
                continue
            # rglob, not glob: FMP raw files sit one level deeper, under a
            # per-period directory, because one request per period is needed.
            for path in sorted(endpoint_dir.rglob("*.json")):
                try:
                    frames.append(normalizer(_read_json(path), path.stem))
                except ValueError as exc:
                    failures.append(str(exc))
                    log.warning("skipping unreadable raw file: %s", exc)
        return frames

    eod_frames = collect(
        settings.raw_dir / "eodhd", eodhd.ENDPOINTS, normalize_eodhd, "EODHD"
    )
    fmp_frames = collect(
        settings.raw_dir / "fmp", fmp.ENDPOINTS, normalize_fmp, "FMP"
    )

    for vendor, frames in (("eodhd", eod_frames), ("fmp", fmp_frames)):
        df = pl.concat(frames) if frames else pl.DataFrame(schema=LONG_SCHEMA)
        df.write_parquet(settings.normalized_dir / f"{vendor}_long.parquet")
        log.info("normalized %s: %s rows", vendor, df.height)

    if failures:
        raise ValueError(
            f"{len(failures)} raw file(s) could not be normalized; the rest were "
            f"written. Failures: " + "; ".join(failures)
        )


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
        settings.fuzzy_threshold,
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
        settings.fuzzy_threshold,
    )
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    recon.write_parquet(settings.output_dir / "reconcile.parquet")
    log.info("reconciled %s facts", recon.height)
