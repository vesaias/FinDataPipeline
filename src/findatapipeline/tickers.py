"""Cross-vendor ticker mapping.

EODHD tickers carry an exchange suffix (AAPL.US); FMP usually does not (AAPL).
The unified ticker is the EODHD form, because the suffix disambiguates dual
listings that FMP's bare symbol cannot.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

# Tickers come from a user-supplied tickers.csv and are later interpolated
# into raw-file paths (pipeline._write_json, under settings.raw_dir) and into
# an EODHD URL path segment (vendors/eodhd.build_url) with no further
# validation at either use site. Validating once here, at the data boundary,
# beats validating at every use site -- and a conservative allowlist beats a
# denylist, since a denylist only ever blocks the characters someone thought
# of.
#
# Alphanumerics, dot, dash, underscore and caret cover real EODHD and FMP
# symbol formats, including exchange suffixes (AAPL.US, SAP.XETRA), class
# shares (BRK-B, BRK.B) and index/caret symbols. Anything else -- a path
# separator, a null byte, or a URL-significant character such as "?", "#",
# "%", "&", ":", "/" -- is rejected outright.
_VALID_TICKER = re.compile(r"^[A-Za-z0-9._\-^]+$")


def _validate_ticker(value: str) -> None:
    """Raise ValueError naming the offending ticker if it is unsafe to use
    as a path segment or a URL path segment.

    ".." is checked separately even though "." alone is allowed (it appears
    in ordinary exchange suffixes): two allowed characters in sequence can
    still spell a directory-traversal segment, and the allowlist regex alone
    would not catch that.
    """
    if not _VALID_TICKER.match(value) or ".." in value:
        raise ValueError(
            f"invalid ticker {value!r}: tickers may only contain letters, "
            "digits, '.', '-', '_' and '^', and may not contain '..'"
        )


@dataclass(frozen=True)
class TickerPair:
    eodhd_ticker: str
    fmp_ticker: str
    name: str = ""


class TickerMap:
    """Queryable view of the ticker file.

    Like FieldMap, the single-ticker lookups (fmp_to_eodhd, eodhd_to_fmp,
    unified) are public API rather than internal helpers: they answer the
    question a consumer of this data actually has about one symbol.
    unify.canonical_ticker() works from .pairs directly because it rewrites
    a whole column at once and a per-row lookup would be the wrong shape.
    """

    def __init__(self, pairs: list[TickerPair]) -> None:
        self.pairs = pairs
        self._fmp_to_eod = {p.fmp_ticker: p.eodhd_ticker for p in pairs if p.fmp_ticker}
        self._eod_to_fmp = {p.eodhd_ticker: p.fmp_ticker for p in pairs if p.eodhd_ticker}

    def fmp_to_eodhd(self, fmp: str) -> str | None:
        return self._fmp_to_eod.get(fmp)

    def eodhd_to_fmp(self, eodhd: str) -> str | None:
        return self._eod_to_fmp.get(eodhd)

    def unified(self, eodhd: str | None, fmp: str | None) -> str:
        """The canonical ticker for a company seen under either vendor's name."""
        if eodhd:
            return eodhd
        if fmp:
            return self.fmp_to_eodhd(fmp) or fmp
        raise ValueError("at least one of eodhd or fmp ticker is required")


def load_ticker_map(path: Path) -> TickerMap:
    text = Path(path).read_text(encoding="utf-8-sig", errors="ignore")
    reader = csv.DictReader(io.StringIO(text))
    pairs = []
    seen_eod = set()
    seen_fmp = set()
    for r in reader:
        eod = (r.get("eodhd_ticker") or "").strip()
        fmp = (r.get("fmp_ticker") or "").strip()
        if not eod and not fmp:
            continue

        if eod:
            _validate_ticker(eod)
        if fmp:
            _validate_ticker(fmp)

        # Validate no duplicate eodhd_ticker (blanks are exempt)
        if eod:
            if eod in seen_eod:
                raise ValueError(f"duplicate eodhd_ticker: {eod!r}")
            seen_eod.add(eod)

        # Validate no duplicate fmp_ticker (blanks are exempt)
        if fmp:
            if fmp in seen_fmp:
                raise ValueError(f"duplicate fmp_ticker: {fmp!r}")
            seen_fmp.add(fmp)

        pairs.append(TickerPair(eod, fmp, (r.get("name") or "").strip()))
    if not pairs:
        raise ValueError(f"no ticker rows found in {path}")
    return TickerMap(pairs)

