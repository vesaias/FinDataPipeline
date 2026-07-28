"""Cross-vendor ticker mapping.

EODHD tickers carry an exchange suffix (AAPL.US); FMP usually does not (AAPL).
The unified ticker is the EODHD form, because the suffix disambiguates dual
listings that FMP's bare symbol cannot.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path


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

