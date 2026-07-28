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

from rapidfuzz import fuzz


@dataclass(frozen=True)
class TickerPair:
    eodhd_ticker: str
    fmp_ticker: str
    name: str = ""


class TickerMap:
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
    for r in reader:
        eod = (r.get("eodhd_ticker") or "").strip()
        fmp = (r.get("fmp_ticker") or "").strip()
        if not eod and not fmp:
            continue
        pairs.append(TickerPair(eod, fmp, (r.get("name") or "").strip()))
    return TickerMap(pairs)


def match_by_name(
    left: list[str],
    right: list[str],
    threshold: int,
) -> list[tuple[str, str, float]]:
    """Fuzzy-match company names, best right-hand candidate per left name.

    Used only when the ticker file has no entry -- a fallback, not the
    primary path, because name matching is inherently uncertain.
    """
    out: list[tuple[str, str, float]] = []
    for a in left:
        best: tuple[str, float] | None = None
        for b in right:
            score = fuzz.token_sort_ratio(a, b)
            if score >= threshold and (best is None or score > best[1]):
                best = (b, score)
        if best is not None:
            out.append((a, best[0], best[1]))
    return out
