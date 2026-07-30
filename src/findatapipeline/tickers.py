"""Cross-vendor ticker mapping.

EODHD tickers carry an exchange suffix (AAPL.US); FMP usually does not (AAPL).
The unified ticker is the EODHD form, because the suffix disambiguates dual
listings that FMP's bare symbol cannot.
"""
from __future__ import annotations

import csv
import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from rapidfuzz import fuzz

log = logging.getLogger(__name__)

# How many offending names to name in a warning before truncating.
_LOG_SAMPLE = 10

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


def match_by_name(
    left: list[str],
    right: list[str],
    threshold: int,
) -> list[tuple[str, str, float]]:
    """Fuzzy-match company names, one-to-one, best pairs first.

    Used only when the ticker file has no entry -- a fallback, not the
    primary path, because name matching is inherently uncertain. Each left
    name and each right name is claimed by at most one pair: letting two
    distinct companies collapse onto the same match would be the worst
    outcome this function could produce.

    Every accepted pair and every candidate that scored above threshold but
    lost the one-to-one assignment is logged at INFO -- a loser is exactly
    the kind of silent loss this project exists to surface, the same
    reasoning that already makes harmonize() and canonical_ticker() log
    what they drop.
    """
    candidates: list[tuple[str, str, float]] = []
    for a in left:
        for b in right:
            score = fuzz.token_sort_ratio(a, b)
            if score >= threshold:
                candidates.append((a, b, score))

    # Highest score first; ties broken by left name then right name so the
    # result never depends on input ordering.
    candidates.sort(key=lambda c: (-c[2], c[0], c[1]))

    used_left: set[str] = set()
    used_right: set[str] = set()
    out: list[tuple[str, str, float]] = []
    for a, b, score in candidates:
        if a in used_left or b in used_right:
            log.info(
                "fuzzy name match: %r <-> %r (score=%.1f, threshold=%d) lost the "
                "one-to-one assignment to a higher-ranked candidate and was dropped",
                a, b, score, threshold,
            )
            continue
        used_left.add(a)
        used_right.add(b)
        out.append((a, b, score))
        log.info(
            "fuzzy name match: %r <-> %r (score=%.1f, threshold=%d)",
            a, b, score, threshold,
        )
    return out


FUZZY_MATCH_SCHEMA = {
    "eodhd_ticker": pl.Utf8,
    "fmp_ticker": pl.Utf8,
    "name_eodhd": pl.Utf8,
    "name_fmp": pl.Utf8,
    "score": pl.Float64,
    "low_confidence": pl.Boolean,
}


def _ambiguous_names(pairs: list[TickerPair]) -> set[str]:
    """Names carried by more than one row -- unusable for name matching."""
    seen: set[str] = set()
    dupes: set[str] = set()
    for p in pairs:
        if p.name in seen:
            dupes.add(p.name)
        seen.add(p.name)
    return dupes


def fuzzy_match_pairs(ticker_map: TickerMap, threshold: int) -> pl.DataFrame:
    """Company-name candidates for tickers.csv rows that name a company at
    only one vendor.

    A row with both eodhd_ticker and fmp_ticker filled is already an
    explicit pair and never enters this matching -- an explicit row always
    wins over any fuzzy candidate, by construction, since this function
    never looks at those rows in the first place. A row with only one
    ticker filled but a name gives match_by_name something to work with:
    it is the only source of company names anywhere in this project, since
    the vendor payloads normalize() reads carry no company-name field.

    low_confidence flags a score in the lower half of the range between the
    threshold and a perfect match (100) -- derived from the configured
    threshold rather than a second literal, so raising or lowering
    fuzzy_threshold moves the flag with it instead of leaving it stranded
    at a fixed cutoff.

    Shared by unify.canonical_ticker (to fill gaps in the ticker map) and
    the dashboard's ticker-mapping view (to show the confidence and flag
    weak matches), so the two never compute different answers about the
    same fuzzy match.
    """
    # Keyed on name, so two single-sided rows sharing a name would collapse
    # to whichever came last in the CSV -- silently, and before
    # match_by_name's one-to-one guard and loser logging could ever run.
    # An ambiguous name cannot be resolved by name matching, so those rows
    # are excluded and reported rather than resolved arbitrarily.
    eod_side = [
        p for p in ticker_map.pairs
        if p.eodhd_ticker and not p.fmp_ticker and p.name
    ]
    fmp_side = [
        p for p in ticker_map.pairs
        if p.fmp_ticker and not p.eodhd_ticker and p.name
    ]
    ambiguous = _ambiguous_names(eod_side) | _ambiguous_names(fmp_side)
    if ambiguous:
        log.warning(
            "%s company name(s) appear on more than one unmapped ticker row, so "
            "they cannot be matched by name and are skipped: %s. Add an explicit "
            "eodhd_ticker/fmp_ticker pair for them in the ticker file.",
            len(ambiguous), ", ".join(sorted(ambiguous)[:_LOG_SAMPLE]),
        )

    eod_only = {p.name: p.eodhd_ticker for p in eod_side if p.name not in ambiguous}
    fmp_only = {p.name: p.fmp_ticker for p in fmp_side if p.name not in ambiguous}

    if not eod_only or not fmp_only:
        return pl.DataFrame(schema=FUZZY_MATCH_SCHEMA)

    matches = match_by_name(list(eod_only), list(fmp_only), threshold)
    if not matches:
        return pl.DataFrame(schema=FUZZY_MATCH_SCHEMA)

    margin = (threshold + 100) / 2
    rows = [
        {
            "eodhd_ticker": eod_only[eod_name],
            "fmp_ticker": fmp_only[fmp_name],
            "name_eodhd": eod_name,
            "name_fmp": fmp_name,
            "score": float(score),
            "low_confidence": score < margin,
        }
        for eod_name, fmp_name, score in matches
    ]
    return pl.DataFrame(rows, schema=FUZZY_MATCH_SCHEMA)

