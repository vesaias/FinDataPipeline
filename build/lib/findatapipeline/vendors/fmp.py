"""FMP client. The three fundamental statements only."""
from __future__ import annotations

from typing import Any

from findatapipeline.config import ENV_PREFIX, MissingCredentialError, Settings
from findatapipeline.vendors.base import fetch_json

ENDPOINTS: tuple[str, ...] = (
    "income-statement",
    "balance-sheet-statement",
    "cash-flow-statement",
)


def build_url(settings: Settings, endpoint: str, ticker: str) -> tuple[str, dict[str, Any]]:
    if endpoint not in ENDPOINTS:
        raise ValueError(f"unsupported FMP endpoint {endpoint!r}")
    if not settings.fmp_api_key:
        raise MissingCredentialError(
            "fmp_api_key is not set. Add it to settings.toml under "
            f"[credentials], or set {ENV_PREFIX}FMP_API_KEY."
        )
    url = f"{settings.fmp_base_url}/{endpoint}"
    params = {"symbol": ticker, "apikey": settings.fmp_api_key}
    return url, params


def fetch_ticker(settings: Settings, ticker: str) -> tuple[dict[str, Any], list[str]]:
    """Fetch every statement, for every configured period, for one ticker.

    Returns (payloads keyed by "<endpoint>/<period>", names of the keys that
    failed). Unlike EODHD, whose single fundamentals payload carries annual
    and quarterly together, FMP needs one request per period -- so the key
    includes the period, and the raw files land in a per-period directory.
    Keying on the endpoint alone made the second period overwrite the first.

    settings.fmp_periods drives this. It defaulted to annual only, which
    meant the reconciliation report claimed FMP was missing every quarterly
    fact it had never been asked for.
    """
    out: dict[str, Any] = {}
    failed: list[str] = []
    for endpoint in ENDPOINTS:
        for period in settings.fmp_periods:
            url, params = build_url(settings, endpoint, ticker)
            params["period"] = period
            key = f"{endpoint}/{period}"
            ok, payload, status = fetch_json(url, params, settings)
            if ok:
                out[key] = payload
            else:
                failed.append(f"{key} (status {status})" if status else key)
    return out, failed
