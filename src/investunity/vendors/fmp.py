"""FMP client. The three fundamental statements only."""
from __future__ import annotations

from typing import Any

from investunity.config import ENV_PREFIX, MissingCredentialError, Settings
from investunity.vendors.base import fetch_json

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


def fetch_ticker(settings: Settings, ticker: str, period: str = "annual") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for endpoint in ENDPOINTS:
        url, params = build_url(settings, endpoint, ticker)
        params["period"] = period
        ok, payload, _ = fetch_json(url, params, settings)
        if ok:
            out[endpoint] = payload
    return out
