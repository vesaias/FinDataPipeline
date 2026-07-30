"""EODHD client. Fundamentals only -- see the scope constraint."""
from __future__ import annotations

from typing import Any

from findatapipeline.config import ENV_PREFIX, MissingCredentialError, Settings
from findatapipeline.vendors.base import fetch_json

ENDPOINTS: tuple[str, ...] = ("fundamentals",)


def build_url(settings: Settings, endpoint: str, ticker: str) -> tuple[str, dict[str, Any]]:
    if endpoint not in ENDPOINTS:
        raise ValueError(f"unsupported EODHD endpoint {endpoint!r}")
    if not settings.eodhd_api_token:
        raise MissingCredentialError(
            "eodhd_api_token is not set. Add it to settings.toml under "
            f"[credentials], or set {ENV_PREFIX}EODHD_API_TOKEN."
        )
    url = f"{settings.eodhd_base_url}/{endpoint}/{ticker}"
    params = {"api_token": settings.eodhd_api_token, "fmt": "json"}
    return url, params


def fetch_ticker(settings: Settings, ticker: str) -> tuple[dict[str, Any], list[str]]:
    """Fetch every supported endpoint for one ticker.

    Returns (payloads keyed by endpoint, names of the endpoints that failed).
    Returning the failures rather than swallowing them is the point: an
    endpoint that returned nothing used to leave no trace at all, so the run
    summary counted the ticker as fetched.
    """
    out: dict[str, Any] = {}
    failed: list[str] = []
    for endpoint in ENDPOINTS:
        url, params = build_url(settings, endpoint, ticker)
        ok, payload, status = fetch_json(url, params, settings)
        if ok:
            out[endpoint] = payload
        else:
            failed.append(f"{endpoint} (status {status})" if status else endpoint)
    return out, failed
