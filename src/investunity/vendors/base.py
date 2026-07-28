"""Shared HTTP fetching with retry and rate limiting."""
from __future__ import annotations

import logging
import re
import time
from typing import Any

import requests

from investunity.config import Settings

log = logging.getLogger(__name__)


def _redact(text: str) -> str:
    """Redact sensitive query parameter values from a string.

    Replaces the values of api_token, apikey, and api_key (case-insensitive)
    with ***, while preserving the rest of the string. Handles exception text
    that may contain an embedded URL with query parameters.
    """
    return re.sub(
        r'((?:api_token|apikey|api_key)\s*=\s*)[^\s&?]+',
        r'\1***',
        text,
        flags=re.IGNORECASE,
    )


def fetch_json(
    url: str,
    params: dict[str, Any],
    settings: Settings,
) -> tuple[bool, Any, int | None]:
    """GET a JSON payload. Returns (ok, payload, status_code).

    Retries on transport errors and 5xx. A 4xx is not retried -- the request
    is wrong and repeating it will not help.
    """
    last_status: int | None = None
    for attempt in range(1, settings.retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=settings.timeout_seconds)
            last_status = resp.status_code
            if resp.status_code == 200:
                return True, resp.json(), 200
            if 400 <= resp.status_code < 500:
                log.warning("%s returned %s; not retrying", _redact(url), resp.status_code)
                return False, None, resp.status_code
            log.warning(
                "%s returned %s (attempt %s/%s)",
                _redact(url), resp.status_code, attempt, settings.retries,
            )
        except (requests.RequestException, ValueError) as exc:
            log.warning(
                "%s failed: %s: %s (attempt %s/%s)",
                _redact(url), type(exc).__name__, _redact(str(exc)), attempt, settings.retries,
            )
        if attempt < settings.retries:
            time.sleep(settings.sleep_between_calls * attempt)
    return False, None, last_status
