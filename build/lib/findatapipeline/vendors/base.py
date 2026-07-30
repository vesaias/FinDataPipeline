"""Shared HTTP fetching with retry and rate limiting.

sleep_between_calls is an inter-request delay: every completed request is
followed by it, whatever the outcome. It used to run only inside the retry
loop after a failure, which meant a healthy run never paused at all -- with
max_workers parallel workers and no delay, a large fetch walked straight
into the vendors' rate limits, and those 429s were then classified as
non-retryable 4xx and dropped.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any

import requests

from findatapipeline.config import Settings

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


# 429 is a 4xx by status class but not by meaning: the request is well
# formed and the only thing wrong with it is that it arrived too soon.
# Repeating it is exactly the right response, unlike every other 4xx.
TOO_MANY_REQUESTS = 429


def fetch_json(
    url: str,
    params: dict[str, Any],
    settings: Settings,
) -> tuple[bool, Any, int | None]:
    """GET a JSON payload. Returns (ok, payload, status_code).

    Retries on transport errors, 5xx and 429. Any other 4xx is not retried --
    the request is wrong and repeating it will not help.

    Every completed attempt is followed by settings.sleep_between_calls, so
    the delay applies to healthy traffic and not merely to recovery. Retries
    additionally back off, multiplying that delay by the attempt number.
    """
    last_status: int | None = None
    for attempt in range(1, settings.retries + 1):
        retryable = True
        try:
            resp = requests.get(url, params=params, timeout=settings.timeout_seconds)
            last_status = resp.status_code
            if resp.status_code == 200:
                payload = resp.json()
                time.sleep(settings.sleep_between_calls)
                return True, payload, 200
            if resp.status_code == TOO_MANY_REQUESTS:
                log.warning(
                    "%s returned %s (rate limited); retrying (attempt %s/%s). "
                    "Consider raising sleep_between_calls or lowering max_workers.",
                    _redact(url), resp.status_code, attempt, settings.retries,
                )
            elif 400 <= resp.status_code < 500:
                log.warning("%s returned %s; not retrying", _redact(url), resp.status_code)
                retryable = False
            else:
                log.warning(
                    "%s returned %s (attempt %s/%s)",
                    _redact(url), resp.status_code, attempt, settings.retries,
                )
        except (requests.RequestException, ValueError) as exc:
            log.warning(
                "%s failed: %s: %s (attempt %s/%s)",
                _redact(url), type(exc).__name__, _redact(str(exc)), attempt, settings.retries,
            )

        if not retryable:
            time.sleep(settings.sleep_between_calls)
            return False, None, last_status
        # Back off before another attempt; otherwise just pace the next call.
        time.sleep(settings.sleep_between_calls * (attempt if attempt < settings.retries else 1))
    return False, None, last_status
