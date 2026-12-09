"""Retry delay for Google API errors.

On HTTP 429 the Gemini API returns ``error.details[]`` with a ``google.rpc.RetryInfo`` entry such as
``{"retryDelay": "37s"}``. Waiting that long (capped) is far more effective against per-minute quotas
than a short exponential backoff.
"""

from __future__ import annotations

import re

import httpx

MAX_RETRY_DELAY_S = 60.0


def retry_delay_s(response: httpx.Response | None, fallback: float) -> float:
    if response is not None:
        header = response.headers.get("retry-after")
        if header and header.isdigit():
            return min(float(header), MAX_RETRY_DELAY_S)
        try:
            details = response.json().get("error", {}).get("details", [])
        except ValueError:
            details = []
        for detail in details:
            match = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(detail.get("retryDelay", "")))
            if match:
                return min(float(match.group(1)) + 0.5, MAX_RETRY_DELAY_S)
    return fallback
