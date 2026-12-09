"""API authentication and rate limiting.

* Bearer token: when ``EVIDENCERAG_API_TOKEN`` is set, every endpoint except /api/health requires
  ``Authorization: Bearer <token>`` (constant-time comparison). In the Docker image the UI and API run
  in one container and the token is generated at start-up, so the API is never callable without it.
* User sessions: endpoints that touch user data also require ``X-EvidenceRAG-Session: <token>``, the
  token returned by /api/auth/login (see services/accounts.py). Documents and chats are scoped to that user.
* Rate limiting: a small in-memory sliding window per client, protecting the paid/quota-limited
  Gemini API and the upload pipeline from abuse on a public demo. Single-process only (documented).
"""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status

SESSION_HEADER = "x-evidencerag-session"


def check_token(request: Request, expected: str | None) -> None:
    if expected is None:
        return
    header = request.headers.get("authorization", "")
    scheme, _, supplied = header.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(supplied.encode(), expected.encode()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "unauthorized", "message": "Missing or invalid API token."},
            headers={"WWW-Authenticate": "Bearer"},
        )


class RateLimiter:
    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = limit
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                retry = int(self.window_s - (now - hits[0])) + 1
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail={"code": "rate_limited", "message": f"Too many requests. Retry in {retry}s."},
                    headers={"Retry-After": str(retry)},
                )
            hits.append(now)


def client_key(request: Request) -> str:
    # The UI forwards the end user's session id; fall back to the peer address.
    return request.headers.get("x-evidencerag-client") or (request.client.host if request.client else "unknown")
