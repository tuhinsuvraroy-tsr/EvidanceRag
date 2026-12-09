"""Logging configuration.

Policy: log identifiers, statuses, error categories and timings — never document text,
retrieved passages or full user questions.
"""

from __future__ import annotations

import contextvars
import logging

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if any(getattr(h, "_evidencerag", False) for h in root.handlers):
        root.setLevel(level.upper())
        return
    handler = logging.StreamHandler()
    handler._evidencerag = True  # type: ignore[attr-defined]
    handler.addFilter(_RequestIdFilter())
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(level.upper())
    # Third-party libraries can log request bodies at DEBUG; keep them quiet.
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub", "multipart"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
