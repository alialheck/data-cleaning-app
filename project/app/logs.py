"""Structured logs: one JSON object per line.

Requests are logged by route pattern, never by URL, so file names (which can
name people) do not end up in the logs.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import time
from contextvars import ContextVar

request_id: ContextVar[str] = ContextVar("request_id", default="")
logger = logging.getLogger("data_cleaning_app")
_STANDARD = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {"time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
                 "level": record.levelname, "logger": record.name,
                 "message": record.getMessage()}
        if request_id.get():
            entry["request_id"] = request_id.get()
        entry.update({k: v for k, v in record.__dict__.items() if k not in _STANDARD})
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


def setup() -> None:
    if any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())
    logger.propagate = False


class RequestLog:
    """Gives every request an id and logs its outcome (static files excepted)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"].startswith(("/static/", "/logo/")):
            return await self.app(scope, receive, send)
        rid, started, status = secrets.token_hex(6), time.perf_counter(), 500
        token = request_id.set(rid)

        async def stamped(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message.setdefault("headers", []).append((b"x-request-id", rid.encode()))
            await send(message)

        try:
            await self.app(scope, receive, stamped)
        finally:
            user = (scope.get("state") or {}).get("user")
            logger.info("request", extra={
                "method": scope["method"],
                "route": getattr(scope.get("route"), "path", "-"), "status": status,
                "ms": round((time.perf_counter() - started) * 1000),
                "user": user["id"] if user else None})
            request_id.reset(token)
