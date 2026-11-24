"""Request size limits, enforced while the body arrives (before it is parsed)."""

from __future__ import annotations

import os

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB") or 200)
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_OTHER_BYTES = 1024 * 1024
FORM_OVERHEAD = 64 * 1024                  # multipart boundaries and options
UPLOAD_PATHS = {"/upload", "/clean-batch", "/jobs"}   # the limit is per request


def limit_for(path):
    return MAX_UPLOAD_BYTES + FORM_OVERHEAD if path in UPLOAD_PATHS else MAX_OTHER_BYTES


def too_large(path):
    if path in UPLOAD_PATHS:
        return f"This upload is larger than the {MAX_UPLOAD_MB} MB limit."
    return "The request is too large."


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]
        limit = limit_for(path)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            return await JSONResponse({"detail": too_large(path)}, 413)(scope, receive, send)

        received = 0

        async def counted():
            # chunked requests declare no length, so the bytes are counted too
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, too_large(path))
            return message

        await self.app(scope, counted, send)
