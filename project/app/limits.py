"""Overload protection: request sizes, slow senders, rates, and admission to the
CPU- and memory-heavy work."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import HTTPException
from starlette.responses import JSONResponse

from app import config
from app.workers import Pool

UPLOAD_PATHS = {"/upload", "/clean-batch", "/jobs"}   # the limit is per request
_FORM_OVERHEAD = 64 * 1024                 # multipart boundaries and options


def limit_for(path: str) -> int:
    return config.MAX_UPLOAD_BYTES + _FORM_OVERHEAD if path in UPLOAD_PATHS else config.MAX_OTHER_BYTES


def _too_large(path: str) -> str:
    if path in UPLOAD_PATHS:
        return f"This upload is larger than the {config.MAX_UPLOAD_MB} MB limit."
    return "The request is too large."


def busy(message: str, retry_after: int = 10) -> HTTPException:
    return HTTPException(503, message, headers={"Retry-After": str(retry_after)})


class BodyLimit:
    """Counts every body while it arrives; also ends senders that go silent and
    keeps the total being received at once within bounds."""

    def __init__(self, app):
        self.app = app
        self.receiving = 0                 # bytes of uploads in flight

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]
        limit = limit_for(path)
        header = dict(scope["headers"]).get(b"content-length", b"")
        declared = int(header) if header.isdigit() else 0

        async def refuse(status, text, **headers):
            await JSONResponse({"detail": text}, status, headers=headers)(scope, receive, send)

        if declared > limit:
            return await refuse(413, _too_large(path))
        if self.receiving + declared > config.MAX_RECEIVING_BYTES:
            return await refuse(503, "The server is receiving too many files right now. "
                                     "Please try again in a moment.", **{"Retry-After": "15"})

        received, finished = 0, False

        async def counted():
            # chunked requests declare no length, so the bytes are counted too
            nonlocal received, finished
            if finished:                   # later calls only wait for a disconnect
                return await receive()
            try:
                message = await asyncio.wait_for(receive(), config.BODY_IDLE_SECONDS)
            except asyncio.TimeoutError:
                raise HTTPException(408, "The upload stopped arriving.") from None
            received += len(message.get("body", b""))
            finished = not message.get("more_body", False)
            if received > limit:
                raise HTTPException(413, _too_large(path))
            return message

        self.receiving += declared
        try:
            await self.app(scope, counted, send)
        finally:
            self.receiving -= declared


class RateLimiter:
    """A token bucket per key: short bursts pass, sustained floods do not."""

    def __init__(self, per_minute: int, burst: int | None = None):
        self.rate, self.burst = per_minute / 60, burst or max(1, per_minute // 2)
        self._buckets: dict[str, tuple[float, float]] = {}
        self._swept = 0.0

    def allow(self, key: str) -> bool:
        if self.rate <= 0:
            return True
        now = time.monotonic()
        if now - self._swept > 300:        # full buckets carry no information
            self._buckets = {k: v for k, v in self._buckets.items()
                             if v[0] + (now - v[1]) * self.rate < self.burst}
            self._swept = now
        tokens, last = self._buckets.get(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        allowed = tokens >= 1
        self._buckets[key] = (tokens - 1 if allowed else tokens, now)
        return allowed


class Gate:
    """Bounded, fair admission to a few threads (or the worker process each drives).

    Waiting happens on the event loop, so a full house never uses up the threads
    the rest of the app needs.  Each user holds at most ``per_user`` places at a
    time, so one person's fifty files do not push everyone else back, and large
    files take turns so that their memory does not add up.
    """

    def __init__(self, slots: int, *, per_user: int, queue: int, wait: float, name: str,
                 processes: Pool | None = None):
        self.slots, self.per_user, self.queue, self.wait = slots, per_user, queue, wait
        self.pool = ThreadPoolExecutor(slots, thread_name_prefix=name)
        self.processes = processes
        self.waiting = self.running = 0
        self._loop = None

    def _bind(self):
        loop = asyncio.get_running_loop()
        if self._loop is not loop:         # tests run several loops
            self._loop, self._free = loop, asyncio.Semaphore(self.slots)
            self._large = asyncio.Semaphore(config.LARGE_CONCURRENCY)
            self._users: dict[str, list] = {}
            self.waiting = self.running = 0

    @asynccontextmanager
    async def _place(self, user: str, large: bool):
        if self.waiting >= self.queue:
            raise busy("The server is very busy. Please try again in a moment.")
        entry = self._users.setdefault(user, [asyncio.Semaphore(self.per_user), 0])
        entry[1] += 1
        self.waiting += 1
        held = []
        try:
            try:
                async with asyncio.timeout(self.wait):
                    for semaphore in (entry[0], *([self._large] if large else ()), self._free):
                        await semaphore.acquire()
                        held.append(semaphore)
            except TimeoutError:
                raise busy("The server is very busy. Please try again in a moment.", 20) from None
            finally:
                self.waiting -= 1
            self.running += 1
            try:
                yield
            finally:
                self.running -= 1
        finally:
            for semaphore in reversed(held):
                semaphore.release()
            entry[1] -= 1
            if not entry[1]:
                self._users.pop(user, None)

    async def run(self, user: str, fn, *args, still_wanted=None, size: int = 0):
        """``fn(*args)``, once it is this user's turn.  ``size``: bytes of the file."""
        self._bind()
        if self.processes is not None:
            fn, args = self.processes.call, (fn, *args)
        async with self._place(user, size > config.LARGE_FILE_BYTES):
            if still_wanted is not None and not await still_wanted():
                raise HTTPException(499, "The client went away.")
            # a thread cannot be stopped: a cancelled request's work runs to its
            # end, still inside the pool's limit
            return await asyncio.shield(asyncio.get_running_loop().run_in_executor(
                self.pool, fn, *args))


processes = Pool(config.HEAVY_PROCESSES, max_jobs=config.WORKER_MAX_JOBS,
                 timeout=config.HEAVY_SECONDS)
heavy = Gate(config.HEAVY_PROCESSES or config.HEAVY_CONCURRENCY, per_user=config.HEAVY_PER_USER,
             queue=config.HEAVY_QUEUE, wait=config.HEAVY_WAIT_SECONDS, name="heavy",
             processes=processes)
# password hashing is deliberately slow: it gets its own few threads
signin = Gate(config.LOGIN_CONCURRENCY, per_user=10_000, queue=2000, wait=60, name="signin")
# each rule test starts a process of its own
sandbox = Gate(2, per_user=1, queue=50, wait=60, name="sandbox")
requests = RateLimiter(config.RATE_PER_MINUTE)
