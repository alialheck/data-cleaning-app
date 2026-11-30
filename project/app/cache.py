"""Two cache layers in front of the database and the files.

    L1  this process's memory: bounded by entries and bytes, TTL, LRU
    L2  Redis (``REDIS_CACHE_URL``): shared by every process, its own instance
        with its own memory limit and eviction - never the Celery broker, so
        evicting cache entries can never drop a queued task
    L3  the database (rules, answers) and L4 the files (Parquet, outputs) are
        the permanent stores; nothing lives only in a cache

Rules every entry follows:
* the key always contains the owner (an account's folder id, or "shared"):
  nobody's cached data can be served to someone else;
* keys are SHA-256 of their parts, and whatever an entry depends on is one of
  the parts (file fingerprint, options, the rule-library stamp, the engine's
  own code), so a change makes a new key instead of a stale hit;
* values are JSON (never pickle: nothing in a cache can run code), compressed,
  and signed with HMAC: an entry written by anything that does not know the
  secret is ignored (cache poisoning);
* one computation per key at a time (``get_or_compute``): in-process lock, plus
  a short Redis lock across processes - a stampede waits for the first result;
* Redis trouble never fails a request: the cache is skipped for 30 s.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
import zlib
from collections import OrderedDict

logger = logging.getLogger("data_cleaning_app")
MISS = object()


def _int(name, default):
    try:
        return max(0, int(os.environ.get(name) or default))
    except ValueError:
        return default


class LocalCache:
    """L1: a thread-safe LRU with a TTL, bounded by entries and by bytes."""

    def __init__(self, max_items=512, max_bytes=64 * 1024 * 1024):
        self.max_items, self.max_bytes = max_items, max_bytes
        self._data: OrderedDict[str, tuple[float, int, object]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return MISS
            if item[0] < time.monotonic():
                self._drop(key)
                return MISS
            self._data.move_to_end(key)
            return item[2]

    def set(self, key, value, ttl, size):
        if size > self.max_bytes // 4:
            return                                      # one entry never takes the cache
        with self._lock:
            if key in self._data:
                self._drop(key)
            self._data[key] = (time.monotonic() + ttl, size, value)
            self._bytes += size
            while self._data and (len(self._data) > self.max_items or self._bytes > self.max_bytes):
                self._drop(next(iter(self._data)))

    def delete(self, key):
        with self._lock:
            if key in self._data:
                self._drop(key)

    def _drop(self, key):
        self._bytes -= self._data.pop(key)[1]

    def clear(self):
        with self._lock:
            self._data.clear()
            self._bytes = 0

    def size(self):
        return len(self._data), self._bytes


def _secret() -> bytes:
    """CACHE_SECRET, or a random one kept next to the rule library (0600)."""
    if os.environ.get("CACHE_SECRET"):
        return os.environ["CACHE_SECRET"].encode()
    from app.etl.rule_store import db_path

    path = db_path().parent / "cache.key"
    try:
        return path.read_bytes()
    except OSError:
        path.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_bytes(32)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(key)
            return key
        except FileExistsError:
            return path.read_bytes()


def _plain(value):
    """Dates as the API writes them (ISO), anything else as text."""
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


class Cache:
    PREFIX = "dc:v1:"

    def __init__(self):
        self.local = LocalCache(_int("CACHE_L1_ITEMS", 512), _int("CACHE_L1_MB", 64) * 1024 * 1024)
        self.max_value = _int("CACHE_MAX_VALUE_KB", 4096) * 1024
        self._redis = None
        self._redis_url = None
        self._down_until = 0.0
        self._key = None
        self._flights: dict[str, threading.Lock] = {}
        self._flights_lock = threading.Lock()
        self.counts: dict[str, dict[str, int]] = {}

    # ---- plumbing ----------------------------------------------------------
    def redis(self):
        url = os.environ.get("REDIS_CACHE_URL")
        if not url or time.monotonic() < self._down_until:
            return None
        if self._redis is None or self._redis_url != url:
            import redis

            self._redis = redis.Redis.from_url(url, socket_timeout=0.5, socket_connect_timeout=0.5)
            self._redis_url = url
        return self._redis

    def use_redis(self, client):
        """Tests: a fake Redis."""
        self._redis, self._redis_url, self._down_until = client, os.environ.get("REDIS_CACHE_URL"), 0.0

    def _broken(self, exc):
        logger.warning("cache: Redis unavailable, skipped for 30 s (%s)", exc)
        self._down_until = time.monotonic() + 30

    def _count(self, ns, what):
        bucket = self.counts.setdefault(ns, {"l1_hit": 0, "l2_hit": 0, "miss": 0, "set": 0,
                                             "rejected": 0})
        bucket[what] += 1

    def _signing_key(self):
        if self._key is None:
            self._key = _secret()
        return self._key

    def key(self, ns: str, owner: str | None, parts) -> str:
        digest = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str,
                                           ensure_ascii=False).encode("utf-8")).hexdigest()
        return f"{self.PREFIX}{ns}:{owner or 'shared'}:{digest}"

    def _pack(self, key, value) -> bytes | None:
        raw = zlib.compress(json.dumps(value, ensure_ascii=False, default=_plain).encode("utf-8"), 3)
        if len(raw) > self.max_value:
            return None
        mac = hmac.new(self._signing_key(), key.encode() + raw, "sha256").digest()
        return mac + raw

    def _unpack(self, key, blob):
        mac, raw = blob[:32], blob[32:]
        if not hmac.compare_digest(mac, hmac.new(self._signing_key(), key.encode() + raw,
                                                 "sha256").digest()):
            return MISS                                    # not written by us: ignored
        return json.loads(zlib.decompress(raw))

    # ---- the API -------------------------------------------------------------
    def get(self, ns, owner, parts, *, local=True):
        key = self.key(ns, owner, parts)
        if local:
            value = self.local.get(key)
            if value is not MISS:
                self._count(ns, "l1_hit")
                return value
        client = self.redis()
        if client is not None:
            try:
                blob = client.get(key)
            except Exception as exc:  # noqa: BLE001 - the cache is optional
                self._broken(exc)
                blob = None
            if blob is not None:
                value = self._unpack(key, blob)
                if value is MISS:
                    self._count(ns, "rejected")
                else:
                    self._count(ns, "l2_hit")
                    if local:
                        self.local.set(key, value, 60, len(blob))
                    return value
        self._count(ns, "miss")
        return MISS

    def set(self, ns, owner, parts, value, ttl, *, local=True):
        key = self.key(ns, owner, parts)
        blob = self._pack(key, value)
        if blob is None:
            return
        self._count(ns, "set")
        if local:
            self.local.set(key, value, ttl, len(blob))
        client = self.redis()
        if client is not None:
            try:
                client.set(key, blob, ex=int(ttl))
            except Exception as exc:  # noqa: BLE001
                self._broken(exc)

    def delete(self, ns, owner, parts):
        key = self.key(ns, owner, parts)
        self.local.delete(key)
        client = self.redis()
        if client is not None:
            try:
                client.delete(key)
            except Exception as exc:  # noqa: BLE001
                self._broken(exc)

    def get_or_compute(self, ns, owner, parts, compute, ttl, *, local=True, wait=10.0):
        """The cached value, or ``compute()`` - computed once per key at a time."""
        value = self.get(ns, owner, parts, local=local)
        if value is not MISS:
            return value
        key = self.key(ns, owner, parts)
        with self._flights_lock:
            flight = self._flights.setdefault(key, threading.Lock())
        with flight:                                    # same process: one computes
            value = self.get(ns, owner, parts, local=local)
            if value is not MISS:
                return value
            client, mine = self.redis(), False
            if client is not None:                      # other processes: one computes
                try:
                    mine = bool(client.set(key + ":lock", b"1", nx=True, ex=int(wait) + 5))
                    deadline = time.monotonic() + wait
                    while not mine and time.monotonic() < deadline:
                        time.sleep(0.05)
                        value = self.get(ns, owner, parts, local=local)
                        if value is not MISS:
                            return value
                        mine = bool(client.set(key + ":lock", b"1", nx=True, ex=int(wait) + 5))
                except Exception as exc:  # noqa: BLE001
                    self._broken(exc)
            try:
                value = compute()
                self.set(ns, owner, parts, value, ttl, local=local)
                return value
            finally:
                if mine:
                    try:
                        client.delete(key + ":lock")
                    except Exception:  # noqa: BLE001
                        pass
                with self._flights_lock:
                    self._flights.pop(key, None)

    def stats(self):
        items, size = self.local.size()
        totals = {ns: {**c, "hit_rate": round((c["l1_hit"] + c["l2_hit"]) / max(
            1, c["l1_hit"] + c["l2_hit"] + c["miss"]), 3)} for ns, c in self.counts.items()}
        return {"l1_items": items, "l1_bytes": size, "redis": self.redis() is not None,
                "namespaces": totals}


_ENGINE = None


def engine_version() -> str:
    """A hash of the cleaning engine's own code: a cached profile or result made
    by other code is never served (every edit of app/etl changes it)."""
    global _ENGINE
    if _ENGINE is None:
        from pathlib import Path

        root = Path(__file__).resolve().parent
        digest = hashlib.sha256()
        for f in sorted([*root.glob("etl/**/*.py"), root / "reader.py", root / "pipeline.py"]):
            digest.update(f.read_bytes())
        _ENGINE = digest.hexdigest()[:16]
    return _ENGINE


cache = Cache()
