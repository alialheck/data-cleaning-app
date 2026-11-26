"""Redis-backed job registry - "the brain".

One ``POST /jobs`` request can drop several files into a single *job*; each file
becomes an independent Celery task (``pipeline.run_file``).  This module is the
shared state those tasks and the ``/jobs`` routes read and write.  It is not
Celery-aware - just plain Redis hashes - so a job's progress stays visible even
if a worker dies.

Keys (Redis db 2 by default; every key gets a TTL):

    job:{id}         hash   id, owner, status, created_at, updated_at, total, options
    job:{id}:files   hash   {source_filename: json blob}   one entry per file
    jobs             zset   {id: created_timestamp}         index for the sweep
    jobs:{owner}     zset   {id: created_timestamp}         one account's jobs

``owner`` is the account's private folder id: a job is only visible to it.

Per-file blob::

    {"name", "status": pending|running|done|failed, "task_id", "attempts", "error",
     "summary"}

Job ``status`` is always *derived* from the per-file statuses (never trusted
from the hash), so concurrent workers and task retries cannot corrupt it:

    all files done/failed  ->  "completed"
    any file running/done/failed  ->  "running"
    otherwise  ->  "pending"
    ... and "stalled" if a pending/running job has not been touched for
    ``JOB_STALE_SECONDS`` (a worker was probably lost).
"""

import json
import os
import time
import uuid

import redis

from app.config import MAX_ACTIVE_JOB_FILES, REDIS_TIMEOUT, TASK_MAX_ATTEMPTS

JOB_STORE_URL = os.environ.get("JOB_STORE_URL", "redis://localhost:6379/2")
JOB_TTL_SECONDS = int(os.environ.get("JOB_TTL_SECONDS", 60 * 60 * 24 * 7))
JOB_STALE_SECONDS = int(os.environ.get("JOB_STALE_SECONDS", 60 * 20))

FILE_STATUSES = ("pending", "running", "done", "failed")

_client = None


def get_client():
    """Lazily-created module-level Redis client (``decode_responses=True``)."""
    global _client
    if _client is None:
        # never wait for a Redis that does not answer
        _client = redis.Redis.from_url(
            JOB_STORE_URL, decode_responses=True, socket_timeout=REDIS_TIMEOUT,
            socket_connect_timeout=REDIS_TIMEOUT, health_check_interval=30)
    return _client


def set_client(client):
    """Swap the client - used by tests to inject an in-memory fake."""
    global _client
    _client = client


def _job_key(job_id):
    return f"job:{job_id}"


def _owner_key(owner):
    return f"jobs:{owner}"


def _files_key(job_id):
    return f"job:{job_id}:files"


def _new_file_blob(name):
    return {
        "name": name, "status": "pending",
        "task_id": None, "attempts": 0, "error": None, "summary": None,
    }


class TooManyFiles(Exception):
    """The account already has as many files queued as it may."""


def active_files(owner):
    """How many of the owner's files are still queued or running."""
    r = get_client()
    recent = r.zrangebyscore(_owner_key(owner), time.time() - JOB_STALE_SECONDS, "+inf")
    if not recent:
        return 0
    pipe = r.pipeline()
    for job_id in recent:
        pipe.hvals(_files_key(job_id))
    return sum(json.loads(blob)["status"] in ("pending", "running")
               for blobs in pipe.execute() for blob in blobs)


def create_job(owner, source_filenames, options=None):
    """Register ``owner``'s job over ``source_filenames``; return its id."""
    r = get_client()
    if active_files(owner) + len(source_filenames) > MAX_ACTIVE_JOB_FILES:
        raise TooManyFiles(f"You can have {MAX_ACTIVE_JOB_FILES} files waiting at a time.")
    job_id = uuid.uuid4().hex
    now = time.time()
    key, files_key = _job_key(job_id), _files_key(job_id)

    pipe = r.pipeline()
    pipe.hset(key, mapping={
        "id": job_id,
        "owner": owner,
        "status": "pending",
        "created_at": now,
        "updated_at": now,
        "total": len(source_filenames),
        "options": json.dumps(options or {}),
    })
    if source_filenames:
        pipe.hset(files_key, mapping={
            name: json.dumps(_new_file_blob(name)) for name in source_filenames
        })
    pipe.zadd("jobs", {job_id: now})
    pipe.zadd(_owner_key(owner), {job_id: now})
    pipe.zremrangebyscore(_owner_key(owner), 0, now - JOB_TTL_SECONDS)
    pipe.expire(_owner_key(owner), JOB_TTL_SECONDS)
    pipe.expire(key, JOB_TTL_SECONDS)
    pipe.expire(files_key, JOB_TTL_SECONDS)
    pipe.execute()

    _sweep(r)
    return job_id


def _write_file(job_id, name, **changes):
    r = get_client()
    key, files_key = _job_key(job_id), _files_key(job_id)

    raw = r.hget(files_key, name)
    blob = json.loads(raw) if raw else _new_file_blob(name)
    blob.update(changes)

    now = time.time()
    derived = _derive_status(r, job_id, pending_blob=(name, blob))
    pipe = r.pipeline()
    pipe.hset(files_key, name, json.dumps(blob))
    pipe.hset(key, "updated_at", now)
    pipe.hset(key, "status", derived)
    pipe.expire(key, JOB_TTL_SECONDS)
    pipe.expire(files_key, JOB_TTL_SECONDS)
    pipe.execute()


def _iter_file_blobs(r, job_id, pending_blob=None):
    raw = r.hgetall(_files_key(job_id))
    blobs = {name: json.loads(v) for name, v in raw.items()}
    if pending_blob is not None:          # include a not-yet-flushed change
        blobs[pending_blob[0]] = pending_blob[1]
    return list(blobs.values())


def _derive_status(r, job_id, *, pending_blob=None):
    blobs = _iter_file_blobs(r, job_id, pending_blob)
    total = int(r.hget(_job_key(job_id), "total") or len(blobs))
    statuses = [b["status"] for b in blobs]
    done_failed = sum(s in ("done", "failed") for s in statuses)

    if blobs and done_failed >= total:
        return "completed"
    if any(s in ("running", "done", "failed") for s in statuses):
        return "running"
    return "pending"


def queue_status():
    """Files waiting for a worker, and how fast Redis answers."""
    started = time.perf_counter()
    get_client().ping()
    ms = round((time.perf_counter() - started) * 1000, 1)
    broker = redis.Redis.from_url(
        os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/0"),
        socket_timeout=REDIS_TIMEOUT, socket_connect_timeout=REDIS_TIMEOUT)
    try:
        return {"ping_ms": ms, "files_waiting": broker.llen("celery")}
    finally:
        broker.close()


def delete_job(owner, job_id):
    """Forget a job that could not be queued."""
    pipe = get_client().pipeline()
    pipe.delete(_job_key(job_id), _files_key(job_id))
    pipe.zrem("jobs", job_id)
    pipe.zrem(_owner_key(owner), job_id)
    pipe.execute()


def mark_file_running(job_id, name, task_id):
    """Start an attempt.  False when the file has used them up: it was handed out
    again because it ended its worker, and it would end the next one too."""
    raw = get_client().hget(_files_key(job_id), name)
    attempts = (json.loads(raw).get("attempts") or 0 if raw else 0) + 1
    if attempts > TASK_MAX_ATTEMPTS:
        return False
    _write_file(job_id, name, status="running", task_id=task_id, attempts=attempts)
    return True


def mark_file_done(job_id, name, summary):
    _write_file(job_id, name, status="done", summary=summary, error=None)


def mark_file_failed(job_id, name, error):
    _write_file(job_id, name, status="failed", error=str(error)[:2000])


def get_job(owner, job_id):
    """Full view of ``owner``'s job with a freshly-derived status, or ``None``
    if it is unknown or someone else's."""
    r = get_client()
    job = r.hgetall(_job_key(job_id))
    if not job or job.get("owner") != owner:
        return None

    files = sorted(_iter_file_blobs(r, job_id), key=lambda b: b["name"])
    counts = {s: 0 for s in FILE_STATUSES}
    for blob in files:
        counts[blob["status"]] = counts.get(blob["status"], 0) + 1

    total = int(job.get("total", len(files)))
    created_at = float(job.get("created_at", 0))
    updated_at = float(job.get("updated_at", created_at))

    if files and counts["done"] + counts["failed"] >= total:
        status = "completed"
    elif counts["running"] or counts["done"] or counts["failed"]:
        status = "running"
    else:
        status = "pending"
    if status in ("pending", "running") and time.time() - updated_at > JOB_STALE_SECONDS:
        status = "stalled"

    return {
        "job_id": job_id,
        "status": status,
        "created_at": created_at,
        "updated_at": updated_at,
        "total": total,
        "counts": counts,
        "options": json.loads(job.get("options") or "{}"),
        "files": files,
    }


def list_jobs(owner, limit=50):
    """``owner``'s most-recent jobs first: id + status + counts (no per-file detail)."""
    r = get_client()
    ids = r.zrevrange(_owner_key(owner), 0, max(0, limit - 1))
    out = []
    for job_id in ids:
        job = get_job(owner, job_id)
        if job:
            out.append({
                k: job[k] for k in
                ("job_id", "status", "created_at", "updated_at", "total", "counts")
            })
    return out


def _sweep(r):
    """Drop jobs whose creation time is older than the TTL from the index."""
    cutoff = time.time() - JOB_TTL_SECONDS
    stale = r.zrangebyscore("jobs", 0, cutoff)
    if not stale:
        return
    pipe = r.pipeline()
    for job_id in stale:
        pipe.delete(_job_key(job_id), _files_key(job_id))
    pipe.zrem("jobs", *stale)
    pipe.execute()
