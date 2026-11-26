"""Many files: at once (``/clean-batch``) or in the background (``/jobs``)."""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from app.config import BATCH_CONCURRENCY, BATCH_MAX_FILES
from app.etl.options import check_request_options
from app.limits import busy
from app.pipeline import summarize_result
from app.routes.common import MyFiles, existing
from app.routes.files import clean_one, failure, space_for, upload_name
from app.storage import Workspace, delete_file, incoming, keep, receive, secure_name

try:
    from celery import group
    from kombu.exceptions import OperationalError
    from redis.exceptions import RedisError

    from app import jobs
    from app.tasks import run_file_pipeline

    _MISSING = None
except ImportError as exc:
    group = jobs = run_file_pipeline = None
    RedisError = OperationalError = ()
    _MISSING = str(exc)

logger = logging.getLogger("data_cleaning_app")
router = APIRouter()


def _options(text: str | None) -> dict | None:
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except ValueError:
        raise HTTPException(400, "`options` must be valid JSON.") from None
    if not isinstance(parsed, dict):
        raise HTTPException(400, "`options` must be a JSON object.")
    return parsed


def _store(files: list[UploadFile], ws: Workspace) -> list:
    """Validate every upload, then save them all.  Rejects the whole batch on any
    bad name / type / in-batch duplicate, and keeps none of it on failure."""
    if not files:
        raise HTTPException(400, "No files provided.")
    if len(files) > BATCH_MAX_FILES:
        raise HTTPException(400, f"Too many files ({len(files)}); the limit is {BATCH_MAX_FILES}.")
    names = [upload_name(f.filename) for f in files]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise HTTPException(400, f"Duplicate filename in this batch: {twice[0]!r}.")
    space_for(ws, sum(f.size or 0 for f in files))
    saved = []
    try:
        for name, upload in zip(names, files):
            with incoming(ws, name) as part:
                receive(upload.file, part)
                saved.append((name, keep(ws, name, part)))
    except Exception:
        for _, path in saved:
            delete_file(ws, path)
        logger.exception("failed saving a batch")
        raise HTTPException(400, "Could not save the files.") from None
    return saved


@router.post("/clean-batch")
async def clean_batch(ws: MyFiles, files: list[UploadFile] = File(...),
                      options: str | None = Form(default=None)):
    parsed = _options(options)
    saved = await run_in_threadpool(_store, files, ws)
    at_once = asyncio.Semaphore(BATCH_CONCURRENCY)

    async def one(name, path):
        async with at_once:
            try:
                result = await clean_one(path, parsed, ws)
            except Exception as exc:  # noqa: BLE001 - one file must not stop the rest
                status, body = failure(exc)
                if status >= 500 and not isinstance(exc, HTTPException):
                    logger.exception("clean-batch failed for one file")
                return {"source": name, "stored_as": path.name, "status": "failed", **body}
        return {**summarize_result(name, result), "stored_as": path.name, "status": "done",
                "preview": result["preview"]}

    results = await asyncio.gather(*(one(n, p) for n, p in saved))
    succeeded = sum(r["status"] == "done" for r in results)
    return {"success": True, "total": len(results), "succeeded": succeeded,
            "failed": len(results) - succeeded, "concurrency": BATCH_CONCURRENCY,
            "results": results}


# --------------------------------------------------------------------------- #
# background jobs.  Plain ``def``: the Redis client is synchronous.
# --------------------------------------------------------------------------- #
def _require_async() -> None:
    if _MISSING is not None:
        raise HTTPException(503, f"Async job processing is unavailable ({_MISSING}). Install "
                                 "celery + redis in this environment, or run the Docker Compose "
                                 "stack. /clean-batch needs no extra services.")


def _redis(call, *args, **kwargs):
    """A jobs.* call; a Redis outage is a clean 503, not a 500."""
    _require_async()
    try:
        return call(*args, **kwargs)
    except RedisError:
        raise busy("Background jobs are unavailable right now (Redis does not answer). "
                   "Files can still be cleaned one by one.", 30) from None


@router.post("/jobs")
def create_job(ws: MyFiles, files: list[UploadFile] = File(...),
               options: str | None = Form(default=None)):
    _require_async()
    parsed = _options(options)
    if parsed:
        engine = {k: v for k, v in parsed.items() if k not in ("learned_rules", "ai_learning")}
        try:
            check_request_options(engine)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
    _redis(lambda: jobs.get_client().ping())
    saved = _store(files, ws)
    names = [path.name for _, path in saved]
    job_id = None
    try:
        job_id = jobs.create_job(ws.folder, names, parsed)
        group(run_file_pipeline.s(job_id, ws.folder, n, parsed) for n in names).apply_async()
    except Exception as exc:  # noqa: BLE001 - undo, then report
        for _, path in saved:
            delete_file(ws, path)
        if isinstance(exc, jobs.TooManyFiles):
            raise HTTPException(429, str(exc), headers={"Retry-After": "60"}) from None
        if job_id:
            try:
                jobs.delete_job(ws.folder, job_id)
            except RedisError:
                pass
        logger.exception("could not queue a job")
        raise busy("The files could not be queued. Please try again.", 30) from None
    return {"success": True, "job_id": job_id, "files": names, "status": "pending",
            "status_url": f"/jobs/{job_id}"}


@router.get("/jobs")
def list_jobs(ws: MyFiles, limit: int = 50):
    _require_async()
    return {"jobs": _redis(jobs.list_jobs, ws.folder, limit=max(1, min(limit, 200)))}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, ws: MyFiles):
    _require_async()
    job = _redis(jobs.get_job, ws.folder, job_id)
    if job is None:
        raise HTTPException(404, "Job not found.")
    return job


@router.get("/jobs/{job_id}/download/{filename}")
def download_job_file(job_id: str, filename: str, ws: MyFiles):
    job = get_job(job_id, ws)
    allowed = {name for f in job["files"]
               for name in ((f.get("summary") or {}).get("artifacts") or {}).values()}
    missing = "That file is not an output of this job (or it is not ready yet)."
    if secure_name(filename) not in allowed:
        raise HTTPException(404, missing)
    path = existing(ws.outputs, filename, missing)
    return FileResponse(str(path), filename=path.name, media_type="application/octet-stream")
