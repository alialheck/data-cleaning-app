"""The Celery pipeline task.

**One task == one uploaded file.**  Upload five files in a ``POST /jobs``
request and five ``pipeline.run_file`` tasks fan out across the worker pool and
run at the same time.  Each one:

    read  ->  polars clean  ->  pandera validate (inside ``clean_dataset``)  ->
    write the output files

writing its progress to the Redis job registry (``app/jobs.py``) at every
transition, and returning a compact summary (the full report lives on disk as
``report_<stem>.json`` and is downloadable through the job).
"""

import logging
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

from redis.exceptions import RedisError

from app import jobs
from app.etl import learning
from app.etl.clean import PipelineError
from app.config import LARGE_CONCURRENCY, LARGE_FILE_BYTES
from app.locks import slot
from app.pipeline import clean_file_to_outputs, summarize_result
from app.reader import UnreadableFile
from app.storage import safe_path, workspace
from celery_app import celery_app

logger = logging.getLogger("data_cleaning_app")


def _record(call, *args):
    """Write to the job registry, riding out a short Redis outage."""
    for pause in (.5, 2, 5, 10, 20, None):
        try:
            return call(*args)
        except RedisError:
            if pause is None:
                raise
            time.sleep(pause)


@celery_app.task(bind=True, name="pipeline.run_file")
def run_file_pipeline(self, job_id, folder, source_filename, options=None):
    ws = workspace(folder)
    file_location = safe_path(ws.uploads, source_filename)
    if file_location is None or not file_location.is_file():
        _record(jobs.mark_file_failed, job_id, source_filename, "uploaded file not found")
        return {"source": source_filename, "status": "failed",
                "error": "uploaded file not found"}

    # large files take turns, so that their memory does not add up
    large = file_location.stat().st_size > LARGE_FILE_BYTES
    turn = slot(Path(tempfile.gettempdir()) / "data-cleaner-locks", "large",
                LARGE_CONCURRENCY, wait=60) if large else nullcontext(True)
    with turn as free:
        if not free:
            raise self.retry(countdown=30, max_retries=100)
        return _run(self, job_id, ws, file_location, source_filename, options)


def _run(task, job_id, ws, file_location, source_filename, options):
    if not _record(jobs.mark_file_running, job_id, source_filename, task.request.id):
        error = "The file needed more memory or time than the server has."
        _record(jobs.mark_file_failed, job_id, source_filename, error)
        return {"source": source_filename, "status": "failed", "error": error}
    try:
        result = clean_file_to_outputs(file_location, options, ws)
    except (UnreadableFile, ValueError) as exc:
        # the file or the options are wrong: nothing to retry, nothing to log
        _record(jobs.mark_file_failed, job_id, source_filename, str(exc))
        return {"source": source_filename, "status": "failed", "error": str(exc)}
    except PipelineError as exc:
        _record(jobs.mark_file_failed, job_id, source_filename,
                f"pipeline self-check failed: {exc}")
        raise
    except Exception as exc:  # noqa: BLE001 - recorded on the job, then re-raised
        _record(jobs.mark_file_failed, job_id, source_filename, f"{type(exc).__name__}: {exc}")
        raise

    summary = summarize_result(source_filename, result)
    _record(jobs.mark_file_done, job_id, source_filename, summary)
    if result["learning"]["mode"] == "background" and result["learning"]["queued_for_ai"]:
        try:
            learn_rules.apply_async(retry=False)
        except Exception:  # noqa: BLE001 - the file is done; issues stay queued
            logger.warning("could not schedule learning; issues stay queued")
    return summary


@celery_app.task(name="pipeline.learn_rules")
def learn_rules():
    """Let the local AI work through unknown issues, off the cleaning path."""
    return learning.process_open_issues()
