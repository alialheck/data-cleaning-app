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

from celery_app import celery_app

from app import jobs
from app.etl import learning
from app.etl.clean import PipelineError
from app.io import clean_file_to_outputs, safe_path, summarize_result, workspace

logger = logging.getLogger("data_cleaning_app")


@celery_app.task(bind=True, name="pipeline.run_file")
def run_file_pipeline(self, job_id, folder, source_filename, options=None):
    jobs.mark_file_running(job_id, source_filename, self.request.id)

    ws = workspace(folder)
    file_location = safe_path(ws.uploads, source_filename)
    if file_location is None or not file_location.is_file():
        jobs.mark_file_failed(job_id, source_filename, "uploaded file not found")
        return {"source": source_filename, "status": "failed",
                "error": "uploaded file not found"}

    try:
        result = clean_file_to_outputs(file_location, options, ws.outputs)
    except PipelineError as exc:
        jobs.mark_file_failed(
            job_id, source_filename, f"pipeline self-check failed: {exc}"
        )
        raise
    except Exception as exc:  # noqa: BLE001 - recorded on the job, then re-raised
        jobs.mark_file_failed(
            job_id, source_filename, f"{type(exc).__name__}: {exc}"
        )
        raise

    summary = summarize_result(source_filename, result)
    jobs.mark_file_done(job_id, source_filename, summary)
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
