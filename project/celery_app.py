"""Celery application for the data-cleaning pipelines.

Redis is the broker AND the result backend; a third Redis DB holds the job
registry (see ``app/jobs.py``).  All three URLs are read from the environment so
the same image runs under docker-compose (``redis://redis:6379/N``) or against a
local / remote Redis with no code change.

Run a worker:

    celery -A celery_app.celery_app worker --loglevel=info --concurrency=4

On Windows *without* Docker the prefork pool does not work - add
``--pool=threads`` (Polars releases the GIL, so threads still give real
parallelism across files).
"""

import os

from celery import Celery


CELERY_BROKER_URL = os.environ.get(
    "CELERY_BROKER_URL", "redis://localhost:6379/0"
)
CELERY_RESULT_BACKEND = os.environ.get(
    "CELERY_RESULT_BACKEND", "redis://localhost:6379/1"
)

celery_app = Celery(
    "data_cleaning_app",
    broker=CELERY_BROKER_URL,
    backend=CELERY_RESULT_BACKEND,
    include=["app.tasks"],
)

celery_app.conf.update(
    # payloads are plain JSON (job id + filename + options dict)
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_expires=60 * 60 * 24 * 7,          # 7 days
    # one cleaning run per file can take a while; be fair and resilient
    task_track_started=True,
    task_acks_late=True,                      # re-queue if a worker dies mid-run
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,            # don't hoard tasks on one worker
    worker_max_tasks_per_child=100,          # recycle for native-memory hygiene
    task_time_limit=60 * 30,
    task_soft_time_limit=60 * 25,
    broker_connection_retry_on_startup=True,
)
