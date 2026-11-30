"""Celery application for the data-cleaning pipelines.

Redis is the broker; another Redis DB holds the job registry, which is where a
task's outcome is kept (see ``app/jobs.py``).  Both URLs are read from the
environment so the same image runs under docker-compose (``redis://redis:6379/N``)
or against a local Redis with no code change.

Run a worker:

    celery -A celery_app.celery_app worker --loglevel=info --concurrency=4

On Windows *without* Docker the prefork pool does not work - add
``--pool=threads`` (Polars releases the GIL, so threads still give real
parallelism across files).
"""

import os

from celery import Celery
from celery.signals import setup_logging, worker_process_init

from app import logs
from app.config import REDIS_TIMEOUT

CELERY_BROKER_URL = os.environ.get(
    "CELERY_BROKER_URL", "redis://localhost:6379/0"
)

celery_app = Celery(
    "data_cleaning_app",
    broker=CELERY_BROKER_URL,
    include=["app.tasks"],
)

celery_app.conf.update(
    # payloads are plain JSON (job id + filename + options dict)
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_ignore_result=True,                  # the job registry holds the outcome
    # one cleaning run per file can take a while; be fair and resilient
    task_track_started=True,
    task_acks_late=True,                      # re-queue if a worker dies mid-run
    task_reject_on_worker_lost=True,          # ... at most TASK_MAX_ATTEMPTS times
    worker_prefetch_multiplier=1,            # don't hoard tasks on one worker
    worker_max_tasks_per_child=100,          # recycle for native-memory hygiene
    worker_max_memory_per_child=1_500_000,   # KB: a process that grew is replaced
    task_time_limit=60 * 12,
    task_soft_time_limit=60 * 10,
    broker_connection_retry_on_startup=True,
    # publishing fails fast when Redis is away (the API answers 503) instead of
    # holding the request.  The visibility timeout is when the files of a killed
    # worker are handed out again: longer than any task, so never while one runs
    broker_transport_options={"socket_timeout": REDIS_TIMEOUT + 2,
                              "socket_connect_timeout": REDIS_TIMEOUT,
                              "visibility_timeout": 60 * 15},
    redis_socket_timeout=REDIS_TIMEOUT + 2,
    redis_socket_connect_timeout=REDIS_TIMEOUT,
    task_publish_retry=False,
    worker_hijack_root_logger=False,
)


@setup_logging.connect
def _json_logs(**_kwargs):
    logs.setup()


@worker_process_init.connect
def _fresh_connections(**_):
    """A forked worker must not share its parent's pooled database connections."""
    from app import db

    db.dispose_all()
