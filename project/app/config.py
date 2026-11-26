"""Every tunable limit in one place.  All can be set as environment variables."""

from __future__ import annotations

import os
from pathlib import Path


def _int(name: str, default: int, low: int = 0) -> int:
    try:
        return max(low, int(os.environ.get(name) or default))
    except ValueError:
        return default


ROOT = Path(__file__).resolve().parents[2]           # holds templates/, uploads/, data/
CPUS = os.cpu_count() or 4

# ---- folders ----------------------------------------------------------------
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR") or ROOT / "uploads").resolve()
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR") or ROOT / "data" / "output").resolve()
DATASET_DIR = Path(os.environ.get("DATASET_DIR") or ROOT / "dataset").resolve()

# ---- request size -----------------------------------------------------------
MAX_UPLOAD_MB = _int("MAX_UPLOAD_MB", 200, 1)        # per request
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 ** 2
MAX_EXPANDED_BYTES = 5 * MAX_UPLOAD_BYTES            # a workbook once unzipped
MAX_OTHER_BYTES = 1024 ** 2                          # JSON bodies
MAX_RECEIVING_BYTES = _int("MAX_RECEIVING_MB", 2048, 1) * 1024 ** 2  # uploads in flight, all users
BODY_IDLE_SECONDS = _int("BODY_IDLE_SECONDS", 60, 1)  # silence allowed in an upload

# ---- disk -------------------------------------------------------------------
MAX_USER_MB = _int("MAX_USER_MB", 5120)              # 0 = no quota
MIN_FREE_DISK_MB = _int("MIN_FREE_DISK_MB", 1024)

# ---- load -------------------------------------------------------------------
# reading / profiling / cleaning at once in the API; the rest wait their turn
HEAVY_CONCURRENCY = _int("HEAVY_CONCURRENCY", max(2, min(CPUS // 2, 6)), 1)
HEAVY_PROCESSES = _int("HEAVY_PROCESSES", 0)         # 0 = threads (development); else 1 each
HEAVY_SECONDS = _int("HEAVY_SECONDS", 900, 1)        # then the worker process is stopped
WORKER_MAX_JOBS = _int("WORKER_MAX_JOBS", 200, 1)    # then it is replaced (memory)
LARGE_FILE_BYTES = _int("LARGE_FILE_MB", 30, 1) * 1024 ** 2
LARGE_CONCURRENCY = _int("LARGE_CONCURRENCY", 1, 1)  # large files at once
HEAVY_PER_USER = _int("HEAVY_PER_USER", 2, 1)
HEAVY_QUEUE = _int("HEAVY_QUEUE", 600)
HEAVY_WAIT_SECONDS = _int("HEAVY_WAIT_SECONDS", 120, 1)
LOGIN_CONCURRENCY = _int("LOGIN_CONCURRENCY", max(2, CPUS // 2), 1)
RATE_PER_MINUTE = _int("RATE_PER_MINUTE", 240)       # requests per user; 0 = off
MAX_CONNECTIONS = _int("MAX_CONNECTIONS", 1200, 1)

# ---- batches ----------------------------------------------------------------
BATCH_MAX_FILES = _int("CLEAN_BATCH_MAX_FILES", 50, 1)
BATCH_CONCURRENCY = _int("CLEAN_BATCH_CONCURRENCY", min(CPUS, 8), 1)
MAX_ACTIVE_JOB_FILES = _int("MAX_ACTIVE_JOB_FILES", 200, 1)   # queued + running, per user
TASK_MAX_ATTEMPTS = 2                                # then a file that kills workers fails
REDIS_TIMEOUT = _int("REDIS_TIMEOUT", 3, 1)

# ---- local AI ---------------------------------------------------------------
AI_CONCURRENCY = _int("AI_CONCURRENCY", 1, 1)        # model calls at once, all processes
AI_WAIT_SECONDS = _int("AI_WAIT_SECONDS", 30, 1)     # for a free slot
AI_RETRY_SECONDS = _int("AI_RETRY_SECONDS", 60)      # pause after an outage
MAX_OPEN_ISSUES = _int("MAX_OPEN_ISSUES", 200, 1)    # queued questions per user

# ---- sign-in ----------------------------------------------------------------
# behind Docker's NAT everyone shares one address: raise these two there
LOGIN_FAILURES_PER_ADDRESS = _int("LOGIN_FAILURES_PER_ADDRESS", 40, 8)
REQUESTS_PER_ADDRESS = _int("REQUESTS_PER_ADDRESS", 5, 1)
