"""Locks shared by every process that uses the same folder (API and workers).

Plain OS file locks: the system releases them when a process dies, so a crash
can never leave the app locked.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl

    def _try_lock(handle) -> bool:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False
except ImportError:                                   # Windows
    import msvcrt

    def _try_lock(handle) -> bool:
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False


@contextmanager
def slot(folder: Path, name: str, slots: int = 1, wait: float = 0):
    """Hold one of ``slots`` places called ``name``; yields False if none became
    free within ``wait`` seconds."""
    folder.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait
    while True:
        for i in range(slots):
            handle = open(folder / f".{name}-{i}.lock", "a+b")
            if _try_lock(handle):
                try:
                    yield True
                finally:
                    handle.close()                    # releases the lock
                return
            handle.close()
        if time.monotonic() >= deadline:
            yield False
            return
        time.sleep(.1)
