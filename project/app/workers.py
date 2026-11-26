"""Worker processes for reading / profiling / cleaning inside the API.

Separate processes because Python threads cannot clean two files truly at once,
and because a file that crashes, hangs or runs out of memory then ends only its
own worker: that request fails, the worker is replaced, everybody else goes on.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import queue
import signal
import threading

logger = logging.getLogger("data_cleaning_app")
_context = multiprocessing.get_context("spawn")      # no inherited locks or sockets


class WorkerDied(RuntimeError):
    """The process ended before answering (usually: out of memory)."""


class WorkerTimeout(RuntimeError):
    """The work took longer than allowed; the process was stopped."""


def _serve(pipe) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # the parent decides when to stop
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("500")                           # short of memory? end me, not the server
    except OSError:
        pass
    from app import logs
    logs.setup()
    import app.pipeline  # noqa: F401 - ready before the first file arrives
    pipe.send("ready")
    while True:
        try:
            job = pipe.recv()
        except (EOFError, OSError):
            return
        if job is None:
            return
        fn, args = job
        try:
            answer = (True, fn(*args))
        except BaseException as exc:  # noqa: BLE001 - travels to the caller
            answer = (False, exc)
        try:
            pipe.send(answer)
        except Exception as exc:  # noqa: BLE001 - e.g. an exception that cannot be pickled
            pipe.send((False, RuntimeError(f"{type(answer[1]).__name__}: {exc}")))


class Worker:
    """One process; used by one thread at a time."""

    def __init__(self, max_jobs: int):
        self.max_jobs, self.done, self._process = max_jobs, 0, None

    def start(self) -> None:
        self._pipe, child = _context.Pipe()
        self._process = _context.Process(target=_serve, args=(child,), daemon=True)
        self._process.start()
        child.close()
        self.done = 0
        if not self._pipe.poll(120) or self._pipe.recv() != "ready":
            self.stop()
            raise WorkerDied("a worker process did not start")

    def stop(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            self._pipe.close()
            process.kill()
            process.join(10)

    def call(self, fn, args, timeout: float):
        if self._process is None or not self._process.is_alive() or self.done >= self.max_jobs:
            self.stop()                              # recycled: memory goes back to the system
            self.start()
        try:
            self._pipe.send((fn, args))
            if not self._pipe.poll(timeout):
                self.stop()
                raise WorkerTimeout(f"stopped after {timeout:.0f} s")
            good, value = self._pipe.recv()
        except (EOFError, OSError):
            self.stop()
            raise WorkerDied("the worker process ended") from None
        self.done += 1
        if good:
            return value
        raise value


class Pool:
    """A fixed set of workers, handed out one at a time.  With ``size`` 0 the work
    runs in the calling thread (development, tests)."""

    def __init__(self, size: int, *, max_jobs: int, timeout: float):
        self.size, self.max_jobs, self.timeout = size, max_jobs, timeout
        self._free: queue.LifoQueue[Worker] = queue.LifoQueue()
        self._lock, self._made = threading.Lock(), False

    def _make(self) -> None:
        with self._lock:
            if not self._made:
                for _ in range(self.size):
                    self._free.put(Worker(self.max_jobs))
                self._made = True

    def warm_up(self) -> None:
        self._make()
        threads = [threading.Thread(target=self.call, args=(os.getpid,)) for _ in range(self.size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def call(self, fn, *args):
        if not self.size:
            return fn(*args)
        self._make()
        worker = self._free.get()
        try:
            return worker.call(fn, args, self.timeout)
        finally:
            self._free.put(worker)

    def close(self) -> None:
        while not self._free.empty():
            self._free.get_nowait().stop()
        self._made = False
