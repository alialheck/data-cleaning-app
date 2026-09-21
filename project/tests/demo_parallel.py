"""Show that Celery cleans many files AT THE SAME TIME, across worker processes.

No Docker and no Redis required: this uses Celery's *filesystem* broker so it
runs anywhere.  In production the broker is Redis (see ``docker-compose.yml``) --
the task code and the parallelism are identical, only the transport differs.

    python tests/demo_parallel.py [n_files]

It writes N dirty CSVs, starts N one-process Celery workers, submits one
``clean_file_to_outputs`` task per file as a Celery ``group``, and prints a
timeline proving the tasks ran on different PIDs and overlapped in time.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))

import polars as pl  # noqa: E402
from celery import Celery, group  # noqa: E402

# --- a throwaway Celery app on the filesystem transport -------------------- #
SCRATCH = Path(os.environ.get("DEMO_DIR") or Path(tempfile.gettempdir()) / "celery_demo")
BROKER_DIR = SCRATCH / "broker"
TRACE = SCRATCH / "trace.jsonl"
for _d in (BROKER_DIR, BROKER_DIR / "processed"):
    _d.mkdir(parents=True, exist_ok=True)

app = Celery("demo_parallel")
app.conf.update(
    broker_url="filesystem://",
    broker_transport_options={
        "data_folder_in": str(BROKER_DIR),
        "data_folder_out": str(BROKER_DIR),
        "data_folder_processed": str(BROKER_DIR / "processed"),
    },
    task_ignore_result=True,           # we collect via the trace file, not a backend
    task_serializer="json",
    accept_content=["json"],
    broker_connection_retry_on_startup=True,
    worker_enable_remote_control=False,
)


@app.task(name="demo.clean_one")
def clean_one(path: str):
    """Run the real pipeline for one file; append a trace line."""
    from app.io import clean_file_to_outputs

    started = time.time()
    pid = os.getpid()
    try:
        result = clean_file_to_outputs(Path(path), None)
        report = result["report"]
        rec = {
            "file": Path(path).name, "pid": pid,
            "start": started, "end": time.time(), "ok": True,
            "rows_after": report["rows_after"],
            "self_check": report["self_check"]["passed"],
            "schema_ok": (result.get("schema_validation") or {}).get("passed"),
            "output": result["filename"],
        }
    except Exception as exc:  # noqa: BLE001
        rec = {"file": Path(path).name, "pid": pid, "start": started,
               "end": time.time(), "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    with open(TRACE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec["ok"]


# --------------------------------------------------------------------------- #
# driver (only runs as __main__, never in the worker)
# --------------------------------------------------------------------------- #
def _make_csv(path: Path, rows: int, seed: int):
    import random
    random.seed(seed)
    price = {"Coffee": 2.0, "Tea": 1.5, "Sandwich": 4.0, "Cake": 3.0, "Juice": 3.0}

    def dirty(v):
        r = random.random()
        return "ERROR" if r < 0.05 else "UNKNOWN" if r < 0.10 else "" if r < 0.13 else v

    out = []
    for i in range(rows):
        it = random.choice(list(price))
        q = random.randint(1, 5)
        p = price[it]
        out.append({
            "Transaction ID": f"TXN_{seed}_{i}",
            "Item": dirty(it),
            "Quantity": dirty(str(q)),
            "Price Per Unit": dirty(f"{p:.1f}"),
            "Total Spent": dirty(f"{round(q * p, 2)}"),
            "Transaction Date": dirty(f"2023-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}"),
        })
    out.append(dict(out[0]))
    out.append({k: "" for k in out[0]})
    pl.DataFrame(out).write_csv(path)


def _start_worker(idx: int) -> subprocess.Popen:
    cmd = [
        sys.executable, "-m", "celery", "-A", "demo_parallel", "worker",
        "--pool=solo", "--concurrency=1", "-n", f"w{idx}@%h",
        "--loglevel=warning", "--without-gossip", "--without-mingle",
        "--without-heartbeat",
    ]
    return subprocess.Popen(
        cmd, cwd=str(HERE),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _timeline(records, width=54):
    lo = min(r["start"] for r in records)
    hi = max(r["end"] for r in records)
    span = max(hi - lo, 1e-6)
    print(f"\n  {'file':<16}{'pid':>8}   |{'timeline':^{width}}|")
    for r in sorted(records, key=lambda r: r["start"]):
        a = int((r["start"] - lo) / span * width)
        b = max(int((r["end"] - lo) / span * width), a + 1)
        bar = "." * a + "#" * (b - a) + "." * (width - b)
        tag = "" if r["ok"] else "  <-- FAILED"
        print(f"  {r['file']:<16}{r['pid']:>8}   |{bar}|{tag}")
    pids = sorted({r["pid"] for r in records})
    wall = hi - lo
    total = sum(r["end"] - r["start"] for r in records)
    print(f"\n  {len(pids)} distinct worker PIDs: {pids}")
    print(f"  wall time {wall:.2f}s   sum of per-file times {total:.2f}s   "
          f"=> {total / wall:.1f}x speedup from running in parallel")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    n = max(2, min(n, 6))
    rows = 60_000

    work = HERE / "_demo_uploads"
    work.mkdir(exist_ok=True)
    os.environ["UPLOAD_DIR"] = str(work)
    os.environ["OUTPUT_DIR"] = str(HERE / "_demo_output")
    (HERE / "_demo_output").mkdir(exist_ok=True)

    TRACE.unlink(missing_ok=True)
    for f in BROKER_DIR.glob("*.msg"):
        f.unlink()

    files = []
    for i in range(n):
        p = work / f"cafe_{i}.csv"
        _make_csv(p, rows, i)
        files.append(str(p))
    print(f"wrote {n} dirty CSVs ({rows:,} rows each) to {work}")

    print(f"starting {n} Celery workers (filesystem broker; Redis in production)...")
    workers = [_start_worker(i) for i in range(n)]
    try:
        time.sleep(6)  # filesystem-broker workers are slow to come up
        print("submitting one clean task per file as a Celery group()...")
        t0 = time.time()
        group(clean_one.s(f) for f in files).apply_async()

        deadline = time.time() + 180
        seen = 0
        while seen < n and time.time() < deadline:
            if TRACE.exists():
                seen = sum(1 for _ in TRACE.open(encoding="utf-8"))
            time.sleep(0.5)
        wall = time.time() - t0
    finally:
        for w in workers:
            w.terminate()
        for w in workers:
            try:
                w.wait(timeout=10)
            except subprocess.TimeoutExpired:
                w.kill()

    # kombu's filesystem transport drops these in the worker cwd
    for junk in ("control", "celery.exchange"):
        p = HERE / junk
        if p.is_dir():
            import shutil
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink()

    if not TRACE.exists() or seen < n:
        print(f"\nonly {seen}/{n} tasks reported back (filesystem broker can be "
              f"slow/flaky on Windows). The real proof is `docker compose up`.")
        raise SystemExit(1)

    records = [json.loads(line) for line in TRACE.open(encoding="utf-8")]
    _timeline(records)
    ok = all(r["ok"] and r.get("self_check") and r.get("schema_ok") for r in records)
    print(f"\n  every file: cleaned + self-check + schema-validated  ->  {ok}")
    print(f"  end-to-end wall time for all {n} files: {wall:.2f}s")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
