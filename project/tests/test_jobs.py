"""Tests for the async batch layer: Redis job registry + Celery pipelines.

Runs with plain ``python tests/test_jobs.py`` (no Redis, no broker needed) and
is pytest-compatible.  Celery is put in eager mode and the job store is backed
by ``fakeredis``, so ``POST /jobs`` fans out to real ``run_file_pipeline``
invocations inline and we inspect the resulting job state + output files.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project/ on path

import os, tempfile  # noqa: E401 - isolate from the real rule library / AI

os.environ["AI_LEARNING"] = "off"
os.environ["RULES_DB"] = os.path.join(tempfile.mkdtemp(), "rules.db")
os.environ["UPLOAD_DIR"] = tempfile.mkdtemp()      # never the real files
os.environ["OUTPUT_DIR"] = tempfile.mkdtemp()

# --- eager Celery + in-memory job store, BEFORE importing main --------------- #
from celery_app import celery_app  # noqa: E402

celery_app.conf.task_always_eager = True
celery_app.conf.task_eager_propagates = False   # mirror prod: a task failure is
                                                # recorded on the job, not raised

import fakeredis  # noqa: E402

from app import jobs  # noqa: E402

jobs.set_client(fakeredis.FakeRedis(decode_responses=True))

import main  # noqa: E402
from fastapi import UploadFile  # noqa: E402

WS = main.workspace("0" * 16)
UPLOADS, OUTPUT = WS.uploads, WS.outputs


def _run(coro):
    return asyncio.run(coro)


def _fresh_store():
    jobs.set_client(fakeredis.FakeRedis(decode_responses=True))


def _dirty_cafe_csv(rows: int, seed: int) -> bytes:
    import random
    random.seed(seed)
    price = {"Coffee": 2.0, "Tea": 1.5, "Sandwich": 4.0, "Cake": 3.0}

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
    out.append(dict(out[0]))                    # an exact duplicate
    out.append({k: "" for k in out[0]})         # a fully-empty row
    return pl.DataFrame(out).write_csv().encode()


def _upload(name: str, data: bytes) -> UploadFile:
    return UploadFile(filename=name, file=io.BytesIO(data))


def _cleanup_job(job: dict):
    for entry in job["files"]:
        (UPLOADS / entry["name"]).unlink(missing_ok=True)
        for art in ((entry.get("summary") or {}).get("artifacts") or {}).values():
            (OUTPUT / art).unlink(missing_ok=True)
        stem = Path(entry["name"]).stem
        for pat in (f"cleaned_{stem}.csv", f"audit_{stem}.csv",
                    f"changelog_{stem}.csv", f"changes_{stem}.csv",
                    f"report_{stem}.json"):
            (OUTPUT / pat).unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# 1. job registry state machine (no Celery)
# --------------------------------------------------------------------------- #
def check_job_store_lifecycle():
    _fresh_store()
    job_id = jobs.create_job(WS.folder, ["a.csv", "b.csv", "c.csv"], {"foo": 1})
    job = jobs.get_job(WS.folder, job_id)
    assert job["status"] == "pending" and job["total"] == 3
    assert job["options"] == {"foo": 1}
    assert [f["name"] for f in job["files"]] == ["a.csv", "b.csv", "c.csv"]

    jobs.mark_file_running(job_id, "a.csv", "task-a")
    assert jobs.get_job(WS.folder, job_id)["status"] == "running"

    jobs.mark_file_done(job_id, "a.csv", {"artifacts": {"filename": "cleaned_a.csv"}})
    jobs.mark_file_done(job_id, "b.csv", {"artifacts": {"filename": "cleaned_b.csv"}})
    assert jobs.get_job(WS.folder, job_id)["status"] == "running"      # c.csv still pending

    jobs.mark_file_failed(job_id, "c.csv", "kaboom")
    job = jobs.get_job(WS.folder, job_id)
    assert job["status"] == "completed"
    assert job["counts"] == {"pending": 0, "running": 0, "done": 2, "failed": 1}
    assert next(f for f in job["files"] if f["name"] == "c.csv")["error"] == "kaboom"

    assert jobs.get_job(WS.folder, "does-not-exist") is None
    listing = jobs.list_jobs(WS.folder)
    assert listing and listing[0]["job_id"] == job_id
    print("  OK  job store: pending -> running -> completed, counts + error + 404")


# --------------------------------------------------------------------------- #
# 2. POST /jobs -> parallel pipelines -> per-file outputs + scoped download
# --------------------------------------------------------------------------- #
def check_jobs_route_happy_path():
    _fresh_store()
    files = [_upload(f"job_batch_{i}.csv", _dirty_cafe_csv(400, i)) for i in range(3)]
    res = _run(main.create_job(ws=WS, files=files, options=None))
    assert res["success"] and len(res["files"]) == 3
    assert res["status"] == "pending" and res["status_url"] == f"/jobs/{res['job_id']}"

    job = _run(main.get_job(res["job_id"], WS))
    try:
        assert job["status"] == "completed", job
        assert job["counts"]["done"] == 3 and job["counts"]["failed"] == 0
        for entry in job["files"]:
            assert entry["status"] == "done"
            summary = entry["summary"]
            assert summary["self_check_passed"] is True
            assert summary["schema_validation"]["passed"] is True
            assert summary["rows_before"] == 402 and summary["rows_removed"] >= 2
            arts = summary["artifacts"]
            assert set(arts) == {
                "filename", "audit_filename", "changelog_filename",
                "changes_filename", "report_filename",
            }
            for art in arts.values():
                assert (OUTPUT / art).is_file(), art

        # cleaned CSV really is 100%-clean and typed
        first = job["files"][0]["summary"]["artifacts"]["filename"]
        cl = pl.read_csv(OUTPUT / first, infer_schema_length=None, try_parse_dates=True)
        assert cl["quantity"].dtype == pl.Int64
        assert sum(cl[c].null_count() for c in cl.columns) == 0

        # download is scoped to the job
        dl = _run(main.download_job_file(res["job_id"], first, WS))
        assert Path(dl.path).is_file()
        raised = False
        try:
            _run(main.download_job_file(res["job_id"], "cleaned_something_else.csv", WS))
        except main.HTTPException as exc:
            raised = exc.status_code == 404
        assert raised, "download must reject a file that is not this job's output"

        # list endpoint sees it
        assert _run(main.list_jobs(ws=WS))["jobs"][0]["job_id"] == res["job_id"]

        # another account sees none of it
        other = main.workspace("1" * 16)
        assert _run(main.list_jobs(ws=other))["jobs"] == []
        for coro in (main.get_job(res["job_id"], other),
                     main.download_job_file(res["job_id"], first, other)):
            try:
                _run(coro)
                assert False, "another account reached the job"
            except main.HTTPException as exc:
                assert exc.status_code == 404
        print("  OK  /jobs: 3 files -> 3 parallel pipelines -> typed 100%-clean "
              "outputs, scoped download")
    finally:
        _cleanup_job(job)


# --------------------------------------------------------------------------- #
# 3. a failing file is recorded, the rest of the job still completes
# --------------------------------------------------------------------------- #
def check_jobs_route_partial_failure():
    _fresh_store()
    files = [
        _upload("job_ok.csv", _dirty_cafe_csv(300, 11)),
        _upload("job_bad.csv", _dirty_cafe_csv(300, 12)),
    ]
    # an unknown option makes clean_dataset raise ValueError for every file
    res = _run(main.create_job(
        ws=WS, files=files, options=json.dumps({"not_a_real_option": True})
    ))
    job = _run(main.get_job(res["job_id"], WS))
    try:
        assert job["status"] == "completed"
        assert job["counts"]["failed"] == 2
        for entry in job["files"]:
            assert entry["status"] == "failed"
            assert "not_a_real_option" in entry["error"]
            assert entry["summary"] is None
    finally:
        _cleanup_job(job)

    # now a clean run of the same batch succeeds (idempotent re-upload)
    _fresh_store()
    files = [
        _upload("job_ok.csv", _dirty_cafe_csv(300, 11)),
        _upload("job_bad.csv", _dirty_cafe_csv(300, 12)),
    ]
    res = _run(main.create_job(ws=WS, files=files, options=None))
    job = _run(main.get_job(res["job_id"], WS))
    try:
        assert job["status"] == "completed" and job["counts"]["done"] == 2
    finally:
        _cleanup_job(job)
    print("  OK  /jobs: per-file failure recorded with reason, job still completes")


# --------------------------------------------------------------------------- #
# 4. input validation on the batch endpoint
# --------------------------------------------------------------------------- #
def check_jobs_route_bad_input():
    _fresh_store()

    def expect_400(coro):
        try:
            _run(coro)
        except main.HTTPException as exc:
            return exc.status_code == 400
        return False

    assert expect_400(main.create_job(
        ws=WS, files=[_upload("data.txt", b"nope")], options=None
    )), "non-CSV/Excel must be rejected"

    assert expect_400(main.create_job(
        ws=WS, files=[_upload("dup.csv", b"a,b\n1,2\n"), _upload("dup.csv", b"a,b\n3,4\n")],
        options=None,
    )), "duplicate filename in one batch must be rejected"

    assert expect_400(main.create_job(
        ws=WS, files=[_upload("ok.csv", b"a,b\n1,2\n")], options="{not json}",
    )), "malformed options JSON must be rejected"

    assert expect_400(main.create_job(
        ws=WS, files=[_upload("ok.csv", b"a,b\n1,2\n")], options="[1,2,3]",
    )), "non-object options JSON must be rejected"

    raised = False
    try:
        _run(main.get_job("unknown-id-xyz", WS))
    except main.HTTPException as exc:
        raised = exc.status_code == 404
    assert raised
    print("  OK  /jobs: rejects bad type / duplicate name / bad options; 404 unknown job")


CHECKS = [
    check_job_store_lifecycle,
    check_jobs_route_happy_path,
    check_jobs_route_partial_failure,
    check_jobs_route_bad_input,
]

for _fn in CHECKS:
    globals()["test_" + _fn.__name__[len("check_"):]] = _fn


if __name__ == "__main__":
    print("Async jobs test suite")
    failed = 0
    for fn in CHECKS:
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"  ERROR {fn.__name__}: {exc}")
            traceback.print_exc()
    print()
    print("ALL JOB TESTS PASSED" if not failed else f"{failed} JOB TEST(S) FAILED")
    raise SystemExit(1 if failed else 0)
