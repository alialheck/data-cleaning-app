"""Background jobs: the Redis registry and the Celery pipeline (both in memory)."""

from __future__ import annotations

import time

import polars as pl
import pytest

from app import jobs, tasks
from app.storage import workspace

OWNER = "a" * 16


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


# --------------------------------------------------------------------------- #
# 1. job registry state machine (no Celery)
# --------------------------------------------------------------------------- #
def test_job_store_lifecycle():
    job_id = jobs.create_job(OWNER, ["a.csv", "b.csv", "c.csv"], {"foo": 1})
    job = jobs.get_job(OWNER, job_id)
    assert job["status"] == "pending" and job["total"] == 3
    assert job["options"] == {"foo": 1}
    assert [f["name"] for f in job["files"]] == ["a.csv", "b.csv", "c.csv"]

    jobs.mark_file_running(job_id, "a.csv", "task-a")
    assert jobs.get_job(OWNER, job_id)["status"] == "running"

    jobs.mark_file_done(job_id, "a.csv", {"artifacts": {"filename": "cleaned_a.csv"}})
    jobs.mark_file_done(job_id, "b.csv", {"artifacts": {"filename": "cleaned_b.csv"}})
    assert jobs.get_job(OWNER, job_id)["status"] == "running"      # c.csv still pending

    jobs.mark_file_failed(job_id, "c.csv", "kaboom")
    job = jobs.get_job(OWNER, job_id)
    assert job["status"] == "completed"
    assert job["counts"] == {"pending": 0, "running": 0, "done": 2, "failed": 1}
    assert next(f for f in job["files"] if f["name"] == "c.csv")["error"] == "kaboom"

    assert jobs.get_job(OWNER, "does-not-exist") is None
    listing = jobs.list_jobs(OWNER)
    assert listing and listing[0]["job_id"] == job_id


# --------------------------------------------------------------------------- #
# 2. POST /jobs -> parallel pipelines -> per-file outputs + scoped download
# --------------------------------------------------------------------------- #
def submit(p, files, options=None):
    return p.post("/jobs", files=[("files", f) for f in files],
                  data={"options": options} if options else None)


def test_many_files_become_clean_private_outputs(boss, person):
    files = [(f"jobs_{i}.csv", _dirty_cafe_csv(800, i)) for i in range(3)]
    job = boss.get(submit(boss, files).json()["status_url"]).json()
    assert job["status"] == "completed" and job["counts"]["done"] == 3
    for entry in job["files"]:
        s = entry["summary"]
        assert s["self_check_passed"] and s["schema_validation"]["passed"], s
        for art in s["artifacts"].values():
            assert (boss.ws.outputs / art).is_file(), art
    first = job["files"][0]["summary"]["artifacts"]["filename"]
    url = f"/jobs/{job['job_id']}/download/"
    d = boss.get(url + first)
    assert d.status_code == 200
    df = pl.read_csv(d.content, infer_schema_length=None)
    assert df["quantity"].dtype == pl.Int64
    assert df["item"].null_count() == 0                    # text blanks say "Unknown"
    assert boss.get(url + "cleaned_something_else.csv").status_code == 404
    assert boss.get("/jobs").json()["jobs"][0]["job_id"] == job["job_id"]
    other = person("sara")
    assert other.get("/jobs").json()["jobs"] == []
    for path in (f"/jobs/{job['job_id']}", url + first):
        assert other.get(path).status_code == 404


def test_a_failed_file_does_not_stop_the_others(boss):
    job = boss.get(submit(boss, [("good1.csv", _dirty_cafe_csv(200, 1)), ("bad.xlsx", b"not a workbook"),
                                 ("good2.csv", _dirty_cafe_csv(200, 2))]).json()["status_url"]).json()
    assert job["status"] == "completed" and job["counts"] == {"pending": 0, "running": 0, "done": 2, "failed": 1}
    bad = next(f for f in job["files"] if f["status"] == "failed")
    assert bad["name"] == "bad.xlsx" and "Excel" in bad["error"]


def test_bad_input(boss):
    good = ("ok.csv", b"a,b\n1,2\n")
    assert submit(boss, [("data.txt", b"nope")]).status_code == 400
    assert submit(boss, [good, good]).status_code == 400
    for options in ("{not json}", "[1,2,3]", '{"no_such_option": 1}'):
        assert submit(boss, [good], options).status_code == 400, options
    assert boss.get("/jobs/unknown-id-xyz").status_code == 404
    assert list(boss.ws.uploads.glob("*.csv")) == []          # nothing is left behind


def test_the_number_of_files_is_limited(boss, monkeypatch):
    from app.routes import batch
    monkeypatch.setattr(batch, "BATCH_MAX_FILES", 3)
    files = [(f"f{i}.csv", b"a,b\n1,2\n") for i in range(4)]
    assert submit(boss, files).status_code == 400
    assert boss.post("/clean-batch", files=[("files", f) for f in files]).status_code == 400
    assert submit(boss, files[:3]).status_code == 200


def test_files_waiting_per_person_are_limited(boss, person, monkeypatch):
    monkeypatch.setattr(jobs, "MAX_ACTIVE_JOB_FILES", 4)
    monkeypatch.setattr(tasks.run_file_pipeline, "apply_async", lambda *a, **k: None)
    jobs.create_job(boss.ws.folder, ["a.csv", "b.csv", "c.csv"])
    r = submit(boss, [("x.csv", b"a\n1\n"), ("y.csv", b"a\n1\n")])
    assert r.status_code == 429 and r.headers["retry-after"]
    assert list(boss.ws.uploads.glob("*.csv")) == []
    assert submit(person("sara"), [("x.csv", b"a,b\n1,2\n")]).status_code == 200      # others are not affected


def test_a_file_that_ends_its_worker_is_not_retried_forever():
    """Celery hands a task out again when its worker died (acks_late)."""
    job = jobs.create_job(OWNER, ["deadly.csv"])
    assert jobs.mark_file_running(job, "deadly.csv", "1") and jobs.mark_file_running(job, "deadly.csv", "2")
    assert not jobs.mark_file_running(job, "deadly.csv", "3")
    (workspace(OWNER).uploads / "deadly.csv").write_text("a,b\n1,2\n")
    out = tasks.run_file_pipeline.apply(args=(job, OWNER, "deadly.csv")).get()
    assert out["status"] == "failed" and "memory" in out["error"]
    assert jobs.get_job(OWNER, job)["status"] == "completed"


def test_a_lost_worker_is_reported_as_stalled(monkeypatch):
    job = jobs.create_job(OWNER, ["a.csv"])
    jobs.mark_file_running(job, "a.csv", "1")
    real = time.time
    monkeypatch.setattr(jobs.time, "time", lambda: real() + jobs.JOB_STALE_SECONDS + 1)
    assert jobs.get_job(OWNER, job)["status"] == "stalled"


def test_short_redis_outage_in_a_worker_is_ridden_out(monkeypatch):
    from redis.exceptions import ConnectionError
    monkeypatch.setattr(tasks.time, "sleep", lambda s: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 4:
            raise ConnectionError("down")
        return "ok"
    assert tasks._record(flaky) == "ok" and len(calls) == 4
    with pytest.raises(ConnectionError):
        tasks._record(lambda: (_ for _ in ()).throw(ConnectionError("down")))
