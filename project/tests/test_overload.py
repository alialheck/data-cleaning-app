"""Too much, too big, too slow, and things that break: the app must stay up."""

from __future__ import annotations

import asyncio
import io
import json
import os
import threading
import time
import urllib.error
import zipfile

import pytest
from starlette.exceptions import HTTPException

import main
from app import auth, config, jobs, limits, locks, storage, workers
from app.etl import ai_verify, learning, rule_store


# --------------------------------------------------------------------------- #
# request sizes and slow senders
# --------------------------------------------------------------------------- #
@pytest.fixture
def small(monkeypatch):
    from app import reader
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 200_000)
    monkeypatch.setattr(reader, "MAX_EXPANDED_BYTES", 200_000)


BIG = b"a,b\n" + b"1,x\n" * 100_000


def test_large_uploads_are_refused_and_leave_nothing(boss, anyone, small):
    for path, field in (("/upload", "file"), ("/clean-batch", "files"), ("/jobs", "files")):
        r = boss.post(path, files={field: ("big.csv", BIG)})
        assert r.status_code == 413 and "limit" in r.json()["detail"], path
    assert not [p for p in boss.ws.uploads.rglob("*") if p.is_file()]
    assert anyone.post("/upload", files={"file": ("a.csv", BIG)}).status_code == 401


def test_size_is_counted_when_not_declared(boss, small):
    form = (b'--B\r\nContent-Disposition: form-data; name="file"; filename="k.csv"\r\n\r\n' + BIG + b"\r\n--B--\r\n")
    chunks = (form[i:i + 10_000] for i in range(0, len(form), 10_000))
    r = boss.post("/upload", content=chunks, headers={"content-type": "multipart/form-data; boundary=B"})
    assert r.status_code == 413


def test_zip_bomb(boss, small):
    pytest.importorskip("fastexcel")
    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/worksheets/sheet1.xml", b" " * 5_000_000)
    r = boss.post("/upload", files={"file": ("bomb.xlsx", bomb.getvalue())})
    assert r.status_code == 413 and "workbook" in r.json()["detail"], r.text


def test_json_bodies_are_small_even_before_sign_in(boss, anyone):
    for path in ("/api/auth/login", "/api/auth/request"):
        assert anyone.post(path, content=b"x" * 1_100_000).status_code == 413
    assert boss.post("/clean/x.csv", content=b"x" * 1_100_000).status_code == 413


def test_a_failed_upload_keeps_the_earlier_file(boss):
    boss.upload("k.csv", "a,b\n1,x\n")
    assert boss.upload("k.csv", "").status_code == 400
    assert boss.get("/api/profile/k.csv").json()["rows"] == 1
    assert [f["filename"] for f in boss.get("/api/files").json()["files"]] == ["k.csv"]


def _asgi(app, receive, path="/upload", headers=()):
    sent = []

    async def send(m):
        sent.append(m)
    scope = {"type": "http", "path": path, "method": "POST", "headers": list(headers), "query_string": b""}
    asyncio.run(app(scope, receive, send))
    return sent


def test_a_sender_that_goes_silent_is_ended(monkeypatch):
    monkeypatch.setattr(config, "BODY_IDLE_SECONDS", .2)
    seen = []

    async def inner(scope, receive, send):
        try:
            while (await receive()).get("more_body"):
                pass
        except HTTPException as e:
            seen.append(e.status_code)

    async def slow():
        await asyncio.sleep(5)
    t = time.time()
    _asgi(limits.BodyLimit(inner), slow)
    assert seen == [408] and time.time() - t < 2


def test_total_bytes_being_received_are_bounded(monkeypatch):
    monkeypatch.setattr(config, "MAX_RECEIVING_BYTES", 1000)
    limit = limits.BodyLimit(None)
    limit.receiving = 900
    out = _asgi(limit, None, headers=[(b"content-length", b"500")])
    assert out[0]["status"] == 503 and limit.receiving == 900


# --------------------------------------------------------------------------- #
# rate and admission
# --------------------------------------------------------------------------- #
def test_rate_limit_allows_bursts_and_stops_floods():
    r = limits.RateLimiter(60, burst=10)
    assert [r.allow("a") for _ in range(12)] == [True] * 10 + [False] * 2
    assert r.allow("b")                                  # one person's flood is their own
    assert all(limits.RateLimiter(0).allow("a") for _ in range(1000))


def test_rate_limit_over_http(boss, person, monkeypatch):
    sara = person("sara")
    monkeypatch.setattr(limits, "requests", limits.RateLimiter(60, burst=5))
    codes = [sara.get("/groups").status_code for _ in range(8)]
    assert codes == [200] * 5 + [429] * 3 and boss.get("/groups").status_code == 200


def gate(**kw):
    return limits.Gate(**{"slots": 2, "per_user": 1, "queue": 50, "wait": 10, "name": "t", **kw})


def test_gate_never_runs_more_than_its_places():
    g, now, peak, lock = gate(slots=3, per_user=10), [0], [0], threading.Lock()

    def work():
        with lock:
            now[0] += 1
            peak[0] = max(peak[0], now[0])
        time.sleep(.02)
        with lock:
            now[0] -= 1

    async def go():
        await asyncio.gather(*(g.run(f"u{i % 5}", work) for i in range(40)))
    asyncio.run(go())
    assert peak[0] == 3 and g.waiting == g.running == 0 and not g._users


def test_gate_is_fair():
    """Forty files of one person do not push back somebody who brings one."""
    g, order = gate(slots=1), []

    async def go():
        many = [asyncio.create_task(g.run("greedy", lambda: (time.sleep(.01), order.append("g")))) for _ in range(40)]
        await asyncio.sleep(.03)
        await g.run("modest", lambda: order.append("m"))
        await asyncio.gather(*many)
    asyncio.run(go())
    assert order.index("m") < 10


def test_gate_refuses_when_the_queue_is_full_or_too_slow():
    g = gate(slots=1, queue=2, wait=.2)

    async def go():
        first = [asyncio.create_task(g.run(f"u{i}", time.sleep, .6)) for i in range(3)]
        await asyncio.sleep(.05)
        out = await asyncio.gather(*(g.run(f"v{i}", time.sleep, 0) for i in range(3)), *first, return_exceptions=True)
        return [e.status_code for e in out if isinstance(e, HTTPException)]
    codes = asyncio.run(go())
    assert codes and set(codes) == {503} and g.waiting == g.running == 0


def test_large_files_take_turns(monkeypatch):
    monkeypatch.setattr(config, "LARGE_FILE_BYTES", 10)
    g, now, peak = gate(slots=4, per_user=4), [0], [0]

    def work():
        now[0] += 1
        peak[0] = max(peak[0], now[0])
        time.sleep(.03)
        now[0] -= 1

    async def go():
        await asyncio.gather(*(g.run(f"u{i}", work, size=100) for i in range(6)))
    asyncio.run(go())
    assert peak[0] == 1


def test_a_full_house_is_a_polite_503(boss, monkeypatch):
    monkeypatch.setattr(limits.heavy, "queue", 0)
    r = boss.upload("a.csv", "a,b\n1,2\n")
    assert r.status_code == 503 and r.headers["retry-after"]
    assert boss.get("/").status_code == 200 and boss.get("/api/files").json()["files"] == []


# --------------------------------------------------------------------------- #
# worker processes
# --------------------------------------------------------------------------- #
def _die(_=None):
    os._exit(9)


def _hang(_=None):
    time.sleep(60)


def _boom(_=None):
    raise ValueError("my own mistake")


class _Odd(Exception):
    def __init__(self, a, b):
        super().__init__(a)


def _odd(_=None):
    raise _Odd(1, lambda: 0)


@pytest.mark.slow
def test_worker_processes_survive_crashes_hangs_and_errors():
    pool = workers.Pool(2, max_jobs=50, timeout=3)
    try:
        assert pool.call(pow, 2, 10) == 1024
        pids = {pool.call(os.getpid) for _ in range(3)}
        assert os.getpid() not in pids
        with pytest.raises(workers.WorkerDied):
            pool.call(_die)
        with pytest.raises(ValueError, match="my own mistake"):
            pool.call(_boom)
        with pytest.raises(Exception):  # noqa: B017 - unpicklable errors still arrive as an error
            pool.call(_odd)
        t = time.time()
        with pytest.raises(workers.WorkerTimeout):
            pool.call(_hang)
        assert time.time() - t < 20
        assert [pool.call(pow, 2, i) for i in range(6)] == [2 ** i for i in range(6)]     # all places still work
    finally:
        pool.close()


@pytest.mark.slow
def test_a_crash_ends_only_its_own_request():
    pool = workers.Pool(3, max_jobs=50, timeout=30)
    out = {}

    def go(i):
        try:
            out[i] = pool.call(_die) if i == 1 else pool.call(time.sleep, .5)
        except Exception as e:  # noqa: BLE001
            out[i] = type(e).__name__
    try:
        pool.warm_up()
        ts = [threading.Thread(target=go, args=(i,)) for i in range(3)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert out == {0: None, 1: "WorkerDied", 2: None}
    finally:
        pool.close()


@pytest.mark.slow
def test_workers_are_recycled():
    pool = workers.Pool(1, max_jobs=2, timeout=30)
    try:
        pids = [pool.call(os.getpid) for _ in range(5)]
        assert len(set(pids)) == 3
    finally:
        pool.close()


@pytest.mark.slow
def test_whole_app_with_worker_processes(person, monkeypatch):
    pool = workers.Pool(2, max_jobs=50, timeout=60)
    monkeypatch.setattr(limits.heavy, "processes", pool)
    try:
        sara = person("sara")
        data = "name,age\n" + "\n".join(f"n{i},{i}" for i in range(50))
        assert sara.table("a.csv", data).height == 50
        r, _ = sara.clean("b.csv", data, {"text_case": 5})
        assert r.status_code == 400 and r.json()["detail"]["error"] == "bad_options"
        assert sara.upload("c.xlsx", b"junk").status_code == 400
        with monkeypatch.context() as m:
            m.setattr("app.routes.files._look", _die)
            r = sara.upload("d.csv", data)
        assert r.status_code == 507 and "memory" in r.json()["detail"]
        assert sara.upload("e.csv", data).status_code == 200
    finally:
        pool.close()


# --------------------------------------------------------------------------- #
# disk
# --------------------------------------------------------------------------- #
def test_quota_and_full_disk(boss, monkeypatch):
    boss.upload("a.csv", "a,b\n" + "1,2\n" * 1000)
    monkeypatch.setattr(storage, "MAX_USER_MB", 0.003)
    monkeypatch.setattr(storage, "_MEASURE_SECONDS", 0)
    r = boss.upload("b.csv", "a,b\n1,2\n")
    assert r.status_code == 413 and "storage is full" in r.json()["detail"]
    assert boss.delete("/api/files/a.csv").status_code == 200
    assert boss.upload("b.csv", "a,b\n1,2\n").status_code == 200
    monkeypatch.setattr(storage, "MIN_FREE_DISK_MB", 10 ** 9)
    assert boss.upload("c.csv", "a,b\n1,2\n").status_code == 507


def test_output_that_cannot_be_written_is_reported_and_leaves_no_rest(boss, monkeypatch):
    from app import pipeline
    boss.upload("a.csv", "a,b\n1,2\n2,3\n")
    monkeypatch.setattr(pipeline, "_write", lambda df, path: (_ for _ in ()).throw(OSError("disk full")))
    r = boss.post("/clean/a.csv")
    assert r.status_code == 500 and r.json()["detail"]["error"] == "output_write_failed"
    assert list(boss.ws.outputs.iterdir()) == []


def test_leftovers_of_an_interrupted_run_are_swept(boss):
    part, temp = boss.ws.uploads / ".abc.part.csv", boss.ws.outputs / ".tmp-abc"
    part.write_text("x")
    temp.mkdir()
    storage.sweep_leftovers()
    assert part.exists() and temp.exists()               # could still be in use
    old = time.time() - 3 * 24 * 3600
    os.utime(part, (old, old))
    os.utime(temp, (old, old))
    storage.sweep_leftovers()
    assert not part.exists() and not temp.exists()


# --------------------------------------------------------------------------- #
# Redis and the AI away
# --------------------------------------------------------------------------- #
def test_redis_down_fails_fast_and_cleaning_goes_on(boss):
    import redis
    jobs.set_client(redis.Redis(host="127.0.0.1", port=1, socket_connect_timeout=1, decode_responses=True))
    for call in (lambda: boss.get("/jobs"), lambda: boss.get("/jobs/x"),
                 lambda: boss.post("/jobs", files=[("files", ("a.csv", b"a,b\n1,2\n"))])):
        t = time.time()
        r = call()
        assert r.status_code == 503 and r.headers["retry-after"] and time.time() - t < 8
    assert list(boss.ws.uploads.glob("*.csv")) == []
    assert boss.clean("b.csv", "a,b\n1,2\n2,3\n")[0].status_code == 200
    assert "error" in boss.get("/api/admin/health").json()["redis"]


def test_broker_failing_after_the_job_was_made_is_undone(boss, monkeypatch):
    from app.routes import batch

    class Broken:
        def __init__(self, *_):
            pass

        def apply_async(self):
            raise ConnectionError("broker gone")
    monkeypatch.setattr(batch, "group", Broken)
    r = boss.post("/jobs", files=[("files", ("a.csv", b"a,b\n1,2\n"))])
    assert r.status_code == 503 and boss.get("/jobs").json()["jobs"] == []
    assert list(boss.ws.uploads.glob("*.csv")) == []


class _Reply:
    def __init__(self, values):
        self.values = values

    def __enter__(self):
        return io.BytesIO(json.dumps({"message": {"content": json.dumps(self.values)}}).encode())

    def __exit__(self, *_):
        return False


@pytest.fixture
def ai(monkeypatch):
    monkeypatch.setattr(ai_verify, "_down_until", 0.0)
    state = {"now": 0, "peak": 0, "calls": 0, "mode": "up"}
    lock = threading.Lock()

    def opened(request, timeout):
        with lock:
            state["calls"] += 1
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        try:
            if state["mode"] == "down":
                raise urllib.error.URLError("refused")
            time.sleep(.05)
            if state["mode"] == "garbage":
                return _Reply("not a mapping")
            keys = json.loads(request.data)["format"]["required"]
            return _Reply({k: "unknown" for k in keys})
        finally:
            with lock:
                state["now"] -= 1
    monkeypatch.setattr(ai_verify._opener, "open", opened)
    return state


def test_only_as_many_ai_calls_as_the_hardware_takes(ai):
    client = ai_verify.OllamaClient()
    ts = [threading.Thread(target=client.map_values, args=("s", "p", [f"v{i}"])) for i in range(12)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert ai["calls"] == 12 and ai["peak"] == config.AI_CONCURRENCY == 1


def test_an_ai_outage_costs_one_call_not_one_per_file(ai, monkeypatch):
    ai["mode"] = "down"
    client = ai_verify.OllamaClient()
    for _ in range(5):
        with pytest.raises(ai_verify.VerifierUnavailable):
            client.map_values("s", "p", ["v"])
    assert ai["calls"] == 1
    monkeypatch.setattr(ai_verify, "_down_until", 0.0)    # the pause is over
    ai["mode"] = "up"
    assert client.map_values("s", "p", ["v"]) == {"v": "unknown"}


def test_a_busy_ai_never_blocks_cleaning(ai, boss, monkeypatch):
    monkeypatch.setattr(ai_verify, "AI_WAIT_SECONDS", .1)
    monkeypatch.setenv("AI_LEARNING", "inline")
    data = "weight,k\n" + "\n".join(f"{i + 1} kg,x{i}" for i in range(30))
    with locks.slot(rule_store.db_path().parent, "ai") as mine:
        assert mine
        t = time.time()
        assert boss.clean("w.csv", data)[0].status_code == 200 and time.time() - t < 10
    assert rule_store.open_issue_count() == 1             # kept for later


@pytest.mark.parametrize("mode", ["down", "garbage"])
def test_a_broken_ai_never_blocks_cleaning(ai, boss, monkeypatch, mode):
    ai["mode"] = mode
    monkeypatch.setenv("AI_LEARNING", "inline")
    data = "weight,k\n" + "\n".join(f"{i + 1} kg,x{i}" for i in range(30))
    r, _ = boss.clean("w.csv", data)
    assert r.status_code == 200 and r.json()["report"]["self_check"]["passed"]


def test_learned_rules_need_no_ai(ai, boss):
    rule_store.register("number_affix", "suffix:kg", "w", {"affix": "kg", "side": "suffix"}, source="ai",
                        confidence=.95, evidence={}, auto_approve=True, owner=boss.ws.folder)
    data = "weight,k\n" + "\n".join(f"{i + 1} kg,x{i}" for i in range(30))
    for n in range(3):
        assert boss.table(f"w{n}.csv", data, {"ai_learning": "inline"})["weight"][0] == "1"
    assert ai["calls"] == 0


def test_many_files_start_one_background_pass(monkeypatch):
    passes, release = [], threading.Event()

    def slow():
        passes.append(1)
        release.wait(5)
    monkeypatch.setattr(learning, "process_open_issues", slow)
    for _ in range(50):
        learning.start_background()
    time.sleep(.5)
    assert len(passes) == 1
    release.set()
    time.sleep(1)
    assert len(passes) <= 2 and sum(t.name == "learning" for t in threading.enumerate()) == 1


# --------------------------------------------------------------------------- #
# locks
# --------------------------------------------------------------------------- #
def test_slots(tmp_path):
    with locks.slot(tmp_path, "x", 2) as a, locks.slot(tmp_path, "x", 2) as b, locks.slot(tmp_path, "x", 2) as c:
        assert a and b and not c
    with locks.slot(tmp_path, "x", 2) as a:
        assert a


@pytest.mark.slow
def test_a_killed_process_releases_its_slot(tmp_path):
    import subprocess
    import sys
    code = (f"import sys,time;sys.path.insert(0,{str(config.ROOT / 'project')!r});from app.locks import slot;from pathlib import Path\n"
            f"with slot(Path({str(tmp_path)!r}),'x') as s:\n print(s,flush=True);time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "True"
    with locks.slot(tmp_path, "x") as mine:
        assert not mine
    p.kill()
    p.wait()
    with locks.slot(tmp_path, "x", wait=5) as mine:
        assert mine


# --------------------------------------------------------------------------- #
# logs
# --------------------------------------------------------------------------- #
def test_logs_are_structured_and_hold_no_file_names(boss, capsys):
    import logging

    from app import logs
    lines = []

    class Keep(logging.Handler):
        def emit(self, record):
            lines.append(logs.JsonFormatter().format(record))
    logger = logging.getLogger("data_cleaning_app")
    handler, level = Keep(), logger.level
    logger.addHandler(handler)
    logger.setLevel("INFO")
    try:
        r, _ = boss.clean("Private Person Name.csv", "a,b\n1,2\n2,3\n")
        boss.get("/download/nothing_here_secret.csv")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    entries = [json.loads(line) for line in lines]
    assert {"/upload", "/clean/{filename}"} <= {e.get("route") for e in entries}
    assert all(e["request_id"] and e["user"] == boss.id for e in entries if e["message"] == "request")
    assert "Private Person" not in str(lines) and "nothing_here" not in str(lines)
    assert r.headers["x-request-id"]


def test_accounts_database_under_parallel_use():
    errors = []

    def go(i):
        try:
            for _ in range(5):
                auth.session_user("x")
                auth.request_access(f"user{i}", "password-1", f"a{i}") if not _ else auth.pending_count()
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))
    ts = [threading.Thread(target=go, args=(i,)) for i in range(16)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors and auth.pending_count() == 16


def test_startup_and_shutdown():
    from fastapi.testclient import TestClient
    with TestClient(main.app) as c:
        assert c.get("/healthz").status_code == 200
