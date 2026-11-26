"""Shared setup: nothing here can touch the real files, accounts or rule library."""

from __future__ import annotations

import itertools
import os
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
TMP = Path(tempfile.mkdtemp(prefix="data-cleaner-tests-"))
ADMIN, PASSWORD = "boss", "local-Test-pass-1"
os.environ.update(
    AI_LEARNING="off", RULES_DB=str(TMP / "rules.db"), AUTH_DB=str(TMP / "auth.db"),
    UPLOAD_DIR=str(TMP / "up"), OUTPUT_DIR=str(TMP / "out"), LOG_LEVEL="CRITICAL",
    ADMIN_USERNAME=ADMIN, ADMIN_PASSWORD=PASSWORD, HEAVY_PROCESSES="0", RATE_PER_MINUTE="0")

import fakeredis  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from app import auth, jobs  # noqa: E402
from celery_app import celery_app  # noqa: E402

_numbers = itertools.count(1)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """Every test gets its own accounts, rule library and job store."""
    n = next(_numbers)
    monkeypatch.setenv("RULES_DB", str(TMP / f"rules{n}" / "rules.db"))
    monkeypatch.setenv("AUTH_DB", str(TMP / f"auth{n}.db"))
    monkeypatch.setenv("ADMIN_PASSWORD", PASSWORD)
    monkeypatch.setenv("AI_LEARNING", "off")
    # as in production: a task failure is recorded on the job, not raised
    celery_app.conf.update(task_always_eager=True, task_eager_propagates=False)
    jobs.set_client(fakeredis.FakeRedis(decode_responses=True))
    auth.sync_admin()
    yield
    jobs.set_client(None)


class Person:
    """A signed-in browser."""

    def __init__(self, name=ADMIN, password=PASSWORD):
        self.name = name
        self.http = TestClient(main.app, follow_redirects=False, raise_server_exceptions=False)
        if name != ADMIN:
            auth.request_access(name, password, f"address of {name}")
            auth.decide(self.id, "approve", ADMIN)
        r = self.http.post("/api/auth/login", json={"username": name, "password": password})
        assert r.status_code == 200, r.text
        self.get, self.post, self.delete = self.http.get, self.http.post, self.http.delete

    @property
    def id(self):
        return next(u["id"] for u in auth.list_users(200) if u["username"] == self.name)

    @property
    def ws(self):
        from app.storage import workspace
        with auth._tx(write=False) as con:
            return workspace(con.execute("SELECT folder FROM users WHERE username=?",
                                         (self.name,)).fetchone()[0])

    def upload(self, name, data):
        data = data.encode() if isinstance(data, str) else data
        return self.post("/upload", files={"file": (name, data)})

    def clean(self, name, data, options=None):
        """Upload + clean; (response, downloaded bytes or None)."""
        r = self.upload(name, data)
        if r.status_code == 200:
            r = self.post("/clean/" + r.json()["filename"], json=options or {})
        if r.status_code != 200:
            return r, None
        return r, self.get("/download/" + r.json()["filename"]).content

    def table(self, name, data, options=None):
        """The cleaned CSV, every cell as text."""
        import polars as pl
        r, content = self.clean(name, data, options)
        assert r.status_code == 200, r.text
        return pl.read_csv(content, infer_schema=False)


@pytest.fixture
def boss():
    return Person()


@pytest.fixture
def person():
    return Person


@pytest.fixture
def anyone():
    return TestClient(main.app, follow_redirects=False, raise_server_exceptions=False)
