"""The one way this app talks to its databases (accounts and the rule library).

* ``DATABASE_URL`` set (``postgresql+psycopg://...``): PostgreSQL, used in Docker.
  One database holds both areas; JSON columns are JSONB; row-level security keeps
  each account's rows to itself (see migrations/versions/0002).
* not set: one SQLite file per area (``AUTH_DB`` / ``RULES_DB``) - development and
  the test suite.  The SQL is the same; :func:`json_text` / :func:`rowid` cover
  the few places where the dialects differ.

Every query goes through :func:`transaction`, which

* takes a pooled connection (PostgreSQL: a small pool per process with
  pre-ping, timeouts and recycling, so many worker processes cannot exhaust the
  server's connections);
* serialises writers of one area (SQLite ``BEGIN IMMEDIATE``; PostgreSQL a
  transaction-scoped advisory lock), which keeps every read-modify-write of the
  rule library atomic, exactly as before;
* tells PostgreSQL whose data the transaction is for (``app.owner``), which the
  row-level security policies check - a bug that forgets an ``owner = ?``
  filter still cannot read another account's rules.

Values are always bound parameters (``?`` placeholders), never formatted into SQL.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy import event
from sqlalchemy.pool import NullPool

from app.config import ROOT

logger = logging.getLogger("data_cleaning_app")

AREAS = {"auth": ("AUTH_DB", ROOT / "data" / "auth" / "auth.db"),
         "rules": ("RULES_DB", ROOT / "data" / "rules" / "rules.db")}
_LOCK_KEYS = {"auth": 727_001, "rules": 727_002}        # pg_advisory_xact_lock keys
SYSTEM = "*"                     # app.owner for work that spans accounts
MIGRATIONS = Path(__file__).resolve().parent.parent / "migrations"

_engines: dict[str, sa.Engine] = {}
_ready: set[str] = set()
_lock = threading.Lock()
_legacy = {}                     # area -> callable(dbapi connection): pre-Alembic SQLite upgrade


def _int(name, default):
    try:
        return max(0, int(os.environ.get(name) or default))
    except ValueError:
        return default


def url(area: str) -> str:
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    env, default = AREAS[area]
    path = Path(os.environ.get(env) or default).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path.as_posix()}"


def is_postgres(area: str = "rules") -> bool:
    return url(area).startswith("postgresql")


def register_legacy_upgrade(area, fn):
    """``fn(sqlite3 connection)`` brings a database made before Alembic up to the
    baseline revision; run once, before ``alembic upgrade``."""
    _legacy[area] = fn


# --------------------------------------------------------------------------- #
# engines
# --------------------------------------------------------------------------- #
def _sqlite_open(path):
    """Many threads opening a new file at once can see a short "unable to open
    database file" (Windows, while the first one switches it to WAL): retry."""
    import sqlite3

    for attempt in range(60):
        try:
            return sqlite3.connect(path, timeout=30, check_same_thread=False)
        except sqlite3.OperationalError:
            if attempt == 59:
                raise
            time.sleep(0.05)


def _sqlite_engine(address):
    path = address.removeprefix("sqlite:///")
    eng = sa.create_engine(address, poolclass=NullPool if ":memory:" in address else None,
                           creator=lambda: _sqlite_open(path), pool_size=8, max_overflow=24)

    @event.listens_for(eng, "connect")
    def _connect(dbapi, _record):
        dbapi.isolation_level = None          # transactions are begun explicitly below
        for _ in range(100):                  # WAL: readers never wait for a writer
            try:
                dbapi.execute("PRAGMA journal_mode=WAL")
                break
            except Exception:  # noqa: BLE001 - another process is switching it
                time.sleep(.05)
        dbapi.execute("PRAGMA synchronous=NORMAL")
    return eng


def _postgres_engine(address):
    return sa.create_engine(
        address,
        pool_size=_int("DB_POOL_SIZE", 3), max_overflow=_int("DB_MAX_OVERFLOW", 4),
        pool_timeout=_int("DB_POOL_TIMEOUT", 10), pool_recycle=1800, pool_pre_ping=True,
        connect_args={"connect_timeout": 5,
                      # a stuck query or lock ends with an error, never hangs a request
                      "options": f"-c statement_timeout={_int('DB_STATEMENT_MS', 15000)} "
                                 f"-c lock_timeout={_int('DB_LOCK_MS', 10000)}"})


def engine(area: str) -> sa.Engine:
    """The pooled engine for an area, created (and migrated) on first use."""
    address = url(area)
    eng = _engines.get(address)
    if eng is not None and address + area in _ready:
        return eng
    with _lock:
        eng = _engines.get(address)
        if eng is None:
            eng = (_postgres_engine if address.startswith("postgresql") else _sqlite_engine)(address)
            _engines[address] = eng
        if address + area not in _ready:
            _prepare(eng, area)
            _ready.add(address + area)
    return eng


def dispose_all():
    """Close every pooled connection (tests, process shutdown, after fork)."""
    with _lock:
        for eng in _engines.values():
            eng.dispose()
        _engines.clear()
        _ready.clear()


def _prepare(eng, area):
    """SQLite: upgrade an old file and migrate it to the newest schema here.
    PostgreSQL: the schema belongs to the migration step (``python -m
    app.dbmigrate upgrade``, run by its own container with the owner role); the
    app only checks that it is current, unless DB_AUTO_MIGRATE=1 (tests)."""
    from app import migrate_runner

    if eng.dialect.name == "sqlite":
        with eng.connect() as c:
            raw = c.connection.driver_connection
            tables = {r[0] for r in raw.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if tables and "alembic_version" not in tables:
                import sqlite3

                import app.auth  # noqa: F401 - registers its legacy upgrade
                import app.etl.rule_store  # noqa: F401

                # every baseline table must exist before the file is marked 0001:
                # an old accounts file has none of the rule tables, and back
                raw.row_factory = sqlite3.Row          # the old upgrade code reads rows by name
                try:
                    for upgrade in _legacy.values():
                        upgrade(raw)
                finally:
                    raw.row_factory = None
                migrate_runner.stamp(c, "0001")
            migrate_runner.upgrade(c)
            c.commit()
        return
    if os.environ.get("DB_AUTO_MIGRATE") == "1":
        with eng.connect() as c:
            c.execute(sa.text("SELECT pg_advisory_lock(727000)"))   # one migrator at a time
            try:
                migrate_runner.upgrade(c)
                c.commit()
            finally:
                c.execute(sa.text("SELECT pg_advisory_unlock(727000)"))
                c.commit()
        return
    with eng.connect() as c:
        current, head = migrate_runner.current(c), migrate_runner.head()
    if current != head:
        raise RuntimeError(f"database schema is at {current}, the app needs {head}: "
                           "run `python -m app.dbmigrate upgrade` first")


# --------------------------------------------------------------------------- #
# a small sqlite3-style surface over SQLAlchemy, so the tested queries stay as written
# --------------------------------------------------------------------------- #
class Record(dict):
    """A row: by column name, and by position like sqlite3.Row."""

    def __getitem__(self, key):
        if isinstance(key, int):
            return list(self.values())[key]
        return super().__getitem__(key)


class _Result:
    def __init__(self, result):
        self._result = result
        self.rowcount = result.rowcount

    def fetchone(self):
        row = self._result.mappings().first()
        return Record(row) if row is not None else None

    def fetchall(self):
        return [Record(r) for r in self._result.mappings().all()]

    def __iter__(self):
        return iter(self.fetchall())


@lru_cache(maxsize=1024)
def _statement(sql: str):
    """``?`` placeholders -> named bind parameters (``:p0``, ``:p1`` ...)."""
    counter = iter(range(10_000))
    return sa.text(re.sub(r"\?", lambda _: f":p{next(counter)}", sql))


def no_nul(value):
    """PostgreSQL text and JSONB cannot hold NUL: it becomes U+FFFD (data from
    files can contain anything)."""
    if isinstance(value, str):
        return value.replace("\x00", "\ufffd") if "\x00" in value else value
    if isinstance(value, dict):
        return {no_nul(k): no_nul(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [no_nul(v) for v in value]
    return value


class Conn:
    def __init__(self, connection, postgres):
        self._c = connection
        self.pg = postgres

    def _bind(self, params):
        bound = params if isinstance(params, dict) else {f"p{i}": v for i, v in enumerate(params)}
        return {k: no_nul(v) if isinstance(v, str) else v for k, v in bound.items()} if self.pg else bound

    def execute(self, sql, params=()):
        if isinstance(params, dict):
            return _Result(self._c.execute(sa.text(sql), self._bind(params)))
        return _Result(self._c.execute(_statement(sql), self._bind(params)))

    def executemany(self, sql, rows):
        rows = [self._bind(r) for r in rows]
        if rows:
            self._c.execute(_statement(sql), rows)

    @property
    def sa(self):
        """The SQLAlchemy connection (ORM / Core statements)."""
        return self._c


@contextmanager
def transaction(area: str, *, write: bool = True, owner: str | None = None):
    """A short transaction.  ``owner``: whose rows it is about ('' = the shared
    library); None = system work spanning accounts (the learner, the admin)."""
    eng = engine(area)
    postgres = eng.dialect.name == "postgresql"
    with eng.connect() as c:
        try:
            if postgres:
                c.execute(sa.text("SELECT set_config('app.owner', :o, true)"),
                          {"o": SYSTEM if owner is None else owner})
                if write:
                    c.execute(sa.text("SELECT pg_advisory_xact_lock(:k)"), {"k": _LOCK_KEYS[area]})
            else:
                c.exec_driver_sql("BEGIN IMMEDIATE" if write else "BEGIN")
            yield Conn(c, postgres)
            c.commit()
        except BaseException:
            c.rollback()
            raise


# --------------------------------------------------------------------------- #
# the few dialect differences
# --------------------------------------------------------------------------- #
def jv(con: Conn, value):
    """A Python value for a JSON column (JSONB on PostgreSQL, text on SQLite)."""
    if con.pg:
        from psycopg.types.json import Jsonb

        return Jsonb(no_nul(value))
    return json.dumps(value, ensure_ascii=False)


def jl(value):
    """A JSON column's value as Python (PostgreSQL decodes JSONB itself)."""
    if value is None or not isinstance(value, (str, bytes)):
        return value
    return json.loads(value)


def json_text(con: Conn, column: str, key: str) -> str:
    """SQL for one top-level key of a JSON column, as text."""
    if not re.fullmatch(r"[a-z_.]+", column) or not re.fullmatch(r"[a-z_]+", key):
        raise ValueError("bad JSON path")
    return f"({column}->>'{key}')" if con.pg else f"json_extract({column},'$.{key}')"


def rowid(con: Conn) -> str:
    """The implicit row id: SQLite tables made before ``id`` existed have rowid."""
    return "id" if con.pg else "rowid"
