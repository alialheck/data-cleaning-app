"""Database layer: migrations, the SQLite -> PostgreSQL copy, row-level security,
concurrency and pooling.  Runs on SQLite; the PostgreSQL parts run when
TEST_DATABASE_URL / TEST_DATABASE_OWNER_URL are set (see conftest)."""

from __future__ import annotations

import hashlib
import os
import threading

import pytest
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from conftest import PG_OWNER, PG_URL, new_library

from app import auth, db, dbmigrate, migrate_runner, models
from app.etl import rule_store as store

pg_only = pytest.mark.skipif(not PG_URL, reason="needs TEST_DATABASE_URL (PostgreSQL)")


def _drift(conn):
    """Differences between the migrated schema and the models (none expected).
    Foreign-key names and SQLite's lack of ALTER for them are not differences."""
    diffs = compare_metadata(MigrationContext.configure(conn), models.Base.metadata)
    flat = [d for group in diffs for d in (group if isinstance(group, list) else [group])]
    return [d for d in flat if d[0] not in ("add_fk", "remove_fk")]


def test_migrations_build_exactly_the_models_on_sqlite(tmp_path):
    eng = sa.create_engine(f"sqlite:///{(tmp_path / 'fresh.db').as_posix()}")
    with eng.connect() as c:
        migrate_runner.upgrade(c)
        assert migrate_runner.current(c) == migrate_runner.head() == "0003"
        assert _drift(c) == []


def test_downgrade_and_upgrade_keep_the_data(tmp_path):
    eng = sa.create_engine(f"sqlite:///{(tmp_path / 'round.db').as_posix()}")
    with eng.connect() as c:
        migrate_runner.upgrade(c)
        c.execute(sa.text("INSERT INTO users(username, password, created) VALUES ('ali','x:y',1)"))
        c.commit()
        migrate_runner.downgrade(c, "0001")
        assert "datasets" not in sa.inspect(c).get_table_names()
        migrate_runner.upgrade(c)
        assert c.execute(sa.text("SELECT username FROM users")).scalar() == "ali"
        assert "datasets" in sa.inspect(c).get_table_names()


@pg_only
def test_migrations_build_exactly_the_models_on_postgresql():
    with sa.create_engine(PG_OWNER).connect() as c:
        assert migrate_runner.current(c) == migrate_runner.head()
        assert _drift(c) == []


# --------------------------------------------------------------------------- #
# SQLite -> PostgreSQL
# --------------------------------------------------------------------------- #
def _sqlite_fixture(tmp_path):
    """Two SQLite files made by the app itself, with Arabic text and JSON."""
    saved = os.environ.pop("DATABASE_URL", None)
    os.environ.update(RULES_DB=str(tmp_path / "src" / "rules.db"), AUTH_DB=str(tmp_path / "src" / "auth.db"))
    try:
        auth.sync_admin()
        auth.request_access("سارة.x", "local-Test-pass-1", "1.2.3.4")
        owner = "f" * 16
        store.register("category", "type:gender", "الجنس", {"map": {"ذكر": "Male"}}, source="ai",
                       confidence=.9, evidence={"rows": {"ذكر": 3}}, auto_approve=True, owner=owner)
        store.register("correction", "col:city", "city", {"map": {"Beruit": "Beirut"}}, source="user",
                       confidence=.95, evidence={}, auto_approve=False, owner=owner)
        store.submit_issues([{"kind": "number_words", "scope": "any", "column": "n",
                              "values": [{"value": "عشرين", "rows": 2}], "context": {}}], owner)
        store.record_run("a.csv", [], 1, 1, owner=owner, rows_before=3, rows_after=3)
        store.cache_answer("q1", [{"عشرين": "20"}])
    finally:
        db.dispose_all()
        if saved:
            os.environ["DATABASE_URL"] = saved
    return tmp_path / "src" / "rules.db", tmp_path / "src" / "auth.db"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pg_only
def test_copy_from_sqlite_keeps_every_row_and_leaves_the_files_alone(tmp_path):
    rules, accounts = _sqlite_fixture(tmp_path)
    before = (_sha(rules), _sha(accounts))
    new_library("copy")                                  # an empty PostgreSQL
    with sa.create_engine(PG_OWNER).connect() as c:
        report = dbmigrate.copy_sqlite(c, rules, accounts)
        assert report["users"] == 2 and report["rules"] == 2 and report["versions"] == 2
        assert all(same for _, _, same in dbmigrate.verify(c, rules, accounts).values())
        with pytest.raises(dbmigrate.CopyError, match="already has rows"):
            dbmigrate.copy_sqlite(c, rules, accounts)                    # never silently twice
    assert (_sha(rules), _sha(accounts)) == before
    # the app now works on PostgreSQL with that data; ids continue after the copy
    owner = "f" * 16
    rule = [r for r in store.list_rules(owner) if r["kind"] == "category"][0]
    assert rule["versions"][0]["spec"] == {"map": {"ذكر": "Male"}}
    new_id, _ = store.register("correction", "col:x", "x", {"map": {"a": "b"}}, source="user",
                               confidence=.9, evidence={}, auto_approve=True, owner=owner)
    assert new_id == 3
    assert auth.list_users()[0]["username"] == "سارة.x"


@pg_only
def test_a_copy_that_does_not_match_writes_nothing(tmp_path, monkeypatch):
    rules, accounts = _sqlite_fixture(tmp_path)
    real = dbmigrate._canonical
    calls = {"n": 0}

    def flaky(rows, table):          # the PostgreSQL side of one table differs
        if table == "versions":
            calls["n"] += 1
            return "different" if calls["n"] % 2 == 0 else real(rows, table)
        return real(rows, table)
    monkeypatch.setattr(dbmigrate, "_canonical", flaky)
    new_library("copy")
    with sa.create_engine(PG_OWNER).connect() as c:
        with pytest.raises(dbmigrate.CopyError, match="versions"):
            dbmigrate.copy_sqlite(c, rules, accounts)
        assert c.execute(sa.text("SELECT COUNT(*) FROM users")).scalar() == 0      # rolled back
        assert c.execute(sa.text("SELECT COUNT(*) FROM rules")).scalar() == 0


# --------------------------------------------------------------------------- #
# row-level security (the app's own role)
# --------------------------------------------------------------------------- #
@pg_only
def test_row_level_security_keeps_accounts_apart():
    a, b = "a" * 16, "b" * 16
    for owner in (a, b, store.SHARED):
        store.register("correction", f"col:{owner or 's'}", "c", {"map": {"x": "y"}}, source="user",
                       confidence=.9, evidence={}, auto_approve=True, owner=owner)
    with db.transaction("rules", write=False, owner=a) as con:
        seen = {r["owner"] for r in con.execute("SELECT owner FROM rules").fetchall()}
        versions = con.execute("SELECT COUNT(*) FROM versions").fetchone()[0]
    assert seen == {a, store.SHARED} and versions == 2            # even with no WHERE owner=
    with pytest.raises(sa.exc.ProgrammingError):                  # cannot write as someone else
        with db.transaction("rules", owner=a) as con:
            con.execute("INSERT INTO rules(owner, kind, scope, created) VALUES (?,?,?,?)",
                        (b, "correction", "col:z", 1.0))
    with db.transaction("rules", owner=a) as con:                 # nor change the shared library
        assert con.execute("UPDATE rules SET enabled=0 WHERE owner=?", (store.SHARED,)).rowcount == 0
    with db.engine("rules").connect() as c:      # no owner said: only the shared library,
        assert c.execute(sa.text("SELECT owner FROM rules")).scalars().all() == [store.SHARED]
        with pytest.raises(sa.exc.ProgrammingError):   # and it cannot be written
            c.execute(sa.text("INSERT INTO rules(owner, kind, scope, created) "
                              "VALUES ('', 'correction', 'col:q', 1)"))
        c.rollback()
    with pytest.raises(sa.exc.ProgrammingError):                  # and no schema changes
        with db.transaction("rules") as con:
            con.execute("DROP TABLE rules")


# --------------------------------------------------------------------------- #
# concurrency and pooling (both backends)
# --------------------------------------------------------------------------- #
def test_each_issue_is_claimed_by_exactly_one_worker():
    owner = "c" * 16
    store.submit_issues([{"kind": "number_words", "scope": f"s{i}", "column": "n",
                          "values": [{"value": f"w{i}", "rows": 1}], "context": {}}
                         for i in range(30)], owner)
    claimed, errors = [], []

    def work():
        try:
            while (issue := store.claim_issue()) is not None:
                claimed.append(issue["id"])
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=work) for _ in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and sorted(claimed) == list(range(1, 31))


def test_many_threads_share_a_small_pool_without_errors():
    owner = "d" * 16
    store.register("correction", "col:c", "c", {"map": {"x": "y"}}, source="user",
                   confidence=.9, evidence={}, auto_approve=True, owner=owner)
    errors = []

    def work():
        try:
            for _ in range(20):
                assert store.active_rules(owner)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=work) for _ in range(40)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    pool = db.engine("rules").pool
    if PG_URL:
        assert pool.size() == int(os.environ.get("DB_POOL_SIZE") or 3)
