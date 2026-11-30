"""Schema migrations, privileges, and the one-time SQLite -> PostgreSQL copy.

    python -m app.dbmigrate upgrade              schema to the newest revision, then
                                                 grant the app role what it needs
    python -m app.dbmigrate downgrade <rev>      roll the schema back (0001, base)
    python -m app.dbmigrate copy-sqlite --rules R --auth A [--replace]
    python -m app.dbmigrate verify --rules R --auth A

All of them use ``MIGRATION_DATABASE_URL`` (the role that owns the tables); the
app itself connects with ``DATABASE_URL`` as ``APP_DB_ROLE``, which can read and
write rows but cannot change the schema, and is subject to row-level security.

The copy:
1. never writes to the SQLite files: it reads a temporary copy of each (brought
   to the newest schema there);
2. copies every row of every table in one PostgreSQL transaction, keeping ids,
   turning JSON text into JSONB and moving each id sequence past the last id;
3. compares row counts and a checksum of every table (rows in key order, JSON
   compared as data) between source and target, still inside that transaction;
4. commits only if everything matches - otherwise nothing is written.
Rolling back after a successful copy: unset DATABASE_URL (the app uses the
untouched SQLite files again), or ``downgrade base`` and copy again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import sqlalchemy as sa

from app import migrate_runner, models

AREA_TABLES = {
    "auth": ("users", "sessions", "attempts"),
    "rules": ("rules", "versions", "decisions", "issues", "served", "runs", "audit",
              "answers", "shares"),
}
JSON_COLUMNS = {c.name for t in models.Base.metadata.tables.values()
                for c in t.columns if isinstance(c.type, sa.JSON)}


class CopyError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# schema and privileges
# --------------------------------------------------------------------------- #
def grant(conn, app_role: str) -> None:
    """Rows only: no DDL, nothing on the migration bookkeeping beyond reading it."""
    role = sa.text(app_role).text
    if not role.replace("_", "").isalnum():
        raise ValueError("bad role name")
    for sql in (f"GRANT USAGE ON SCHEMA public TO {role}",
                f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {role}",
                f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {role}",
                f"REVOKE INSERT, UPDATE, DELETE ON alembic_version FROM {role}",
                f"REVOKE CREATE ON SCHEMA public FROM {role}"):
        conn.execute(sa.text(sql))


def upgrade_and_grant(conn, app_role: str | None) -> None:
    migrate_runner.upgrade(conn)
    if app_role:
        grant(conn, app_role)


def reset(conn) -> None:
    """Drop everything - only ever on a database whose name ends in _test."""
    name = conn.execute(sa.text("SELECT current_database()")).scalar()
    if not name.endswith("_test"):
        raise RuntimeError(f"refusing to reset {name!r}: not a test database")
    conn.execute(sa.text("DROP SCHEMA public CASCADE"))
    conn.execute(sa.text("CREATE SCHEMA public"))


# --------------------------------------------------------------------------- #
# the copy
# --------------------------------------------------------------------------- #
def _source(path: Path, area: str, workdir: Path) -> sqlite3.Connection:
    """A migrated, private copy of one SQLite file (the original is not touched)."""
    from app import db

    # the file and its write-ahead log, copied as they are: opening the copy
    # replays any change still in the log.  Works on a read-only mount (SQLite
    # cannot open a WAL database there in place).  Stop the app first.
    copy = workdir / f"{area}.db"
    for suffix in ("", "-wal"):
        if Path(f"{path}{suffix}").exists():
            shutil.copyfile(f"{path}{suffix}", f"{copy}{suffix}")
    if not copy.exists():
        raise CopyError(f"{path} does not exist")
    con = sqlite3.connect(copy)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise CopyError(f"{path} failed SQLite's integrity check")
    con.close()
    env = db.AREAS[area][0]
    saved = os.environ.get(env), os.environ.pop("DATABASE_URL", None)
    os.environ[env] = str(copy)
    try:
        with db.transaction(area, write=False):
            pass                           # legacy upgrade + alembic, on the copy
    finally:
        if saved[0] is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = saved[0]
        if saved[1] is not None:
            os.environ["DATABASE_URL"] = saved[1]
        db.dispose_all()
    con = sqlite3.connect(copy)
    con.row_factory = sqlite3.Row
    return con


def _columns(table: str) -> list[str]:
    return [c.name for c in models.Base.metadata.tables[table].columns]


def _key(table: str) -> list[str]:
    return [c.name for c in models.Base.metadata.tables[table].primary_key.columns]


def _read_sqlite(con, table):
    have = {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}
    cols = _columns(table)
    # an old attempts table has no id column: its rowid is the id
    select = ", ".join(c if c in have else ("rowid AS id" if c == "id" else f"NULL AS {c}")
                       for c in cols)
    rows = [dict(r) for r in con.execute(f"SELECT {select} FROM {table}")]
    for row in rows:
        for c in JSON_COLUMNS & set(row):
            if isinstance(row[c], str):
                row[c] = json.loads(row[c])
    return rows


def _canonical(rows, table):
    """Checksum of a table's rows, in key order, JSON compared as data."""
    key = _key(table)
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda r: tuple(str(r[k]) for k in key)):
        digest.update(json.dumps([row.get(c) for c in _columns(table)], sort_keys=True,
                                 ensure_ascii=False, default=str).encode("utf-8"))
    return digest.hexdigest()


def _read_pg(conn, table):
    cols = _columns(table)
    return [dict(r) for r in conn.execute(sa.text(f"SELECT {', '.join(cols)} FROM {table}"))
            .mappings()]


def copy_sqlite(conn, rules: Path, auth: Path, *, replace=False) -> dict:
    """Copy both SQLite files into PostgreSQL (``conn``: owner role, open, no
    transaction yet).  Returns {table: rows}; raises CopyError and writes nothing
    if anything does not match."""
    from psycopg.types.json import Jsonb

    report = {}
    with tempfile.TemporaryDirectory(prefix="dbcopy-") as tmp:
        sources = {"auth": _source(Path(auth), "auth", Path(tmp)),
                   "rules": _source(Path(rules), "rules", Path(tmp))}
        try:
            with conn.begin():
                tables = [t for area in ("auth", "rules") for t in AREA_TABLES[area]]
                filled = [t for t in tables
                          if conn.execute(sa.text(f"SELECT EXISTS (SELECT 1 FROM {t})")).scalar()]
                if filled and not replace:
                    raise CopyError(f"PostgreSQL already has rows in {filled}; use --replace")
                if filled:
                    conn.execute(sa.text(f"TRUNCATE {', '.join(reversed(tables))} RESTART "
                                         "IDENTITY CASCADE"))
                for area in ("auth", "rules"):
                    for table in AREA_TABLES[area]:
                        rows = _read_sqlite(sources[area], table)
                        if rows:
                            cols = _columns(table)
                            conn.execute(
                                sa.text(f"INSERT INTO {table} ({', '.join(cols)}) VALUES "
                                        f"({', '.join(':' + c for c in cols)})"),
                                [{c: (Jsonb(r[c]) if c in JSON_COLUMNS and r[c] is not None
                                      else r[c]) for c in cols} for r in rows])
                        if "id" in _columns(table):
                            conn.execute(sa.text(
                                f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                                f"COALESCE((SELECT MAX(id) FROM {table}), 1), "
                                f"(SELECT MAX(id) FROM {table}) IS NOT NULL)"))
                        back = _read_pg(conn, table)
                        if len(back) != len(rows) or _canonical(back, table) != _canonical(rows, table):
                            raise CopyError(f"{table}: {len(rows)} rows in SQLite, {len(back)} "
                                            "in PostgreSQL, or their contents differ")
                        report[table] = len(rows)
                # every copied owner gets a fresh stamp: no rule list cached before
                # the copy can be served after it
                now = time.time_ns() // 1000
                conn.execute(sa.text(
                    "INSERT INTO library_stamps(owner, stamp) SELECT DISTINCT owner, :now FROM "
                    "rules UNION SELECT '', :now ON CONFLICT(owner) DO UPDATE SET "
                    "stamp=excluded.stamp"), {"now": now})
        finally:
            for con in sources.values():
                con.close()
    return report


def verify(conn, rules: Path, auth: Path) -> dict:
    """Compare SQLite and PostgreSQL table by table; {table: (sqlite, pg, same)}."""
    out = {}
    with tempfile.TemporaryDirectory(prefix="dbverify-") as tmp:
        sources = {"auth": _source(Path(auth), "auth", Path(tmp)),
                   "rules": _source(Path(rules), "rules", Path(tmp))}
        try:
            for area, tables in AREA_TABLES.items():
                for table in tables:
                    a, b = _read_sqlite(sources[area], table), _read_pg(conn, table)
                    out[table] = (len(a), len(b), _canonical(a, table) == _canonical(b, table))
        finally:
            for con in sources.values():
                con.close()
            conn.rollback()                    # read only: end the transaction it began
    return out


# --------------------------------------------------------------------------- #
# command line
# --------------------------------------------------------------------------- #
def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m app.dbmigrate")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("upgrade")
    down = sub.add_parser("downgrade")
    down.add_argument("revision")
    for name in ("copy-sqlite", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--rules", required=True)
        p.add_argument("--auth", required=True)
        if name == "copy-sqlite":
            p.add_argument("--replace", action="store_true")
    args = parser.parse_args(argv)
    address = os.environ.get("MIGRATION_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not address or not address.startswith("postgresql"):
        sys.exit("MIGRATION_DATABASE_URL must point to PostgreSQL")
    engine = sa.create_engine(address)
    with engine.connect() as conn:
        if args.command == "upgrade":
            conn.execute(sa.text("SELECT pg_advisory_lock(727000)"))
            upgrade_and_grant(conn, os.environ.get("APP_DB_ROLE"))
            conn.commit()
            print("schema at", migrate_runner.current(conn))
        elif args.command == "downgrade":
            migrate_runner.downgrade(conn, args.revision)
            conn.commit()
            print("schema at", migrate_runner.current(conn))
        elif args.command == "copy-sqlite":
            for table, n in copy_sqlite(conn, Path(args.rules), Path(args.auth),
                                        replace=args.replace).items():
                print(f"{table:10} {n:>8} rows copied and verified")
        else:
            bad = 0
            for table, (a, b, same) in verify(conn, Path(args.rules), Path(args.auth)).items():
                bad += not (a == b and same)
                print(f"{table:10} sqlite {a:>8}  postgresql {b:>8}  {'same' if a == b and same else 'DIFFERENT'}")
            sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
