"""Persistent, versioned rule library (SQLite, standard library only).

Every rule, decision, question and run belongs to one *owner*: an account's
private folder id, or ``SHARED`` for the library everyone uses.  Cleaning applies
the owner's rules plus the shared ones, so nobody's data is ever changed by
another person's learning.  A private rule reaches the shared library only when
its owner offers it and the administrator approves it; only generic kinds can be
offered, and the offer carries no owner, file name or row counts.

Every version is kept, so any change can be rolled back.  An approved (waiting
for review) version holds only the *additions* it proposes; activating it merges
them into the active map as a new version.  ``decisions`` remembers every value
already judged (mapped / kept / rejected / pending) - that is what stops the AI
being asked the same question twice.

Lifecycle of a version (``versions.status``)::

    candidate -> testing -> approved -> active -> deprecated
                        \\-> rejected         \\-> (rule) quarantined

* candidate  - proposed (by the AI, a reference table or a person), not tested;
* testing    - its tests are running;
* rejected   - a test failed, or a reviewer said no; kept with its test results;
* approved   - every test passed; waits for a person (meaning-dependent rules,
               and always for AI-written code: the administrator);
* active     - applied to new files;
* deprecated - replaced by a newer version (still available for rollback).

A rule whose active version keeps failing on real files is *quarantined*
(``rules.quarantined``): switched off until a person switches it on again.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from app.config import MAX_OPEN_ISSUES
from app.db import jl, json_text, jv, register_legacy_upgrade, transaction
from app.etl.rules import RuleError, validate_spec

SHARED = ""
# kinds that mean the same in anyone's data; corrections and column-specific
# categories are a person's own
SHAREABLE = ("number_affix", "number_words", "date_months", "category")
_KEEP_RUNS = 5000            # runs and audit entries kept

_DEFAULT_DB = Path(__file__).resolve().parents[3] / "data" / "rules" / "rules.db"
STALE_SECONDS = 900          # an analysis older than this was interrupted
MAX_ATTEMPTS = 3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rules (
    id INTEGER PRIMARY KEY, owner TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL, scope TEXT NOT NULL,
    column_hint TEXT, active_version INTEGER, enabled INTEGER NOT NULL DEFAULT 1,
    successes INTEGER NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0,
    corrections INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL,
    quarantined INTEGER NOT NULL DEFAULT 0, last_used REAL,
    UNIQUE (owner, kind, scope));
CREATE TABLE IF NOT EXISTS versions (
    rule_id INTEGER NOT NULL REFERENCES rules(id), version INTEGER NOT NULL,
    status TEXT NOT NULL, spec TEXT NOT NULL, source TEXT NOT NULL,
    confidence REAL NOT NULL, evidence TEXT NOT NULL, created REAL NOT NULL,
    tests TEXT, applicability TEXT,
    PRIMARY KEY (rule_id, version));
CREATE TABLE IF NOT EXISTS decisions (
    owner TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL, scope TEXT NOT NULL, value TEXT NOT NULL,
    decision TEXT NOT NULL, updated REAL NOT NULL,
    PRIMARY KEY (owner, kind, scope, value));
CREATE TABLE IF NOT EXISTS issues (
    id INTEGER PRIMARY KEY, owner TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL, scope TEXT NOT NULL,
    fingerprint TEXT NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0, error TEXT, updated REAL NOT NULL,
    UNIQUE (owner, fingerprint));
CREATE INDEX IF NOT EXISTS issues_status ON issues(status);
CREATE TABLE IF NOT EXISTS served (owner TEXT PRIMARY KEY, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, owner TEXT NOT NULL DEFAULT '', created REAL NOT NULL,
    source TEXT, rows_before INTEGER, rows_after INTEGER, values_changed INTEGER,
    rules_applied INTEGER, cells_changed INTEGER, unknown_issues INTEGER,
    new_issues INTEGER);
CREATE INDEX IF NOT EXISTS runs_owner ON runs(owner, id);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY, owner TEXT NOT NULL DEFAULT '', created REAL NOT NULL,
    action TEXT NOT NULL, rule_id INTEGER, version INTEGER, detail TEXT);
CREATE INDEX IF NOT EXISTS audit_owner ON audit(owner, id);
CREATE TABLE IF NOT EXISTS answers (
    question TEXT PRIMARY KEY, answer TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS shares (
    id INTEGER PRIMARY KEY, rule_id INTEGER NOT NULL REFERENCES rules(id),
    version INTEGER NOT NULL, kind TEXT NOT NULL, scope TEXT NOT NULL,
    spec TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', created REAL NOT NULL,
    decided REAL, UNIQUE (rule_id, version));
"""
# tables whose uniqueness changed when learning became private
_REBUILD = ("rules", "decisions", "issues", "runs", "audit")


def db_path():
    """The SQLite file (development), and the folder every process shares for
    its cross-process locks - also when the rules live in PostgreSQL."""
    return Path(os.environ.get("RULES_DB") or _DEFAULT_DB).resolve()


def _migrate(con):
    """A SQLite file made before Alembic: bring it to the baseline revision.
    A database made before learning was private is upgraded too: everything in
    it was shared, and stays shared.  (``con`` is a sqlite3 connection.)"""
    def columns(table):
        return [r["name"] for r in con.execute(f"PRAGMA table_info({table})")]

    # renaming a table must not redirect the others' references to it
    con.execute("PRAGMA legacy_alter_table=ON")
    con.execute("BEGIN IMMEDIATE")
    old = [t for t in _REBUILD if columns(t) and "owner" not in columns(t)]
    for table in old:
        con.execute(f"ALTER TABLE {table} RENAME TO old_{table}")
    for index in ("issues_status",) if old else ():
        con.execute(f"DROP INDEX IF EXISTS {index}")
    for statement in _SCHEMA.split(";"):
        if statement.strip():
            con.execute(statement)
    for table in old:
        shared = ",".join(c for c in columns(f"old_{table}") if c in columns(table))
        con.execute(f"INSERT INTO {table}({shared}) SELECT {shared} FROM old_{table}")
        con.execute(f"DROP TABLE old_{table}")
    # the rule lifecycle: test results, applicability, quarantine
    for table, column, declaration in (
            ("versions", "tests", "TEXT"), ("versions", "applicability", "TEXT"),
            ("rules", "quarantined", "INTEGER NOT NULL DEFAULT 0"),
            ("rules", "last_used", "REAL")):
        if column not in columns(table):
            con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
    con.execute("UPDATE versions SET status='approved' WHERE status='pending'")
    con.execute("UPDATE versions SET status='deprecated' WHERE status='superseded'")
    con.execute("COMMIT")


register_legacy_upgrade("rules", _migrate)


def _tx(write=True, owner=None):
    """``owner``: whose rows (row-level security on PostgreSQL); None = system.
    The shared library (owner '') is written only by the system: the learner
    and the administrator."""
    return transaction("rules", write=write, owner=None if owner == SHARED else owner)


def _ctx(owners):
    """The security context for a call limited to ``owners``."""
    return owners[0] if owners and len(owners) == 1 else None


# what changes the rule library: the cached rule list of that owner is stale
_CHANGES = frozenset({"approved", "auto_approved", "rolled_back", "enabled", "disabled",
                      "suspended", "rejected", "corrected", "shared"})


def _log(con, owner, action, rule_id=None, version=None, **detail):
    now = time.time()
    audit_id = con.execute(
        "INSERT INTO audit(owner, created, action, rule_id, version, detail) "
        "VALUES (?,?,?,?,?,?) RETURNING id",
        (owner, now, action, rule_id, version, jv(con, detail))).fetchone()["id"]
    if audit_id % 500 == 0:
        con.execute("DELETE FROM audit WHERE id<=?", (audit_id - 4 * _KEEP_RUNS,))
    if action in ("ai_call", "ai_cache_hit"):
        con.execute("INSERT INTO ai_requests(owner, kind, stage, model, seconds, cached, created)"
                    " VALUES (?,?,?,?,?,?,?)",
                    (owner, detail.get("kind"), detail.get("stage"), detail.get("model"),
                     float(detail.get("seconds") or 0), int(action == "ai_cache_hit"), now))
    if action in _CHANGES:
        bump_stamp(con, owner)


def bump_stamp(con, owner):
    """Microseconds, and always more than before: a reset or restored database
    can never repeat a stamp an earlier state of the library had."""
    now = time.time_ns() // 1000
    con.execute("INSERT INTO library_stamps(owner, stamp) VALUES (?, ?) ON CONFLICT(owner) DO "
                "UPDATE SET stamp=CASE WHEN library_stamps.stamp >= excluded.stamp THEN "
                "library_stamps.stamp + 1 ELSE excluded.stamp END", (owner, now))


def log(owner, action, **detail):
    with _tx(owner=owner) as con:
        _log(con, owner, action, **detail)


def stamp(owner=SHARED):
    """Changes whenever a rule that applies to ``owner``'s files changes - the
    key under which their rule list is cached."""
    with _tx(write=False, owner=owner) as con:
        return con.execute("SELECT COALESCE(SUM(stamp), 0) FROM library_stamps WHERE owner IN "
                           "(?,?)", (SHARED, owner)).fetchone()[0]


def _confidence(base, row):
    """Prior from validation, updated by real use; mistakes weigh double."""
    good, bad = row["successes"], row["failures"] + row["corrections"]
    return round((base * 5 + good) / (5 + good + 2 * bad), 3)


def _decide(con, owner, kind, scope, values, decision):
    con.executemany(
        "INSERT INTO decisions(owner, kind, scope, value, decision, updated) "
        "VALUES (?,?,?,?,?,?) ON CONFLICT(owner, kind, scope, value) "
        "DO UPDATE SET decision=excluded.decision, updated=excluded.updated",
        [(owner, kind, scope, v, decision, time.time()) for v in values])


def _keys(kind, spec):
    if kind == "number_affix":
        return [spec["affix"]]
    return list(spec.get("map") or {})


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def active_rules(owner=SHARED):
    """The rules for one owner's data: their own first, then the shared ones."""
    with _tx(write=False, owner=owner) as con:
        rows = con.execute(
            "SELECT r.*, v.version, v.spec, v.confidence FROM rules r JOIN versions v "
            "ON v.rule_id=r.id AND v.version=r.active_version "
            "WHERE r.enabled=1 AND r.owner IN (?,?) ORDER BY r.owner DESC, r.id",
            (SHARED, owner)).fetchall()
    own, out = {}, []
    for r in rows:
        spec, key = jl(r["spec"]), (r["kind"], r["scope"])
        if "map" in spec:
            if r["owner"] == owner != SHARED:
                own[key] = set(spec["map"]) | set(spec["map"].values())
            elif key in own:                # the owner's own choice wins
                spec = {"map": {s: d for s, d in spec["map"].items() if s not in own[key]}}
                if not spec["map"]:
                    continue
        out.append({"id": r["id"], "version": r["version"], "kind": r["kind"],
                    "scope": r["scope"], "spec": spec, "shared": r["owner"] == SHARED,
                    "confidence": _confidence(r["confidence"], r)})
    return out


def cached_active_rules(owner=SHARED):
    """``active_rules`` through the cache.  The key is the library stamp, which
    every change to a rule that applies to this owner bumps: never stale."""
    from app.cache import cache

    return cache.get_or_compute("rules", owner, [stamp(owner)],
                                lambda: active_rules(owner), 600)


def _version_dict(r):
    return {"version": r["version"], "status": r["status"],
            "spec": jl(r["spec"]), "source": r["source"],
            "confidence": r["confidence"], "evidence": jl(r["evidence"]),
            "tests": jl(r["tests"]) if r["tests"] else [],
            "applicability": jl(r["applicability"]) if r["applicability"] else None,
            "created": r["created"]}


VERSIONS_SHOWN = 10


def _state(rule, versions):
    """One word for where a rule is in its life (see the module docstring)."""
    if rule["quarantined"]:
        return "quarantined"
    if rule["active_version"] is not None:
        return "active" if rule["enabled"] else "deprecated"
    latest = versions[0]["status"] if versions else "candidate"
    return {"deprecated": "deprecated"}.get(latest, latest)


def list_rules(owner=SHARED, limit=100, offset=0):
    """The owner's rules and the shared library (newest versions first)."""
    with _tx(write=False, owner=owner) as con:
        rows = con.execute(
            "SELECT * FROM rules WHERE owner IN (?,?) ORDER BY id DESC LIMIT ? OFFSET ?",
            (SHARED, owner, limit, offset)).fetchall()
        offered = {(r["rule_id"], r["version"]): r["status"] for r in con.execute(
            "SELECT rule_id, version, status FROM shares")}
        versions = {}
        if rows:
            marks = ",".join("?" * len(rows))
            for v in con.execute(
                    f"SELECT * FROM versions WHERE rule_id IN ({marks}) "
                    "ORDER BY version DESC", [r["id"] for r in rows]):
                versions.setdefault(v["rule_id"], []).append(v)
    out = []
    for r in rows:
        vs = versions.get(r["id"], [])
        act = next((v for v in vs if v["version"] == r["active_version"]), None)
        # the active version and anything awaiting review always; then the newest
        shown = [v for v in vs if v["version"] == r["active_version"]
                 or v["status"] in ("approved", "candidate", "testing")]
        shown += [v for v in vs if v not in shown][:max(0, VERSIONS_SHOWN - len(shown))]
        shown.sort(key=lambda v: -v["version"])
        out.append({
            "id": r["id"], "kind": r["kind"], "scope": r["scope"],
            "column": r["column_hint"], "enabled": bool(r["enabled"]),
            "active_version": r["active_version"],
            "state": _state(r, vs),
            "confidence": _confidence(act["confidence"], r) if act else None,
            "successes": r["successes"], "failures": r["failures"],
            "corrections": r["corrections"], "last_used": r["last_used"],
            "shared": r["owner"] == SHARED,
            "offer": offered.get((r["id"], r["active_version"])),
            "can_offer": bool(act) and r["owner"] != SHARED
            and _shareable(r["kind"], r["scope"]),
            "versions": [_version_dict(v) for v in shown],
            "versions_total": len(vs),
        })
    return out


def _owned(con, rule_id, owners):
    """The rule, if it belongs to one of ``owners`` (None = any)."""
    rule = con.execute("SELECT * FROM rules WHERE id=?", (rule_id,)).fetchone()
    if rule is None or (owners is not None and rule["owner"] not in owners):
        raise RuleError("no such rule")
    return rule


def get_rule(rule_id, owners=None):
    with _tx(write=False, owner=_ctx(owners)) as con:
        try:
            r = _owned(con, rule_id, owners)
        except RuleError:
            return None
        vs = con.execute("SELECT * FROM versions WHERE rule_id=? ORDER BY version DESC",
                         (rule_id,)).fetchall()
    return {"id": r["id"], "owner": r["owner"], "kind": r["kind"], "scope": r["scope"],
            "column": r["column_hint"], "enabled": bool(r["enabled"]),
            "active_version": r["active_version"],
            "versions": [_version_dict(v) for v in vs]}


def stats(owner=SHARED, recent=20):
    with _tx(write=False, owner=owner) as con:
        def one(sql, *a):
            return con.execute(sql, a).fetchone()[0]
        both = (SHARED, owner)
        calls = con.execute(
            "SELECT COALESCE(SUM(1 - cached), 0) AS calls, COALESCE(SUM(seconds), 0) AS seconds, "
            "COALESCE(SUM(cached), 0) AS hits FROM ai_requests WHERE owner=?", (owner,)).fetchone()
        return {
            "active_rules": one("SELECT COUNT(*) FROM rules WHERE enabled=1 "
                                "AND active_version IS NOT NULL AND owner IN (?,?)", *both),
            "pending": one("SELECT COUNT(*) FROM versions v JOIN rules r ON r.id=v.rule_id "
                           "WHERE v.status='approved' AND r.owner IN (?,?)", *both),
            "quarantined": one("SELECT COUNT(*) FROM rules WHERE quarantined=1 "
                               "AND owner IN (?,?)", *both),
            "rejected": one("SELECT COUNT(*) FROM versions v JOIN rules r ON r.id=v.rule_id "
                            "WHERE v.status='rejected' AND r.owner=?", owner),
            "times_reused": one("SELECT COALESCE(SUM(successes),0) FROM rules "
                                "WHERE owner IN (?,?)", *both),
            "open_issues": one("SELECT COUNT(*) FROM issues WHERE status IN "
                               "('open','analyzing') AND owner=?", owner),
            "failed_issues": one("SELECT COUNT(*) FROM issues WHERE status='failed' "
                                 "AND owner=?", owner),
            "ai_calls": calls[0],
            "ai_seconds": round(calls[1], 1),
            "ai_cache_hits": calls[2],
            "runs": history(owner, recent, con=con),
        }


def activity(owner=SHARED, limit=30):
    """Recent AI requests, test failures and rule failures of one account."""
    with _tx(write=False, owner=owner) as con:
        rows = con.execute(
            "SELECT * FROM audit WHERE owner=? AND action IN ('ai_call','ai_cache_hit',"
            "'validation_failed','failure','suspended','rejected','proposed',"
            "'auto_approved','approved','rolled_back') ORDER BY id DESC LIMIT ?",
            (owner, limit)).fetchall()
        return [{**{k: r[k] for k in r.keys() if k != "owner"},
                 "detail": jl(r["detail"])} for r in rows]


def history(owner, limit=50, offset=0, con=None):
    """One account's cleaning runs, newest first."""
    if con is None:
        with _tx(write=False, owner=owner) as con:
            return history(owner, limit, offset, con)
    return [{k: r[k] for k in r.keys() if k != "owner"} for r in con.execute(
        "SELECT * FROM runs WHERE owner=? ORDER BY id DESC LIMIT ? OFFSET ?",
        (owner, limit, offset))]


def audit_log(owner=SHARED, limit=100, offset=0):
    with _tx(write=False, owner=owner) as con:
        return [{**{k: r[k] for k in r.keys() if k != "owner"},
                 "detail": jl(r["detail"])} for r in con.execute(
            "SELECT * FROM audit WHERE owner=? ORDER BY id DESC LIMIT ? OFFSET ?",
            (owner, limit, offset))]


# --------------------------------------------------------------------------- #
# issues
# --------------------------------------------------------------------------- #
def _known(con, owner, kind, scope):
    return {r["value"] for r in con.execute(
        "SELECT value FROM decisions WHERE owner IN (?,?) AND kind=? AND scope=?",
        (SHARED, owner, kind, scope))}


def submit_issues(issues, owner=SHARED):
    """Queue only what has not been judged yet; returns how many were queued."""
    if not issues:
        return 0
    queued = 0
    with _tx(owner=owner) as con:
        room = MAX_OPEN_ISSUES - con.execute(
            "SELECT COUNT(*) FROM issues WHERE owner=? AND status<>'failed'",
            (owner,)).fetchone()[0]
        for issue in issues:
            if queued >= room:
                break
            kind, scope = issue["kind"], issue["scope"]
            known = _known(con, owner, kind, scope)
            values = [v for v in issue["values"] if v["value"] not in known]
            if not values:
                continue
            fingerprint = json.dumps(
                [kind, scope, sorted(v["value"] for v in values)], ensure_ascii=False)
            cur = con.execute(
                "INSERT INTO issues(owner, kind, scope, fingerprint, payload,"
                " status, updated) VALUES (?,?,?,?,?, 'open', ?) ON CONFLICT DO NOTHING",
                (owner, kind, scope, fingerprint,
                 jv(con, {**issue, "values": values}), time.time()))
            queued += cur.rowcount
    return queued


def claim_issue(owner=None):
    """Atomically take one open (or abandoned) issue - of ``owner`` if given,
    else of whoever has waited longest since their last turn."""
    now = time.time()
    with _tx(owner=owner) as con:
        row = con.execute(
            "SELECT i.* FROM issues i LEFT JOIN served s ON s.owner=i.owner "
            "WHERE (i.status='open' OR (i.status='analyzing' AND i.updated < ?)) "
            "AND (CAST(? AS TEXT) IS NULL OR i.owner=?) ORDER BY COALESCE(s.at, 0), i.id LIMIT 1",
            (now - STALE_SECONDS, owner, owner)).fetchone()
        if row is None:
            return None
        con.execute("UPDATE issues SET status='analyzing', updated=? WHERE id=?",
                    (now, row["id"]))
        con.execute("INSERT INTO served(owner, at) VALUES (?,?) ON CONFLICT(owner) DO UPDATE "
                    "SET at=excluded.at", (row["owner"], now))
        issue = jl(row["payload"])
        known = _known(con, row["owner"], issue["kind"], issue["scope"])
    issue["values"] = [v for v in issue["values"] if v["value"] not in known]
    issue["id"], issue["owner"] = row["id"], row["owner"]
    return issue


def release_issue(issue_id, error=None, *, retry=False):
    """Finish an issue; ``retry`` puts it back without using up an attempt."""
    with _tx() as con:
        if error is None:
            con.execute("DELETE FROM issues WHERE id=?", (issue_id,))
        elif retry:
            con.execute("UPDATE issues SET status='open', error=?, updated=? WHERE id=?",
                        (error, time.time(), issue_id))
        else:
            con.execute(
                "UPDATE issues SET attempts=attempts+1, error=?, updated=?, status="
                "CASE WHEN attempts+1 >= ? THEN 'failed' ELSE 'open' END WHERE id=?",
                (error, time.time(), MAX_ATTEMPTS, issue_id))


def requeue_issue(issue_id):
    with _tx() as con:
        con.execute("UPDATE issues SET status='open', updated=? WHERE id=?",
                    (time.time(), issue_id))


def open_issue_count():
    with _tx(write=False) as con:
        return con.execute("SELECT COUNT(*) FROM issues WHERE status IN "
                           "('open','analyzing')").fetchone()[0]


def decide(owner, kind, scope, values, decision):
    with _tx(owner=owner) as con:
        _decide(con, owner, kind, scope, values, decision)


def reconsider(owner=SHARED):
    """Forget the owner's "leave it alone" verdicts and failed issues, so the next
    file that shows them asks again (e.g. after switching to a better model)."""
    with _tx(owner=owner) as con:
        n = con.execute("DELETE FROM decisions WHERE decision='kept' AND owner=?",
                        (owner,)).rowcount
        con.execute("DELETE FROM issues WHERE status='failed' AND owner=?", (owner,))
        con.execute("DELETE FROM answers")
        _log(con, owner, "reconsider", cleared=n)
        return n


def cached_answer(question):
    """What the model already replied to exactly this question, or None."""
    with _tx(write=False) as con:
        row = con.execute("SELECT answer FROM answers WHERE question=?", (question,)).fetchone()
    return jl(row["answer"]) if row else None


def cache_answer(question, answer):
    with _tx() as con:
        con.execute("INSERT INTO answers(question, answer, created) VALUES (?,?,?) "
                    "ON CONFLICT(question) DO UPDATE SET answer=excluded.answer, created=excluded.created",
                    (question, jv(con, answer), time.time()))


# --------------------------------------------------------------------------- #
# writing rules
# --------------------------------------------------------------------------- #
def _next_version(con, rule_id):
    return con.execute("SELECT COALESCE(MAX(version),0)+1 FROM versions WHERE rule_id=?",
                       (rule_id,)).fetchone()[0]


def _insert_version(con, rule_id, version, status, spec, source, confidence, evidence,
                    tests=None, applicability=None):
    con.execute(
        "INSERT INTO versions(rule_id, version, status, spec, source, confidence, evidence,"
        " created, tests, applicability) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (rule_id, version, status, jv(con, spec), source, confidence, jv(con, evidence), time.time(),
         jv(con, tests) if tests is not None else None,
         jv(con, applicability) if applicability is not None else None))


def _activate(con, rule, spec, source, confidence, evidence, tests=None, applicability=None):
    """Merge ``spec`` into the active version and make the result active.  Maps
    grow; any other kind of rule is replaced as a whole."""
    merged = spec
    if rule["active_version"] is not None and set(spec) == {"map"}:
        old = jl(con.execute(
            "SELECT spec FROM versions WHERE rule_id=? AND version=?",
            (rule["id"], rule["active_version"])).fetchone()["spec"])
        if set(old) == {"map"}:
            merged = {"map": {**old["map"], **spec["map"]}}
    merged = validate_spec(rule["kind"], merged)
    version = _next_version(con, rule["id"])
    con.execute("UPDATE versions SET status='deprecated' WHERE rule_id=? AND "
                "status='active'", (rule["id"],))
    _insert_version(con, rule["id"], version, "active", merged, source, confidence,
                    evidence, tests, applicability)
    con.execute("UPDATE rules SET active_version=?, enabled=1, quarantined=0 WHERE id=?",
                (version, rule["id"]))
    _decide(con, rule["owner"], rule["kind"], rule["scope"],
            _keys(rule["kind"], spec), "mapped")
    return version


def _rule_row(con, owner, kind, scope, column):
    con.execute("INSERT INTO rules(owner, kind, scope, column_hint, created) "
                "VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING", (owner, kind, scope, column, time.time()))
    return con.execute("SELECT * FROM rules WHERE owner=? AND kind=? AND scope=?",
                       (owner, kind, scope)).fetchone()


def add_candidate(kind, scope, column, spec, *, source, confidence, evidence,
                  applicability=None, owner=SHARED):
    """Record a proposal before it is tested; returns (rule_id, version).

    The spec is stored as the proposer wrote it (after the schema check), so a
    rejected candidate and why it failed stay visible."""
    with _tx(owner=owner) as con:
        rule = _rule_row(con, owner, kind, scope, column)
        version = _next_version(con, rule["id"])
        _insert_version(con, rule["id"], version, "candidate", spec, source, confidence,
                        evidence, [], applicability)
        _log(con, owner, "proposed", rule["id"], version, source=source, kind=kind)
        return rule["id"], version


def set_status(rule_id, version, status, *, tests=None, reason=None):
    """Move a candidate along: testing / approved / rejected (with its tests)."""
    if status not in ("testing", "approved", "rejected"):
        raise RuleError(f"unknown status {status!r}")
    with _tx() as con:
        row = con.execute("SELECT r.owner, r.kind, r.scope, v.spec, v.status FROM versions v "
                          "JOIN rules r ON r.id=v.rule_id WHERE v.rule_id=? AND v.version=?",
                          (rule_id, version)).fetchone()
        if row is None or row["status"] not in ("candidate", "testing"):
            raise RuleError("no such candidate")
        con.execute("UPDATE versions SET status=?, tests=COALESCE(?, tests) WHERE rule_id=? "
                    "AND version=?", (status, jv(con, tests) if tests is not None else None,
                                      rule_id, version))
        if status == "approved":
            _decide(con, row["owner"], row["kind"], row["scope"],
                    _keys(row["kind"], jl(row["spec"])), "pending")
        if status == "rejected":
            _log(con, row["owner"], "validation_failed", rule_id, version, reason=reason,
                 tests=[t for t in tests or [] if not t["passed"]][:12])


def activate_candidate(rule_id, version, *, tests=None):
    """A candidate that passed every test and may go live without a person
    (reversible kinds only - the caller decides)."""
    with _tx() as con:
        row = con.execute("SELECT * FROM versions WHERE rule_id=? AND version=? AND status "
                          "IN ('candidate','testing')", (rule_id, version)).fetchone()
        if row is None:
            raise RuleError("no such candidate")
        rule = con.execute("SELECT * FROM rules WHERE id=?", (rule_id,)).fetchone()
        con.execute("UPDATE versions SET status='deprecated', tests=? WHERE rule_id=? AND "
                    "version=?", (jv(con, tests or []), rule_id, version))
        new = _activate(con, rule, jl(row["spec"]), row["source"], row["confidence"],
                        jl(row["evidence"]), tests,
                        jl(row["applicability"]) if row["applicability"] else None)
        _log(con, rule["owner"], "auto_approved", rule_id, new, source=row["source"],
             spec=jl(row["spec"]))
        return new


def examples_for(owner, kind, scope, limit=50):
    """Proven {"input", "expected"} pairs of this rule's earlier versions: what a
    new version must still do (regression)."""
    with _tx(write=False, owner=owner) as con:
        rows = con.execute(
            "SELECT v.evidence FROM versions v JOIN rules r ON r.id=v.rule_id WHERE "
            "r.owner=? AND r.kind=? AND r.scope=? AND v.status IN ('active','deprecated',"
            "'approved') ORDER BY v.version DESC", (owner, kind, scope)).fetchall()
    out = {}
    for row in rows:
        for pair in jl(row["evidence"]).get("examples", []):
            out.setdefault(pair["input"], pair)
    return list(out.values())[:limit]


def code_reviews(limit=50):
    """AI-written code waiting for the administrator - without whose it is."""
    with _tx(write=False) as con:
        rows = con.execute(
            "SELECT r.id, r.kind, r.scope, v.version, v.spec, v.tests, v.evidence, v.created "
            "FROM versions v JOIN rules r ON r.id=v.rule_id WHERE v.status='approved' AND "
            f"{json_text(con, 'v.spec', 'code')} IS NOT NULL ORDER BY v.created LIMIT ?",
            (limit,)).fetchall()
    return [{"id": r["id"], "kind": r["kind"], "scope": r["scope"], "version": r["version"],
             "spec": jl(r["spec"]), "tests": jl(r["tests"] or "[]"),
             "examples": jl(r["evidence"]).get("examples", []), "created": r["created"]}
            for r in rows]


def register(kind, scope, column, spec, *, source, confidence, evidence,
             auto_approve, owner=SHARED, tests=None, applicability=None):
    """Store a validated candidate as active or approved (waiting for review);
    returns (id, status).

    One rule per (owner, kind, scope), so duplicates are impossible by
    construction.
    """
    spec = validate_spec(kind, spec)
    with _tx(owner=owner) as con:
        rule = _rule_row(con, owner, kind, scope, column)
        if auto_approve:
            version = _activate(con, rule, spec, source, confidence, evidence, tests,
                                applicability)
            _log(con, owner, "auto_approved" if source == "ai" else "approved",
                 rule["id"], version, source=source, spec=spec)
            return rule["id"], "active"
        version = _next_version(con, rule["id"])
        _insert_version(con, rule["id"], version, "approved", spec, source, confidence,
                        evidence, tests, applicability)
        _decide(con, owner, kind, scope, _keys(kind, spec), "pending")
        _log(con, owner, "proposed", rule["id"], version, source=source, spec=spec)
        return rule["id"], "approved"


def _pending(con, rule_id, version, owners):
    rule = _owned(con, rule_id, owners)
    row = con.execute("SELECT * FROM versions WHERE rule_id=? AND version=? AND "
                      "status='approved'", (rule_id, version)).fetchone()
    if row is None:
        raise RuleError("no such version waiting for review")
    return rule, row


def approve(rule_id, version, spec, *, rejected=(), corrected=0, owners=None, tests=None):
    """Activate a version that passed its tests, as ``spec`` (possibly edited by
    the reviewer, in which case it was tested again)."""
    with _tx(owner=_ctx(owners)) as con:
        rule, row = _pending(con, rule_id, version, owners)
        con.execute("UPDATE versions SET status='deprecated' WHERE rule_id=? AND "
                    "version=?", (rule_id, version))
        new = _activate(con, rule, spec, row["source"] + "+reviewed", 0.95,
                        {**{k: v for k, v in jl(row["evidence"]).items()
                            if k != "delta"}, "reviewed": True,
                         "entries_corrected_by_reviewer": corrected},
                        tests if tests is not None else
                        (jl(row["tests"]) if row["tests"] else None),
                        jl(row["applicability"]) if row["applicability"] else None)
        _decide(con, rule["owner"], rule["kind"], rule["scope"], rejected, "rejected")
        _log(con, rule["owner"], "approved", rule_id, new, from_version=version, spec=spec,
             rejected=list(rejected), corrected=corrected)
        return new


def reject(rule_id, version, owners=None):
    with _tx(owner=_ctx(owners)) as con:
        rule, row = _pending(con, rule_id, version, owners)
        con.execute("UPDATE versions SET status='rejected' WHERE rule_id=? AND "
                    "version=?", (rule_id, version))
        _decide(con, rule["owner"], rule["kind"], rule["scope"],
                _keys(rule["kind"], jl(row["spec"])), "rejected")
        _log(con, rule["owner"], "rejected", rule_id, version)


def rollback(rule_id, version, owners=None):
    """Make an earlier version active again (as a new version, so history is
    never rewritten)."""
    with _tx(owner=_ctx(owners)) as con:
        rule = _owned(con, rule_id, owners)
        # a complete version (not a reviewer's partial proposal: evidence.delta)
        row = con.execute(
            "SELECT * FROM versions WHERE rule_id=? AND version=? AND status IN "
            f"('active','deprecated') AND {json_text(con, 'evidence', 'delta')} IS NULL",
            (rule_id, version)).fetchone()
        if row is None or version == rule["active_version"]:
            raise RuleError("that version cannot be rolled back to")
        new = _next_version(con, rule_id)
        con.execute("UPDATE versions SET status='deprecated' WHERE rule_id=? AND "
                    "status='active'", (rule_id,))
        con.execute(
            "INSERT INTO versions(rule_id, version, status, spec, source, confidence, "
            "evidence, created, tests, applicability) SELECT rule_id, ?, 'active', spec, ?, "
            "confidence, evidence, ?, tests, applicability FROM versions WHERE rule_id=? "
            "AND version=?", (new, f"rollback to v{version}", time.time(), rule_id, version))
        con.execute("UPDATE rules SET active_version=?, enabled=1, quarantined=0 WHERE id=?",
                    (new, rule_id))
        _log(con, rule["owner"], "rolled_back", rule_id, new, to_version=version)
        return new


def set_enabled(rule_id, enabled, reason="user", owners=None):
    """Switch a rule off (deprecated) or on again (which also ends a quarantine)."""
    with _tx(owner=_ctx(owners)) as con:
        rule = _owned(con, rule_id, owners)
        con.execute("UPDATE rules SET enabled=?, quarantined=CASE WHEN ?=1 THEN 0 "
                    "ELSE quarantined END WHERE id=?", (int(enabled), int(enabled), rule_id))
        _log(con, rule["owner"], "enabled" if enabled else "disabled", rule_id,
             reason=reason)


# --------------------------------------------------------------------------- #
# sharing: private rule -> (owner offers) -> (administrator approves) -> library
# --------------------------------------------------------------------------- #
def _shareable(kind, scope):
    return kind in SHAREABLE and not scope.startswith("col:")


def offer(rule_id, owner):
    """Offer the active version of a private, generic rule to everyone."""
    with _tx(owner=owner) as con:
        rule = _owned(con, rule_id, (owner,))
        if rule["owner"] == SHARED or rule["active_version"] is None:
            raise RuleError("only an active private rule can be offered")
        if not _shareable(rule["kind"], rule["scope"]):
            raise RuleError("this rule is about your own columns, so it stays private")
        spec = con.execute("SELECT spec FROM versions WHERE rule_id=? AND version=?",
                           (rule_id, rule["active_version"])).fetchone()["spec"]
        con.execute("INSERT INTO shares(rule_id, version, kind, scope, spec, created)"
                    " VALUES (?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                    (rule_id, rule["active_version"], rule["kind"], rule["scope"],
                     jv(con, jl(spec)), time.time()))
        _log(con, owner, "offered", rule_id, rule["active_version"])


def list_offers(limit=50, offset=0):
    """Open offers, without anything that says whose they are."""
    with _tx(write=False) as con:
        return [{"id": r["id"], "kind": r["kind"], "scope": r["scope"],
                 "spec": jl(r["spec"]), "created": r["created"]}
                for r in con.execute("SELECT * FROM shares WHERE status='pending' "
                                     "ORDER BY id LIMIT ? OFFSET ?", (limit, offset))]


def get_offer(offer_id):
    with _tx(write=False) as con:
        row = con.execute("SELECT kind, scope, spec FROM shares WHERE id=? AND "
                          "status='pending'", (offer_id,)).fetchone()
    if row is None:
        raise RuleError("no such offer")
    return {**dict(row), "spec": jl(row["spec"])}


def close_offer(offer_id, status):
    with _tx() as con:
        if not con.execute("UPDATE shares SET status=?, decided=? WHERE id=? AND "
                           "status='pending'", (status, time.time(), offer_id)).rowcount:
            raise RuleError("no such offer")


# --------------------------------------------------------------------------- #
# feedback from real runs
# --------------------------------------------------------------------------- #
def record_run(source, applied, unknown, new_issues, *, owner=SHARED, rows_before=None,
               rows_after=None, values_changed=None, dataset_id=None, seconds=None,
               cached=False):
    """One cleaning run: its numbers, and which rule changed how many cells.
    System context: a shared rule's counters are updated by anyone's run."""
    ids = sorted({a["rule_id"] for a in applied if a["rule_id"]})
    now = time.time()
    with _tx() as con:
        con.executemany("UPDATE rules SET successes=successes+1, last_used=? WHERE id=?",
                        [(now, i) for i in ids])
        run_id = con.execute(
            "INSERT INTO runs(owner, created, source, rows_before, rows_after,"
            " values_changed, rules_applied, cells_changed, unknown_issues, new_issues,"
            " dataset_id, seconds, cached) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) RETURNING id",
            (owner, now, source, rows_before, rows_after, values_changed,
             len(applied), sum(a["cells"] for a in applied), unknown, new_issues,
             dataset_id, seconds, int(bool(cached)))).fetchone()["id"]
        con.executemany(
            "INSERT INTO rule_executions(run_id, rule_id, version, column_name, cells, created)"
            " VALUES (?,?,?,?,?,?)",
            [(run_id, a["rule_id"], a.get("version"), a.get("column"), a["cells"], now)
             for a in applied if a["rule_id"]])
        if run_id % 200 == 0:        # each account keeps its latest runs
            con.execute(
                "DELETE FROM runs WHERE id IN (SELECT id FROM (SELECT id, ROW_NUMBER() "
                "OVER (PARTITION BY owner ORDER BY id DESC) AS n FROM runs) WHERE n>?)",
                (_KEEP_RUNS,))
        if applied:
            _log(con, owner, "run", source=source, applied=applied)


def record_failure(rule_ids, reason):
    """A run broke with these rules; suspend any that fall below 50%."""
    suspended = []
    with _tx() as con:
        for rid in sorted(set(rule_ids)):
            con.execute("UPDATE rules SET failures=failures+1 WHERE id=?", (rid,))
            row = con.execute(
                "SELECT r.*, v.confidence FROM rules r JOIN versions v ON v.rule_id=r.id "
                "AND v.version=r.active_version WHERE r.id=?", (rid,)).fetchone()
            if row is None:
                continue
            _log(con, row["owner"], "failure", rid, reason=reason)
            if row["failures"] >= 2 and _confidence(row["confidence"], row) < 0.6:
                con.execute("UPDATE rules SET enabled=0, quarantined=1 WHERE id=?", (rid,))
                _log(con, row["owner"], "suspended", rid, reason="repeated failures")
                suspended.append(rid)
    return suspended


def record_correction(column_scopes, values, owner=SHARED):
    """The owner overruled a mapping of theirs: lower that rule's confidence."""
    with _tx(owner=owner) as con:
        for r in con.execute(
                "SELECT r.id, v.spec FROM rules r JOIN versions v ON v.rule_id=r.id AND "
                "v.version=r.active_version WHERE r.owner=? AND r.kind IN ('category',"
                "'number_words','date_months') AND r.scope IN (%s)"
                % ",".join("?" * len(column_scopes)),
                [owner, *column_scopes]).fetchall():
            if set(jl(r["spec"])["map"]) & set(values):
                con.execute("UPDATE rules SET corrections=corrections+1 WHERE id=?",
                            (r["id"],))
                _log(con, owner, "corrected", r["id"], values=list(values)[:50])
