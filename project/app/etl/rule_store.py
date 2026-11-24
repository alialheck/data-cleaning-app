"""Persistent, versioned rule library (SQLite, standard library only).

Every version is kept, so any change can be rolled back.  A pending version
holds only the *additions* it proposes; approving it merges them into the active
map as a new version.  ``decisions`` remembers every value already judged
(mapped / kept / rejected / pending) - that is what stops the AI being asked the
same question twice.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from app.etl.rules import RuleError, validate_spec

_DEFAULT_DB = Path(__file__).resolve().parents[3] / "data" / "rules" / "rules.db"
STALE_SECONDS = 900          # an analysis older than this was interrupted
MAX_ATTEMPTS = 3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rules (
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, scope TEXT NOT NULL,
    column_hint TEXT, active_version INTEGER, enabled INTEGER NOT NULL DEFAULT 1,
    successes INTEGER NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0,
    corrections INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL,
    UNIQUE (kind, scope));
CREATE TABLE IF NOT EXISTS versions (
    rule_id INTEGER NOT NULL REFERENCES rules(id), version INTEGER NOT NULL,
    status TEXT NOT NULL, spec TEXT NOT NULL, source TEXT NOT NULL,
    confidence REAL NOT NULL, evidence TEXT NOT NULL, created REAL NOT NULL,
    PRIMARY KEY (rule_id, version));
CREATE TABLE IF NOT EXISTS decisions (
    kind TEXT NOT NULL, scope TEXT NOT NULL, value TEXT NOT NULL,
    decision TEXT NOT NULL, updated REAL NOT NULL,
    PRIMARY KEY (kind, scope, value));
CREATE TABLE IF NOT EXISTS issues (
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, scope TEXT NOT NULL,
    fingerprint TEXT NOT NULL UNIQUE, payload TEXT NOT NULL, status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0, error TEXT, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS issues_status ON issues(status);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, created REAL NOT NULL, source TEXT, rules_applied INTEGER,
    cells_changed INTEGER, unknown_issues INTEGER, new_issues INTEGER);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY, created REAL NOT NULL, action TEXT NOT NULL,
    rule_id INTEGER, version INTEGER, detail TEXT);
"""
_ready = set()


def db_path():
    return Path(os.environ.get("RULES_DB") or _DEFAULT_DB).resolve()


@contextmanager
def _tx(write=True):
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=15, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        if path not in _ready:
            con.executescript(_SCHEMA)
            _ready.add(path)
        con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield con
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def _log(con, action, rule_id=None, version=None, **detail):
    con.execute("INSERT INTO audit(created, action, rule_id, version, detail) "
                "VALUES (?,?,?,?,?)",
                (time.time(), action, rule_id, version,
                 json.dumps(detail, ensure_ascii=False)))


def log(action, **detail):
    with _tx() as con:
        _log(con, action, **detail)


def _confidence(base, row):
    """Prior from validation, updated by real use; mistakes weigh double."""
    good, bad = row["successes"], row["failures"] + row["corrections"]
    return round((base * 5 + good) / (5 + good + 2 * bad), 3)


def _decide(con, kind, scope, values, decision):
    con.executemany(
        "INSERT INTO decisions VALUES (?,?,?,?,?) ON CONFLICT(kind, scope, value) "
        "DO UPDATE SET decision=excluded.decision, updated=excluded.updated",
        [(kind, scope, v, decision, time.time()) for v in values])


def _keys(kind, spec):
    return [spec["affix"]] if kind == "number_affix" else list(spec["map"])


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def active_rules():
    with _tx(write=False) as con:
        rows = con.execute(
            "SELECT r.*, v.version, v.spec, v.confidence FROM rules r JOIN versions v "
            "ON v.rule_id=r.id AND v.version=r.active_version WHERE r.enabled=1"
        ).fetchall()
    return [{"id": r["id"], "version": r["version"], "kind": r["kind"],
             "scope": r["scope"], "spec": json.loads(r["spec"]),
             "confidence": _confidence(r["confidence"], r)} for r in rows]


def _version_dict(r):
    return {"version": r["version"], "status": r["status"],
            "spec": json.loads(r["spec"]), "source": r["source"],
            "confidence": r["confidence"], "evidence": json.loads(r["evidence"]),
            "created": r["created"]}


def list_rules(limit=100, offset=0):
    with _tx(write=False) as con:
        rows = con.execute("SELECT * FROM rules ORDER BY id DESC LIMIT ? OFFSET ?",
                           (limit, offset)).fetchall()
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
        out.append({
            "id": r["id"], "kind": r["kind"], "scope": r["scope"],
            "column": r["column_hint"], "enabled": bool(r["enabled"]),
            "active_version": r["active_version"],
            "confidence": _confidence(act["confidence"], r) if act else None,
            "successes": r["successes"], "failures": r["failures"],
            "corrections": r["corrections"],
            "versions": [_version_dict(v) for v in vs],
        })
    return out


def get_rule(rule_id):
    with _tx(write=False) as con:
        r = con.execute("SELECT * FROM rules WHERE id=?", (rule_id,)).fetchone()
        if r is None:
            return None
        vs = con.execute("SELECT * FROM versions WHERE rule_id=? ORDER BY version DESC",
                         (rule_id,)).fetchall()
    return {"id": r["id"], "kind": r["kind"], "scope": r["scope"],
            "column": r["column_hint"], "enabled": bool(r["enabled"]),
            "active_version": r["active_version"],
            "versions": [_version_dict(v) for v in vs]}


def stats(recent=20):
    with _tx(write=False) as con:
        def one(sql, *a):
            return con.execute(sql, a).fetchone()[0]
        return {
            "active_rules": one("SELECT COUNT(*) FROM rules WHERE enabled=1 "
                                "AND active_version IS NOT NULL"),
            "pending": one("SELECT COUNT(*) FROM versions WHERE status='pending'"),
            "open_issues": one("SELECT COUNT(*) FROM issues WHERE status IN "
                               "('open','analyzing')"),
            "failed_issues": one("SELECT COUNT(*) FROM issues WHERE status='failed'"),
            "ai_calls": one("SELECT COUNT(*) FROM audit WHERE action='ai_call'"),
            "runs": [dict(r) for r in con.execute(
                "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (recent,))],
        }


def audit_log(limit=100, offset=0):
    with _tx(write=False) as con:
        return [{**dict(r), "detail": json.loads(r["detail"])} for r in con.execute(
            "SELECT * FROM audit ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset))]


# --------------------------------------------------------------------------- #
# issues
# --------------------------------------------------------------------------- #
def submit_issues(issues):
    """Queue only what nobody has judged yet; returns how many were queued."""
    queued = 0
    with _tx() as con:
        for issue in issues:
            kind, scope = issue["kind"], issue["scope"]
            known = {r["value"] for r in con.execute(
                "SELECT value FROM decisions WHERE kind=? AND scope=?", (kind, scope))}
            values = [v for v in issue["values"] if v["value"] not in known]
            if not values:
                continue
            fingerprint = json.dumps(
                [kind, scope, sorted(v["value"] for v in values)], ensure_ascii=False)
            cur = con.execute(
                "INSERT OR IGNORE INTO issues(kind, scope, fingerprint, payload, status,"
                " updated) VALUES (?,?,?,?, 'open', ?)",
                (kind, scope, fingerprint,
                 json.dumps({**issue, "values": values}, ensure_ascii=False), time.time()))
            queued += cur.rowcount
    return queued


def claim_issue():
    """Atomically take one open (or abandoned) issue."""
    now = time.time()
    with _tx() as con:
        row = con.execute(
            "SELECT * FROM issues WHERE status='open' OR "
            "(status='analyzing' AND updated < ?) ORDER BY id LIMIT 1",
            (now - STALE_SECONDS,)).fetchone()
        if row is None:
            return None
        con.execute("UPDATE issues SET status='analyzing', updated=? WHERE id=?",
                    (now, row["id"]))
        issue = json.loads(row["payload"])
        known = {r["value"] for r in con.execute(
            "SELECT value FROM decisions WHERE kind=? AND scope=?",
            (issue["kind"], issue["scope"]))}
    issue["values"] = [v for v in issue["values"] if v["value"] not in known]
    issue["id"] = row["id"]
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


def decide(kind, scope, values, decision):
    with _tx() as con:
        _decide(con, kind, scope, values, decision)


def reconsider():
    """Forget "leave it alone" verdicts and failed issues, so the next file that
    shows them asks again (e.g. after switching to a better model)."""
    with _tx() as con:
        n = con.execute("DELETE FROM decisions WHERE decision='kept'").rowcount
        con.execute("DELETE FROM issues WHERE status='failed'")
        _log(con, "reconsider", cleared=n)
        return n


# --------------------------------------------------------------------------- #
# writing rules
# --------------------------------------------------------------------------- #
def _next_version(con, rule_id):
    return con.execute("SELECT COALESCE(MAX(version),0)+1 FROM versions WHERE rule_id=?",
                       (rule_id,)).fetchone()[0]


def _activate(con, rule, spec, source, confidence, evidence):
    """Merge ``spec`` into the active version and make the result active."""
    merged = spec
    if rule["active_version"] is not None and rule["kind"] != "number_affix":
        old = con.execute("SELECT spec FROM versions WHERE rule_id=? AND version=?",
                          (rule["id"], rule["active_version"])).fetchone()
        merged = {"map": {**json.loads(old["spec"])["map"], **spec["map"]}}
    merged = validate_spec(rule["kind"], merged)
    version = _next_version(con, rule["id"])
    con.execute("UPDATE versions SET status='superseded' WHERE rule_id=? AND "
                "status='active'", (rule["id"],))
    con.execute("INSERT INTO versions VALUES (?,?,?,?,?,?,?,?)",
                (rule["id"], version, "active",
                 json.dumps(merged, ensure_ascii=False), source, confidence,
                 json.dumps(evidence, ensure_ascii=False), time.time()))
    con.execute("UPDATE rules SET active_version=?, enabled=1 WHERE id=?",
                (version, rule["id"]))
    _decide(con, rule["kind"], rule["scope"], _keys(rule["kind"], spec), "mapped")
    return version


def register(kind, scope, column, spec, *, source, confidence, evidence,
             auto_approve):
    """Store a validated candidate as active or pending; returns (id, status).

    One rule per (kind, scope), so duplicates are impossible by construction.
    """
    spec = validate_spec(kind, spec)
    with _tx() as con:
        con.execute("INSERT OR IGNORE INTO rules(kind, scope, column_hint, created) "
                    "VALUES (?,?,?,?)", (kind, scope, column, time.time()))
        rule = con.execute("SELECT * FROM rules WHERE kind=? AND scope=?",
                           (kind, scope)).fetchone()
        if auto_approve:
            version = _activate(con, rule, spec, source, confidence, evidence)
            _log(con, "auto_approved" if source == "ai" else "approved",
                 rule["id"], version, source=source, spec=spec)
            return rule["id"], "active"
        version = _next_version(con, rule["id"])
        con.execute("INSERT INTO versions VALUES (?,?,?,?,?,?,?,?)",
                    (rule["id"], version, "pending",
                     json.dumps(spec, ensure_ascii=False), source, confidence,
                     json.dumps(evidence, ensure_ascii=False), time.time()))
        _decide(con, kind, scope, _keys(kind, spec), "pending")
        _log(con, "proposed", rule["id"], version, source=source, spec=spec)
        return rule["id"], "pending"


def _pending(con, rule_id, version):
    rule = con.execute("SELECT * FROM rules WHERE id=?", (rule_id,)).fetchone()
    row = con.execute("SELECT * FROM versions WHERE rule_id=? AND version=? AND "
                      "status='pending'", (rule_id, version)).fetchone()
    if rule is None or row is None:
        raise RuleError("no such pending version")
    return rule, row


def approve(rule_id, version, spec, *, rejected=(), corrected=0):
    """Approve a pending version as ``spec`` (possibly edited by the reviewer)."""
    with _tx() as con:
        rule, row = _pending(con, rule_id, version)
        con.execute("UPDATE versions SET status='superseded' WHERE rule_id=? AND "
                    "version=?", (rule_id, version))
        new = _activate(con, rule, spec, row["source"] + "+reviewed", 0.95,
                        {**{k: v for k, v in json.loads(row["evidence"]).items()
                            if k != "delta"}, "reviewed": True,
                         "entries_corrected_by_reviewer": corrected})
        _decide(con, rule["kind"], rule["scope"], rejected, "rejected")
        _log(con, "approved", rule_id, new, from_version=version, spec=spec,
             rejected=list(rejected), corrected=corrected)
        return new


def reject(rule_id, version):
    with _tx() as con:
        rule, row = _pending(con, rule_id, version)
        con.execute("UPDATE versions SET status='rejected' WHERE rule_id=? AND "
                    "version=?", (rule_id, version))
        _decide(con, rule["kind"], rule["scope"],
                _keys(rule["kind"], json.loads(row["spec"])), "rejected")
        _log(con, "rejected", rule_id, version)


def rollback(rule_id, version):
    """Make an earlier version active again (as a new version, so history is
    never rewritten)."""
    with _tx() as con:
        rule = con.execute("SELECT * FROM rules WHERE id=?", (rule_id,)).fetchone()
        row = con.execute(
            "SELECT * FROM versions WHERE rule_id=? AND version=? AND status IN "
            "('active','superseded') AND json_extract(evidence,'$.delta') IS NULL",
            (rule_id, version)).fetchone()
        if rule is None or row is None or version == rule["active_version"]:
            raise RuleError("that version cannot be rolled back to")
        new = _next_version(con, rule_id)
        con.execute("UPDATE versions SET status='superseded' WHERE rule_id=? AND "
                    "status='active'", (rule_id,))
        con.execute("INSERT INTO versions VALUES (?,?,'active',?,?,?,?,?)",
                    (rule_id, new, row["spec"], f"rollback to v{version}",
                     row["confidence"], row["evidence"], time.time()))
        con.execute("UPDATE rules SET active_version=?, enabled=1 WHERE id=?",
                    (new, rule_id))
        _log(con, "rolled_back", rule_id, new, to_version=version)
        return new


def set_enabled(rule_id, enabled, reason="user"):
    with _tx() as con:
        if not con.execute("UPDATE rules SET enabled=? WHERE id=?",
                           (int(enabled), rule_id)).rowcount:
            raise RuleError("no such rule")
        _log(con, "enabled" if enabled else "disabled", rule_id, reason=reason)


# --------------------------------------------------------------------------- #
# feedback from real runs
# --------------------------------------------------------------------------- #
def record_run(source, applied, unknown, new_issues):
    ids = sorted({a["rule_id"] for a in applied if a["rule_id"]})
    with _tx() as con:
        con.executemany("UPDATE rules SET successes=successes+1 WHERE id=?",
                        [(i,) for i in ids])
        con.execute("INSERT INTO runs(created, source, rules_applied, cells_changed,"
                    " unknown_issues, new_issues) VALUES (?,?,?,?,?,?)",
                    (time.time(), source, len(applied),
                     sum(a["cells"] for a in applied), unknown, new_issues))
        if applied:
            _log(con, "run", source=source, applied=applied)


def record_failure(rule_ids, reason):
    """A run broke with these rules; suspend any that fall below 50%."""
    suspended = []
    with _tx() as con:
        for rid in sorted(set(rule_ids)):
            con.execute("UPDATE rules SET failures=failures+1 WHERE id=?", (rid,))
            row = con.execute(
                "SELECT r.*, v.confidence FROM rules r JOIN versions v ON v.rule_id=r.id "
                "AND v.version=r.active_version WHERE r.id=?", (rid,)).fetchone()
            _log(con, "failure", rid, reason=reason)
            if row and row["failures"] >= 2 and _confidence(row["confidence"], row) < 0.6:
                con.execute("UPDATE rules SET enabled=0 WHERE id=?", (rid,))
                _log(con, "suspended", rid, reason="repeated failures")
                suspended.append(rid)
    return suspended


def record_correction(column_scopes, values):
    """Users overruled a learned mapping: lower the confidence of its rule."""
    with _tx() as con:
        for r in con.execute(
                "SELECT r.id, v.spec FROM rules r JOIN versions v ON v.rule_id=r.id AND "
                "v.version=r.active_version WHERE r.kind IN ('category','number_words',"
                "'date_months') AND r.scope IN (%s)" % ",".join("?" * len(column_scopes)),
                list(column_scopes)).fetchall():
            if set(json.loads(r["spec"])["map"]) & set(values):
                con.execute("UPDATE rules SET corrections=corrections+1 WHERE id=?",
                            (r["id"],))
                _log(con, "corrected", r["id"], values=list(values)[:50])
