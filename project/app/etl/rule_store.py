"""Persistent, versioned rule library (SQLite, standard library only).

Every rule, decision, question and run belongs to one *owner*: an account's
private folder id, or ``SHARED`` for the library everyone uses.  Cleaning applies
the owner's rules plus the shared ones, so nobody's data is ever changed by
another person's learning.  A private rule reaches the shared library only when
its owner offers it and the administrator approves it; only generic kinds can be
offered, and the offer carries no owner, file name or row counts.

Every version is kept, so any change can be rolled back.  A pending version
holds only the *additions* it proposes; approving it merges them into the active
map as a new version.  ``decisions`` remembers every value already judged
(mapped / kept / rejected / pending) - that is what stops the AI being asked the
same question twice.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from app.config import MAX_OPEN_ISSUES
from app.etl.rules import RuleError, validate_spec
from app.sqlite import transaction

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
    UNIQUE (owner, kind, scope));
CREATE TABLE IF NOT EXISTS versions (
    rule_id INTEGER NOT NULL REFERENCES rules(id), version INTEGER NOT NULL,
    status TEXT NOT NULL, spec TEXT NOT NULL, source TEXT NOT NULL,
    confidence REAL NOT NULL, evidence TEXT NOT NULL, created REAL NOT NULL,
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
    return Path(os.environ.get("RULES_DB") or _DEFAULT_DB).resolve()


def _migrate(con):
    """Bring a database made before learning was private up to date: everything
    in it was shared, and stays shared."""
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
    con.execute("COMMIT")


def _tx(write=True):
    return transaction(db_path(), _migrate, write=write)


def _log(con, owner, action, rule_id=None, version=None, **detail):
    cur = con.execute(
        "INSERT INTO audit(owner, created, action, rule_id, version, detail) "
        "VALUES (?,?,?,?,?,?)",
        (owner, time.time(), action, rule_id, version,
         json.dumps(detail, ensure_ascii=False)))
    if cur.lastrowid % 500 == 0:
        con.execute("DELETE FROM audit WHERE id<=?", (cur.lastrowid - 4 * _KEEP_RUNS,))


def log(owner, action, **detail):
    with _tx() as con:
        _log(con, owner, action, **detail)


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
    return [spec["affix"]] if kind == "number_affix" else list(spec["map"])


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def active_rules(owner=SHARED):
    """The rules for one owner's data: their own first, then the shared ones."""
    with _tx(write=False) as con:
        rows = con.execute(
            "SELECT r.*, v.version, v.spec, v.confidence FROM rules r JOIN versions v "
            "ON v.rule_id=r.id AND v.version=r.active_version "
            "WHERE r.enabled=1 AND r.owner IN (?,?) ORDER BY r.owner DESC, r.id",
            (SHARED, owner)).fetchall()
    own, out = {}, []
    for r in rows:
        spec, key = json.loads(r["spec"]), (r["kind"], r["scope"])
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


def _version_dict(r):
    return {"version": r["version"], "status": r["status"],
            "spec": json.loads(r["spec"]), "source": r["source"],
            "confidence": r["confidence"], "evidence": json.loads(r["evidence"]),
            "created": r["created"]}


def list_rules(owner=SHARED, limit=100, offset=0):
    """The owner's rules and the shared library."""
    with _tx(write=False) as con:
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
        out.append({
            "id": r["id"], "kind": r["kind"], "scope": r["scope"],
            "column": r["column_hint"], "enabled": bool(r["enabled"]),
            "active_version": r["active_version"],
            "confidence": _confidence(act["confidence"], r) if act else None,
            "successes": r["successes"], "failures": r["failures"],
            "corrections": r["corrections"],
            "shared": r["owner"] == SHARED,
            "offer": offered.get((r["id"], r["active_version"])),
            "can_offer": bool(act) and r["owner"] != SHARED
            and _shareable(r["kind"], r["scope"]),
            "versions": [_version_dict(v) for v in vs],
        })
    return out


def _owned(con, rule_id, owners):
    """The rule, if it belongs to one of ``owners`` (None = any)."""
    rule = con.execute("SELECT * FROM rules WHERE id=?", (rule_id,)).fetchone()
    if rule is None or (owners is not None and rule["owner"] not in owners):
        raise RuleError("no such rule")
    return rule


def get_rule(rule_id, owners=None):
    with _tx(write=False) as con:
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
    with _tx(write=False) as con:
        def one(sql, *a):
            return con.execute(sql, a).fetchone()[0]
        both = (SHARED, owner)
        return {
            "active_rules": one("SELECT COUNT(*) FROM rules WHERE enabled=1 "
                                "AND active_version IS NOT NULL AND owner IN (?,?)", *both),
            "pending": one("SELECT COUNT(*) FROM versions v JOIN rules r ON r.id=v.rule_id "
                           "WHERE v.status='pending' AND r.owner IN (?,?)", *both),
            "open_issues": one("SELECT COUNT(*) FROM issues WHERE status IN "
                               "('open','analyzing') AND owner=?", owner),
            "failed_issues": one("SELECT COUNT(*) FROM issues WHERE status='failed' "
                                 "AND owner=?", owner),
            "ai_calls": one("SELECT COUNT(*) FROM audit WHERE action='ai_call' "
                            "AND owner=?", owner),
            "runs": history(owner, recent, con=con),
        }


def history(owner, limit=50, offset=0, con=None):
    """One account's cleaning runs, newest first."""
    if con is None:
        with _tx(write=False) as con:
            return history(owner, limit, offset, con)
    return [{k: r[k] for k in r.keys() if k != "owner"} for r in con.execute(
        "SELECT * FROM runs WHERE owner=? ORDER BY id DESC LIMIT ? OFFSET ?",
        (owner, limit, offset))]


def audit_log(owner=SHARED, limit=100, offset=0):
    with _tx(write=False) as con:
        return [{**{k: r[k] for k in r.keys() if k != "owner"},
                 "detail": json.loads(r["detail"])} for r in con.execute(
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
    with _tx() as con:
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
                "INSERT OR IGNORE INTO issues(owner, kind, scope, fingerprint, payload,"
                " status, updated) VALUES (?,?,?,?,?, 'open', ?)",
                (owner, kind, scope, fingerprint,
                 json.dumps({**issue, "values": values}, ensure_ascii=False), time.time()))
            queued += cur.rowcount
    return queued


def claim_issue(owner=None):
    """Atomically take one open (or abandoned) issue - of ``owner`` if given,
    else of whoever has waited longest since their last turn."""
    now = time.time()
    with _tx() as con:
        row = con.execute(
            "SELECT i.* FROM issues i LEFT JOIN served s ON s.owner=i.owner "
            "WHERE (i.status='open' OR (i.status='analyzing' AND i.updated < ?)) "
            "AND (? IS NULL OR i.owner=?) ORDER BY COALESCE(s.at, 0), i.id LIMIT 1",
            (now - STALE_SECONDS, owner, owner)).fetchone()
        if row is None:
            return None
        con.execute("UPDATE issues SET status='analyzing', updated=? WHERE id=?",
                    (now, row["id"]))
        con.execute("INSERT OR REPLACE INTO served VALUES (?,?)", (row["owner"], now))
        issue = json.loads(row["payload"])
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
    with _tx() as con:
        _decide(con, owner, kind, scope, values, decision)


def reconsider(owner=SHARED):
    """Forget the owner's "leave it alone" verdicts and failed issues, so the next
    file that shows them asks again (e.g. after switching to a better model)."""
    with _tx() as con:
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
    return json.loads(row["answer"]) if row else None


def cache_answer(question, answer):
    with _tx() as con:
        con.execute("INSERT OR REPLACE INTO answers VALUES (?,?,?)",
                    (question, json.dumps(answer, ensure_ascii=False), time.time()))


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
    _decide(con, rule["owner"], rule["kind"], rule["scope"],
            _keys(rule["kind"], spec), "mapped")
    return version


def register(kind, scope, column, spec, *, source, confidence, evidence,
             auto_approve, owner=SHARED):
    """Store a validated candidate as active or pending; returns (id, status).

    One rule per (owner, kind, scope), so duplicates are impossible by
    construction.
    """
    spec = validate_spec(kind, spec)
    with _tx() as con:
        con.execute("INSERT OR IGNORE INTO rules(owner, kind, scope, column_hint, created) "
                    "VALUES (?,?,?,?,?)", (owner, kind, scope, column, time.time()))
        rule = con.execute("SELECT * FROM rules WHERE owner=? AND kind=? AND scope=?",
                           (owner, kind, scope)).fetchone()
        if auto_approve:
            version = _activate(con, rule, spec, source, confidence, evidence)
            _log(con, owner, "auto_approved" if source == "ai" else "approved",
                 rule["id"], version, source=source, spec=spec)
            return rule["id"], "active"
        version = _next_version(con, rule["id"])
        con.execute("INSERT INTO versions VALUES (?,?,?,?,?,?,?,?)",
                    (rule["id"], version, "pending",
                     json.dumps(spec, ensure_ascii=False), source, confidence,
                     json.dumps(evidence, ensure_ascii=False), time.time()))
        _decide(con, owner, kind, scope, _keys(kind, spec), "pending")
        _log(con, owner, "proposed", rule["id"], version, source=source, spec=spec)
        return rule["id"], "pending"


def _pending(con, rule_id, version, owners):
    rule = _owned(con, rule_id, owners)
    row = con.execute("SELECT * FROM versions WHERE rule_id=? AND version=? AND "
                      "status='pending'", (rule_id, version)).fetchone()
    if row is None:
        raise RuleError("no such pending version")
    return rule, row


def approve(rule_id, version, spec, *, rejected=(), corrected=0, owners=None):
    """Approve a pending version as ``spec`` (possibly edited by the reviewer)."""
    with _tx() as con:
        rule, row = _pending(con, rule_id, version, owners)
        con.execute("UPDATE versions SET status='superseded' WHERE rule_id=? AND "
                    "version=?", (rule_id, version))
        new = _activate(con, rule, spec, row["source"] + "+reviewed", 0.95,
                        {**{k: v for k, v in json.loads(row["evidence"]).items()
                            if k != "delta"}, "reviewed": True,
                         "entries_corrected_by_reviewer": corrected})
        _decide(con, rule["owner"], rule["kind"], rule["scope"], rejected, "rejected")
        _log(con, rule["owner"], "approved", rule_id, new, from_version=version, spec=spec,
             rejected=list(rejected), corrected=corrected)
        return new


def reject(rule_id, version, owners=None):
    with _tx() as con:
        rule, row = _pending(con, rule_id, version, owners)
        con.execute("UPDATE versions SET status='rejected' WHERE rule_id=? AND "
                    "version=?", (rule_id, version))
        _decide(con, rule["owner"], rule["kind"], rule["scope"],
                _keys(rule["kind"], json.loads(row["spec"])), "rejected")
        _log(con, rule["owner"], "rejected", rule_id, version)


def rollback(rule_id, version, owners=None):
    """Make an earlier version active again (as a new version, so history is
    never rewritten)."""
    with _tx() as con:
        rule = _owned(con, rule_id, owners)
        row = con.execute(
            "SELECT * FROM versions WHERE rule_id=? AND version=? AND status IN "
            "('active','superseded') AND json_extract(evidence,'$.delta') IS NULL",
            (rule_id, version)).fetchone()
        if row is None or version == rule["active_version"]:
            raise RuleError("that version cannot be rolled back to")
        new = _next_version(con, rule_id)
        con.execute("UPDATE versions SET status='superseded' WHERE rule_id=? AND "
                    "status='active'", (rule_id,))
        con.execute("INSERT INTO versions VALUES (?,?,'active',?,?,?,?,?)",
                    (rule_id, new, row["spec"], f"rollback to v{version}",
                     row["confidence"], row["evidence"], time.time()))
        con.execute("UPDATE rules SET active_version=?, enabled=1 WHERE id=?",
                    (new, rule_id))
        _log(con, rule["owner"], "rolled_back", rule_id, new, to_version=version)
        return new


def set_enabled(rule_id, enabled, reason="user", owners=None):
    with _tx() as con:
        rule = _owned(con, rule_id, owners)
        con.execute("UPDATE rules SET enabled=? WHERE id=?", (int(enabled), rule_id))
        _log(con, rule["owner"], "enabled" if enabled else "disabled", rule_id,
             reason=reason)


# --------------------------------------------------------------------------- #
# sharing: private rule -> (owner offers) -> (administrator approves) -> library
# --------------------------------------------------------------------------- #
def _shareable(kind, scope):
    return kind in SHAREABLE and not scope.startswith("col:")


def offer(rule_id, owner):
    """Offer the active version of a private, generic rule to everyone."""
    with _tx() as con:
        rule = _owned(con, rule_id, (owner,))
        if rule["owner"] == SHARED or rule["active_version"] is None:
            raise RuleError("only an active private rule can be offered")
        if not _shareable(rule["kind"], rule["scope"]):
            raise RuleError("this rule is about your own columns, so it stays private")
        spec = con.execute("SELECT spec FROM versions WHERE rule_id=? AND version=?",
                           (rule_id, rule["active_version"])).fetchone()["spec"]
        con.execute("INSERT OR IGNORE INTO shares(rule_id, version, kind, scope, spec, created)"
                    " VALUES (?,?,?,?,?,?)", (rule_id, rule["active_version"], rule["kind"],
                                              rule["scope"], spec, time.time()))
        _log(con, owner, "offered", rule_id, rule["active_version"])


def list_offers(limit=50, offset=0):
    """Open offers, without anything that says whose they are."""
    with _tx(write=False) as con:
        return [{"id": r["id"], "kind": r["kind"], "scope": r["scope"],
                 "spec": json.loads(r["spec"]), "created": r["created"]}
                for r in con.execute("SELECT * FROM shares WHERE status='pending' "
                                     "ORDER BY id LIMIT ? OFFSET ?", (limit, offset))]


def get_offer(offer_id):
    with _tx(write=False) as con:
        row = con.execute("SELECT kind, scope, spec FROM shares WHERE id=? AND "
                          "status='pending'", (offer_id,)).fetchone()
    if row is None:
        raise RuleError("no such offer")
    return {**dict(row), "spec": json.loads(row["spec"])}


def close_offer(offer_id, status):
    with _tx() as con:
        if not con.execute("UPDATE shares SET status=?, decided=? WHERE id=? AND "
                           "status='pending'", (status, time.time(), offer_id)).rowcount:
            raise RuleError("no such offer")


# --------------------------------------------------------------------------- #
# feedback from real runs
# --------------------------------------------------------------------------- #
def record_run(source, applied, unknown, new_issues, *, owner=SHARED, rows_before=None,
               rows_after=None, values_changed=None):
    ids = sorted({a["rule_id"] for a in applied if a["rule_id"]})
    with _tx() as con:
        con.executemany("UPDATE rules SET successes=successes+1 WHERE id=?",
                        [(i,) for i in ids])
        cur = con.execute(
            "INSERT INTO runs(owner, created, source, rows_before, rows_after,"
            " values_changed, rules_applied, cells_changed, unknown_issues, new_issues)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (owner, time.time(), source, rows_before, rows_after, values_changed,
             len(applied), sum(a["cells"] for a in applied), unknown, new_issues))
        if cur.lastrowid % 200 == 0:        # each account keeps its latest runs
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
                con.execute("UPDATE rules SET enabled=0 WHERE id=?", (rid,))
                _log(con, row["owner"], "suspended", rid, reason="repeated failures")
                suspended.append(rid)
    return suspended


def record_correction(column_scopes, values, owner=SHARED):
    """The owner overruled a mapping of theirs: lower that rule's confidence."""
    with _tx() as con:
        for r in con.execute(
                "SELECT r.id, v.spec FROM rules r JOIN versions v ON v.rule_id=r.id AND "
                "v.version=r.active_version WHERE r.owner=? AND r.kind IN ('category',"
                "'number_words','date_months') AND r.scope IN (%s)"
                % ",".join("?" * len(column_scopes)),
                [owner, *column_scopes]).fetchall():
            if set(json.loads(r["spec"])["map"]) & set(values):
                con.execute("UPDATE rules SET corrections=corrections+1 WHERE id=?",
                            (r["id"],))
                _log(con, owner, "corrected", r["id"], values=list(values)[:50])
