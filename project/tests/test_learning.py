"""Learned rules: detection, approval, versions, persistence, ownership.

A scripted stand-in for the model keeps results deterministic; ``-m live`` runs
against the real local Ollama model.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading

import polars as pl
import pytest
from conftest import PROJECT, TMP, Person, new_library, sqlite_only

from app import pipeline
from app.config import OUTPUT_DIR, UPLOAD_DIR
from app.etl import ai_verify, learning
from app.etl import rule_store as store
from app.etl import rules as R
from app.etl.clean import PipelineError, clean_dataset

ANSWERS = {"kg": "unit", "كغ": "unit", "Block": "code", "twenty": "20",
           "خمسة وعشرون": "25", "آذار": "March", "شباط": "February",
           "جوان": "August", "شمالي": "North", "جنوبي": "South"}


class FakeClient:
    model, last_seconds = "fake", 0.0

    def __init__(self, answers=None, flaky=False):
        self.answers, self.flaky = answers or ANSWERS, flaky
        self.calls, self.seen = 0, []

    def map_values(self, system, prompt, values, allowed=None, *, seed=1):
        self.calls += 1
        self.seen += values
        if self.flaky and seed == 2:
            return {v: "unknown" for v in values}
        return {v: self.answers.get(v, "unknown") for v in values}


@pytest.fixture(autouse=True)
def inline(monkeypatch):
    monkeypatch.setenv("AI_LEARNING", "inline")
    real = learning.OllamaClient
    yield
    learning.OllamaClient = real


def fresh(**kw):
    """A new stand-in model (the rule library is already new for every test)."""
    client = FakeClient(**kw)
    learning.OllamaClient = lambda: client
    return client


def run(df, name="f.csv", **options):
    path = UPLOAD_DIR / name
    df.write_csv(path)
    raw = path.read_bytes()
    res = pipeline.clean_file_to_outputs(path, options)
    assert path.read_bytes() == raw, "the original file was modified"
    return pl.read_csv(OUTPUT_DIR / res["filename"]), res


def weights(unit="kg", n=30):
    return pl.DataFrame({"weight": [f"{i + 1} {unit}" for i in range(n)],
                         "tag": [f"x-{i}" for i in range(n)]})


def two_scripts():
    return pl.DataFrame({"zone_x": ["North", "South", "شمالي", "جنوبي"] * 10,
                         "k": [f"x-{i}" for i in range(40)]})


def pending():
    return [(r, v) for r in store.list_rules() for v in r["versions"]
            if v["status"] == "approved"]


def raises(fn, *a, error=ValueError):
    try:
        fn(*a)
    except error:
        return True
    return False


def test_reversible_rule_auto_approved_then_reused_without_ai():
    c = fresh()
    out, res = run(weights())
    assert out["weight"].to_list() == list(range(1, 31))
    assert res["learning"]["cells_changed_by_rules"] == 30 and c.calls == 2
    out, res = run(weights(n=50), "g.csv")
    assert out["weight"].dtype == pl.Int64 and c.calls == 2, "AI was called again"
    changes = pl.read_csv(OUTPUT_DIR / res["changes_filename"])
    assert changes.filter(pl.col("step") == "learned_rules").height == 50


def test_arabic_unit():
    fresh()
    out, _ = run(weights("كغ"))
    assert out["weight"].dtype == pl.Int64


def test_mixed_units_codes_and_multipliers_are_never_stripped():
    c = fresh()
    for values in ([f"{i} kg" for i in range(1, 20)] + ["500 g"],
                   [f"{i} kg" for i in range(1, 20)] + ["15"],
                   [f"{i} ألف" for i in range(1, 20)],
                   [f"{i}M" for i in range(1, 20)],
                   [f"Block {i}" for i in range(1, 20)]):
        out, _ = run(pl.DataFrame({"amount_x": values}))
        assert out["amount_x"].dtype == pl.String, values[0]
    assert "ألف" not in c.seen and "M" not in c.seen


def test_semantic_rules_wait_for_approval_and_reviewer_can_fix_ai():
    c = fresh()
    df = pl.DataFrame({"visit_date": [f"{i % 27 + 1} {m} 2024" for i in range(10)
                                      for m in ("آذار", "شباط", "جوان")]})
    out, _ = run(df)
    assert set(out["visit_date"]) == set(df["visit_date"]) and len(pending()) == 1
    r, v = pending()[0]
    new = learning.approve(r["id"], v["version"], edits={"جوان": "June"})
    calls = c.calls
    out, _ = run(df, "again.csv")
    months = out["visit_date"].str.to_date("%Y-%m-%d").dt.month()
    assert months.unique().sort().to_list() == [2, 3, 6]
    assert c.calls == calls
    assert store.get_rule(r["id"])["active_version"] == new


def test_number_words_bilingual():
    c = fresh()
    vals = [str(i) for i in range(1, 41)] + ["twenty", "خمسة وعشرون", "banana"]
    df = pl.DataFrame({"qty": vals, "tag": [f"x-{i}" for i in range(43)]})
    run(df)
    r, v = pending()[0]
    assert v["spec"]["map"] == {"twenty": "20", "خمسة وعشرون": "25"}
    learning.approve(r["id"], v["version"])
    calls = c.calls
    out, _ = run(df)
    assert out["qty"][40] == 20 and out["qty"][41] == 25 and c.calls == calls


def test_reference_tables_used_before_ai():
    c = fresh()
    run(pl.DataFrame({"gender": ["Male", "Female", "ذكر", "أنثى"] * 10,
                      "k": [f"x-{i}" for i in range(40)]}))
    assert c.calls == 0
    r, v = pending()[0]
    assert v["source"] == "reference"
    assert v["spec"]["map"] == {"ذكر": "Male", "أنثى": "Female"}
    learning.approve(r["id"], v["version"])
    # a column consistently in Arabic is never translated
    out, _ = run(pl.DataFrame({"gender": ["ذكر", "أنثى"] * 20,
                               "k": [f"x-{i}" for i in range(40)]}))
    assert set(out["gender"]) == {"ذكر", "أنثى"}


def test_rejection_and_disagreement_are_remembered():
    c = fresh()
    run(two_scripts())
    r, v = pending()[0]
    store.reject(r["id"], v["version"])
    calls = c.calls
    run(two_scripts())
    assert c.calls == calls and not pending()
    new_library("rules_flaky")
    c = fresh(flaky=True)
    run(two_scripts())
    assert not pending()
    run(two_scripts())
    assert c.calls == 2


def test_hallucinations_and_bad_specs_rejected():
    fresh(answers={"twenty": "about 20"})
    run(pl.DataFrame({"qty": [str(i) for i in range(1, 30)] + ["twenty"]}))
    assert not pending()
    for kind, spec in (("number_affix", {"affix": "k", "side": "suffix"}),
                       ("number_affix", {"affix": "1", "side": "suffix"}),
                       ("category", {"map": {"a": "b", "b": "a"}}),
                       ("category", {"map": {"a": "b\x00"}}),
                       ("date_months", {"map": {"x": "Smarch"}}),
                       ("python", {"code": "import os"}),
                       ("category", {"map": {"a": "b"}, "code": "x"})):
        assert raises(R.validate_spec, kind, spec), (kind, spec)


def test_personal_and_id_columns_never_reach_ai():
    c = fresh()
    run(pl.DataFrame({name: ["Ali", "Sara", "علي", "سارة"] * 10 for name in
                      ("full_name", "patient_id", "phone", "الاسم", "comments")}))
    assert c.calls == 0


def test_corrections_persist_stay_in_column_and_lower_confidence():
    fresh()
    run(two_scripts())
    r, v = pending()[0]
    learning.approve(r["id"], v["version"])
    before = store.list_rules()[0]["confidence"]
    learning.add_corrections("Zone X", {"شمالي": "Far North"})
    out, _ = run(two_scripts())
    assert out.filter(pl.col("zone_x") == "Far North").height == 10
    after = next(x for x in store.list_rules() if x["id"] == r["id"])["confidence"]
    assert after < before
    out, _ = run(two_scripts().rename({"zone_x": "other_col"}))
    assert "Far North" not in set(out["other_col"]), "leaked to another column"
    assert raises(learning.add_corrections, "zone_x", {"Far North": "شمالي"})


def test_rollback_disable_and_no_duplicates():
    fresh()
    learning.add_corrections("city_x", {"Beruit": "Beirut"})
    learning.add_corrections("city_x", {"Tripli": "Tripoli"})
    assert len(store.list_rules()) == 1
    rid = store.list_rules()[0]["id"]
    df = pl.DataFrame({"city_x": ["Beruit", "Tripli", "Saida"] * 10,
                       "k": [f"x-{i}" for i in range(30)]})

    def cities(**kw):
        return set(run(df, **kw)[0]["city_x"])

    assert cities() == {"Beirut", "Tripoli", "Saida"}
    store.rollback(rid, 1)
    assert cities() == {"Beirut", "Tripli", "Saida"}
    store.set_enabled(rid, False)
    assert cities() == {"Beruit", "Tripli", "Saida"}
    store.set_enabled(rid, True)
    assert cities(learned_rules=False) == {"Beruit", "Tripli", "Saida"}
    actions = {a["action"] for a in store.audit_log()}
    assert {"approved", "rolled_back", "disabled", "run"} <= actions


def test_failing_rule_is_rolled_back_and_suspended():
    fresh()
    run(weights())
    real = pipeline.clean_dataset

    def breaks_with_rules(df, opts):
        if opts["learned_rules"] and opts.get("strict_validation", True):
            raise PipelineError("simulated self-check failure")
        return real(df, opts)

    pipeline.clean_dataset = breaks_with_rules
    try:
        for _ in range(8):
            out, _ = run(weights())
            assert out["weight"].dtype == pl.String       # cleaned without it
            if not store.active_rules():
                break
    finally:
        pipeline.clean_dataset = real
    assert not store.active_rules(), "failing rule was not suspended"


def test_ai_outage_keeps_issue_and_cleaning_works():
    fresh()

    class Down(FakeClient):
        def map_values(self, *a, **k):
            raise ai_verify.VerifierUnavailable("down")

    learning.OllamaClient = Down
    out, _ = run(weights())
    assert out.height == 30 and store.stats()["open_issues"] == 1
    learning.OllamaClient = FakeClient
    learning.process_open_issues()
    assert store.stats()["active_rules"] == 1 and store.stats()["open_issues"] == 0


@sqlite_only
def test_library_corruption_does_not_block_cleaning():
    fresh()
    bad = TMP / "corrupt.db"
    bad.write_bytes(b"not a database" * 100)
    os.environ["RULES_DB"] = str(bad)
    out, _ = run(weights())
    assert out.height == 30


@pytest.mark.slow
def test_persists_across_restart():
    fresh()
    run(weights())
    code = ("import polars as pl;from app.etl import rule_store as s;"
            "from app.etl.clean import clean_dataset as c;"
            "d=c(pl.DataFrame({'mass':[f'{i} kg' for i in range(1,30)]}),"
            "{'learned_rules':s.active_rules()})[0];assert d['mass'].dtype==pl.Int64")
    subprocess.run([sys.executable, "-c", code], cwd=PROJECT, check=True)


def test_concurrent_learning_registers_once():
    c = fresh()
    report = clean_dataset(weights(), {"detect_unknown_issues": True})[1]
    store.submit_issues(report["unknown_issues"])
    threads = [threading.Thread(target=learning.process_open_issues) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert c.calls == 2 and len(store.list_rules()) == 1


def test_local_only():
    saved = os.environ.get("OLLAMA_URL")
    for url in ("http://example.com:11434", "https://localhost", "http://8.8.8.8",
                "http://localhost.evil.com", "http://127.0.0.1@evil.com"):
        os.environ["OLLAMA_URL"] = url
        try:
            assert raises(ai_verify.OllamaClient), url
        finally:
            os.environ.pop("OLLAMA_URL")
            if saved:
                os.environ["OLLAMA_URL"] = saved
    assert raises(ai_verify.OllamaClient, "gpt-oss:120b-cloud")
    assert raises(ai_verify.build_verifier, "claude")
    for bad in ({"value_normalization": {"cache_path": "x"}}, {"ai_learning": "x"},
                {"learned_rules": [{"kind": "category"}]}):
        assert raises(pipeline._split_learning, bad), bad


def test_colliding_column_names():
    df = pl.DataFrame({"a": [1, 2], "A": [3, 4], "a_1": [5, 6], "a 1": [7, 8]})
    out = clean_dataset(df)[0]
    assert len(set(out.columns) & {"a", "a_1", "a_1_1", "a_1_2"}) == 4, out.columns


def test_http_routes():
    boss = Person()
    store.register("category", "col:z", "z", {"map": {"a": "b", "c": "d"}}, owner=boss.ws.folder,
                   source="ai", confidence=.9, evidence={}, auto_approve=False)
    body = boss.get("/api/rules").json()
    assert body["stats"]["pending"] == 1 and boss.get("/rules").status_code == 200
    base = f"/api/rules/{body['rules'][0]['id']}"
    assert boss.post(base + "/versions/9/approve", json={}).status_code == 404
    assert boss.post(base + "/versions/1/approve", json={
        "edits": {"a": "B"}, "exclude": ["c"]}).status_code == 200
    assert store.active_rules(boss.ws.folder)[0]["spec"] == {"map": {"a": "B"}}
    assert boss.post(base + "/disable", json={}).status_code == 200
    assert boss.post(base + "/explode", json={}).status_code == 404
    assert boss.post("/api/corrections", json={
        "column": "c", "corrections": {"x": "y"}}).status_code == 200
    assert boss.get("/api/rules/audit").json()["audit"]


@pytest.mark.live
def test_live_model():
    import time

    fresh()
    client = ai_verify.OllamaClient()
    learning.OllamaClient = lambda: client
    sets = {
        "unit": weights("كغ"),
        "words": pl.DataFrame({"qty": [str(i) for i in range(1, 31)]
                               + ["twenty five", "أربعون", "ثلاث عشرة"]}),
        "months": pl.DataFrame({"visit_date": [
            f"{i + 1} {m} 2024" for i in range(6)
            for m in ("آذار", "شباط", "تموز", "جوان")]}),
        "category": pl.DataFrame({"status_x": ["Open", "Closed", "مفتوح", "مغلق"] * 10,
                                  "k": [f"x-{i}" for i in range(40)]}),
        "gender": pl.DataFrame({"gender": ["Male", "Female", "ذكر", "أنثى"] * 10,
                                "k": [f"x-{i}" for i in range(40)]}),
    }
    for number in (1, 2):
        before, t = store.stats()["ai_calls"], time.perf_counter()
        for n, df in sets.items():
            run(df, f"{n}.csv")
        print(f"  LIVE round {number}: {store.stats()['ai_calls'] - before} AI calls,"
              f" {time.perf_counter() - t:.1f}s")
    for r in store.list_rules():
        v = r["versions"][0]
        print("   ", r["kind"], "active" if r["active_version"] else "pending",
              v["source"], v["confidence"], v["spec"])


# --------------------------------------------------------------------------- #
# ownership and sharing
# --------------------------------------------------------------------------- #
def two_people():
    return Person(), Person("sara"), Person("omar")


def test_learning_stays_with_the_person_whose_data_it_came_from():
    boss, sara, omar = two_people()
    data = "name,city\n" + "\n".join(f"n{i},{'Beruit' if i % 2 else 'Tyre'}" for i in range(30))
    assert sara.post("/api/corrections", json={
        "column": "city", "corrections": {"Beruit": "Beirut"}}).status_code == 200
    assert "Beirut" in sara.table("a.csv", data)["city"].to_list()
    for other in (omar, boss):
        assert "Beirut" not in other.table("a.csv", data)["city"].to_list()
        assert other.get("/api/rules").json()["rules"] == []
        assert other.get("/api/rules/audit").json()["audit"] == [] or all(
            a["action"] != "approved" for a in other.get("/api/rules/audit").json()["audit"])


def test_automatic_rules_are_private_too():
    _, sara, omar = two_people()
    c = fresh()
    csv = weights().write_csv()
    assert sara.table("w.csv", csv)["weight"][0] == "1"
    calls = c.calls
    assert omar.get("/api/rules").json()["rules"] == []
    # omar's own file raises the question again, answered from the cache
    assert omar.table("w.csv", csv)["weight"][0] == "1" and c.calls == calls
    assert len({r["id"] for p in (sara, omar) for r in p.get("/api/rules").json()["rules"]}) == 2


def test_nobody_can_touch_another_persons_rule():
    boss, sara, omar = two_people()
    sara.post("/api/corrections", json={"column": "city", "corrections": {"a": "b"}})
    rid = sara.get("/api/rules").json()["rules"][0]["id"]
    store.register("category", "col:x", "x", {"map": {"p": "q"}}, source="ai", confidence=.9,
                   evidence={}, auto_approve=False, owner=sara.ws.folder)
    pid = next(r["id"] for r in sara.get("/api/rules").json()["rules"] if r["id"] != rid)
    for other in (omar, boss):
        for path, body in ((f"/api/rules/{rid}/disable", {}), (f"/api/rules/{rid}/rollback/1", {}),
                           (f"/api/rules/{rid}/offer", {}), (f"/api/rules/{pid}/versions/1/reject", {}),
                           (f"/api/rules/{pid}/versions/1/approve", {})):
            assert other.post(path, json=body).status_code == 404, (other.name, path)
    assert store.active_rules(sara.ws.folder) and store.stats(sara.ws.folder)["pending"] == 1


def test_sharing_needs_the_owner_and_the_administrator():
    boss, sara, omar = two_people()
    fresh()
    csv = weights().write_csv()
    sara.table("w.csv", csv)
    rule = sara.get("/api/rules").json()["rules"][0]
    assert rule["can_offer"] and not rule["shared"]
    assert sara.get("/api/rules").json()["offers"] == []           # only the administrator sees offers
    assert sara.post(f"/api/rules/{rule['id']}/offer", json={}).status_code == 200
    offers = boss.get("/api/rules").json()["offers"]
    text = str(offers)
    assert len(offers) == 1 and set(offers[0]) == {"id", "kind", "scope", "spec", "created"}
    assert "sara" not in text and sara.ws.folder not in text and "w.csv" not in text
    assert store.active_rules(omar.ws.folder) == []                # offering shares nothing yet
    for p in (sara, omar):
        assert p.post(f"/api/admin/offers/{offers[0]['id']}/approve").status_code == 403
    assert boss.post(f"/api/admin/offers/{offers[0]['id']}/approve").status_code == 200
    assert boss.post(f"/api/admin/offers/{offers[0]['id']}/approve").status_code == 404
    c = fresh(answers={})
    assert omar.table("w.csv", csv)["weight"][0] == "1" and c.calls == 0
    shared = omar.get("/api/rules").json()["rules"]
    assert shared[0]["shared"] and omar.post(f"/api/rules/{shared[0]['id']}/disable", json={}).status_code == 404
    assert boss.post(f"/api/rules/{shared[0]['id']}/disable", json={}).status_code == 200
    assert store.active_rules(omar.ws.folder) == []


def test_corrections_and_column_rules_can_never_be_offered():
    _, sara, _ = two_people()
    sara.post("/api/corrections", json={"column": "city", "corrections": {"a": "b"}})
    rid = sara.get("/api/rules").json()["rules"][0]["id"]
    assert not sara.get("/api/rules").json()["rules"][0]["can_offer"]
    assert sara.post(f"/api/rules/{rid}/offer", json={}).status_code == 400
    assert store.list_offers() == []


def test_own_choice_wins_over_a_shared_rule():
    sara = Person("sara")
    kw = dict(source="ai", confidence=.9, evidence={}, auto_approve=True)
    store.register("category", "type:gender", "gender", {"map": {"ذكر": "Male", "أنثى": "Female"}}, **kw)
    store.register("category", "type:gender", "gender", {"map": {"ذكر": "M"}}, owner=sara.ws.folder, **kw)
    out = sara.table("g.csv", "gender,k\n" + "\n".join(
        f"{g},{i}" for i, g in enumerate(["M", "Female", "ذكر", "أنثى", "Male"] * 8)))
    assert set(out["gender"]) == {"M", "Female", "Male"}


@sqlite_only
def test_old_shared_database_is_migrated():
    import json
    import sqlite3
    path = store.db_path()
    path.parent.mkdir(parents=True)
    con = sqlite3.connect(path)
    con.executescript("""
      CREATE TABLE rules (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, scope TEXT NOT NULL, column_hint TEXT,
        active_version INTEGER, enabled INTEGER NOT NULL DEFAULT 1, successes INTEGER NOT NULL DEFAULT 0,
        failures INTEGER NOT NULL DEFAULT 0, corrections INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL, UNIQUE (kind, scope));
      CREATE TABLE versions (rule_id INTEGER NOT NULL REFERENCES rules(id), version INTEGER NOT NULL, status TEXT NOT NULL,
        spec TEXT NOT NULL, source TEXT NOT NULL, confidence REAL NOT NULL, evidence TEXT NOT NULL, created REAL NOT NULL,
        PRIMARY KEY (rule_id, version));
      CREATE TABLE decisions (kind TEXT NOT NULL, scope TEXT NOT NULL, value TEXT NOT NULL, decision TEXT NOT NULL,
        updated REAL NOT NULL, PRIMARY KEY (kind, scope, value));
      CREATE TABLE issues (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, scope TEXT NOT NULL, fingerprint TEXT NOT NULL UNIQUE,
        payload TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, error TEXT, updated REAL NOT NULL);
      CREATE INDEX issues_status ON issues(status);
      CREATE TABLE runs (id INTEGER PRIMARY KEY, created REAL NOT NULL, source TEXT, rules_applied INTEGER, cells_changed INTEGER,
        unknown_issues INTEGER, new_issues INTEGER);
      CREATE TABLE audit (id INTEGER PRIMARY KEY, created REAL NOT NULL, action TEXT NOT NULL, rule_id INTEGER, version INTEGER, detail TEXT);
    """)
    con.execute("INSERT INTO rules VALUES (7,'number_affix','suffix:kg','w',1,1,3,0,0,1.0)")
    con.execute("INSERT INTO versions VALUES (7,1,'active',?, 'ai',.95,'{}',1.0)", (json.dumps({"affix": "kg", "side": "suffix"}),))
    con.execute("INSERT INTO decisions VALUES ('number_affix','suffix:kg','kg','mapped',1.0)")
    con.commit()
    con.close()
    sara = Person("sara")
    assert [r["id"] for r in store.active_rules(sara.ws.folder)] == [7]
    assert sara.table("w.csv", weights().write_csv())["weight"][0] == "1"
    sara.post("/api/corrections", json={"column": "c", "corrections": {"x": "y"}})
    assert len(store.list_rules(sara.ws.folder)) == 2 and len(store.list_rules()) == 1


def test_one_person_cannot_starve_the_others():
    _, sara, omar = two_people()

    def issue(n):
        return {"kind": "number_affix", "scope": f"suffix:u{n}", "column": "c", "context": {},
                "values": [{"value": f"u{chr(97 + n)}", "rows": 5}]}
    store.submit_issues([issue(n) for n in range(10)], sara.ws.folder)
    store.submit_issues([issue(20)], omar.ws.folder)
    assert [store.claim_issue()["owner"] for _ in range(2)] == [sara.ws.folder, omar.ws.folder]


def test_open_questions_per_person_are_bounded(monkeypatch):
    monkeypatch.setattr(store, "MAX_OPEN_ISSUES", 3)
    issues = [{"kind": "number_affix", "scope": f"suffix:u{n}", "column": "c", "context": {},
               "values": [{"value": f"u{n}", "rows": 5}]} for n in range(9)]
    assert store.submit_issues(issues, "a" * 16) == 3
    assert store.submit_issues(issues, "a" * 16) == 0
    assert store.submit_issues(issues, "b" * 16) == 3


def test_concurrent_updates_keep_one_consistent_rule():
    errors = []

    def teach(i):
        try:
            store.register("correction", "col:c", "c", {"map": {f"wrong{i}": "right"}}, source="user",
                           confidence=.9, evidence={}, auto_approve=True, owner="a" * 16)
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=teach, args=(i,)) for i in range(24)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    rules = store.active_rules("a" * 16)
    assert not errors and len(rules) == 1
    assert rules[0]["spec"]["map"] == {f"wrong{i}": "right" for i in range(24)}
    versions = [v["version"] for v in store.get_rule(rules[0]["id"])["versions"]]
    assert sorted(versions) == list(range(1, 25))
    listed = store.list_rules("a" * 16)[0]            # the listing stays small
    assert listed["versions_total"] == 24 and len(listed["versions"]) == store.VERSIONS_SHOWN
