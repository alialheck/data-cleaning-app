"""Tests for the learned-rule system.  ``python tests/test_learning.py``

Uses a scripted stand-in for the model so results are deterministic; add
``--live`` to also run against the real local Ollama model.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TMP = Path(tempfile.mkdtemp())
os.environ.update(AI_LEARNING="inline", RULES_DB=str(TMP / "rules.db"),
                  UPLOAD_DIR=str(TMP / "up"), OUTPUT_DIR=str(TMP / "out"))

import polars as pl  # noqa: E402

from app import io  # noqa: E402
from app.etl import ai_verify, learning, rule_store as store, rules as R  # noqa: E402
from app.etl.clean import PipelineError, clean_dataset  # noqa: E402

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


def fresh(**kw):
    os.environ["RULES_DB"] = str(TMP / f"rules{random.random()}.db")
    client = FakeClient(**kw)
    learning.OllamaClient = lambda: client
    return client


def run(df, name="f.csv", **options):
    path = io.UPLOAD_DIR / name
    df.write_csv(path)
    raw = path.read_bytes()
    res = io.clean_file_to_outputs(path, options)
    assert path.read_bytes() == raw, "the original file was modified"
    return pl.read_csv(io.OUTPUT_DIR / res["filename"]), res


def weights(unit="kg", n=30):
    return pl.DataFrame({"weight": [f"{i + 1} {unit}" for i in range(n)],
                         "tag": [f"x-{i}" for i in range(n)]})


def two_scripts():
    return pl.DataFrame({"zone_x": ["North", "South", "شمالي", "جنوبي"] * 10,
                         "k": [f"x-{i}" for i in range(40)]})


def pending():
    return [(r, v) for r in store.list_rules() for v in r["versions"]
            if v["status"] == "pending"]


def raises(fn, *a, error=ValueError):
    try:
        fn(*a)
    except error:
        return True
    return False


def check_reversible_rule_auto_approved_then_reused_without_ai():
    c = fresh()
    out, res = run(weights())
    assert out["weight"].to_list() == list(range(1, 31))
    assert res["learning"]["cells_changed_by_rules"] == 30 and c.calls == 2
    out, res = run(weights(n=50), "g.csv")
    assert out["weight"].dtype == pl.Int64 and c.calls == 2, "AI was called again"
    changes = pl.read_csv(io.OUTPUT_DIR / res["changes_filename"])
    assert changes.filter(pl.col("step") == "learned_rules").height == 50


def check_arabic_unit():
    fresh()
    out, _ = run(weights("كغ"))
    assert out["weight"].dtype == pl.Int64


def check_mixed_units_codes_and_multipliers_are_never_stripped():
    c = fresh()
    for values in ([f"{i} kg" for i in range(1, 20)] + ["500 g"],
                   [f"{i} kg" for i in range(1, 20)] + ["15"],
                   [f"{i} ألف" for i in range(1, 20)],
                   [f"{i}M" for i in range(1, 20)],
                   [f"Block {i}" for i in range(1, 20)]):
        out, _ = run(pl.DataFrame({"amount_x": values}))
        assert out["amount_x"].dtype == pl.String, values[0]
    assert "ألف" not in c.seen and "M" not in c.seen


def check_semantic_rules_wait_for_approval_and_reviewer_can_fix_ai():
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


def check_number_words_bilingual():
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


def check_reference_tables_used_before_ai():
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


def check_rejection_and_disagreement_are_remembered():
    c = fresh()
    run(two_scripts())
    r, v = pending()[0]
    store.reject(r["id"], v["version"])
    calls = c.calls
    run(two_scripts())
    assert c.calls == calls and not pending()
    c = fresh(flaky=True)
    run(two_scripts())
    assert not pending()
    run(two_scripts())
    assert c.calls == 2


def check_hallucinations_and_bad_specs_rejected():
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


def check_personal_and_id_columns_never_reach_ai():
    c = fresh()
    run(pl.DataFrame({name: ["Ali", "Sara", "علي", "سارة"] * 10 for name in
                      ("full_name", "patient_id", "phone", "الاسم", "comments")}))
    assert c.calls == 0


def check_corrections_persist_stay_in_column_and_lower_confidence():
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


def check_rollback_disable_and_no_duplicates():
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


def check_failing_rule_is_rolled_back_and_suspended():
    fresh()
    run(weights())
    real = io.clean_dataset

    def breaks_with_rules(df, opts):
        if opts["learned_rules"] and opts.get("strict_validation", True):
            raise PipelineError("simulated self-check failure")
        return real(df, opts)

    io.clean_dataset = breaks_with_rules
    try:
        for _ in range(8):
            out, _ = run(weights())
            assert out["weight"].dtype == pl.String       # cleaned without it
            if not store.active_rules():
                break
    finally:
        io.clean_dataset = real
    assert not store.active_rules(), "failing rule was not suspended"


def check_ai_outage_keeps_issue_and_cleaning_works():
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


def check_library_corruption_does_not_block_cleaning():
    fresh()
    bad = TMP / "corrupt.db"
    bad.write_bytes(b"not a database" * 100)
    os.environ["RULES_DB"] = str(bad)
    out, _ = run(weights())
    assert out.height == 30


def check_persists_across_restart():
    fresh()
    run(weights())
    code = ("import polars as pl;from app.etl import rule_store as s;"
            "from app.etl.clean import clean_dataset as c;"
            "d=c(pl.DataFrame({'mass':[f'{i} kg' for i in range(1,30)]}),"
            "{'learned_rules':s.active_rules()})[0];assert d['mass'].dtype==pl.Int64")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def check_concurrent_learning_registers_once():
    c = fresh()
    report = clean_dataset(weights(), {"detect_unknown_issues": True})[1]
    store.submit_issues(report["unknown_issues"])
    threads = [threading.Thread(target=learning.process_open_issues) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert c.calls == 2 and len(store.list_rules()) == 1


def check_local_only():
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
        assert raises(io._split_learning_options, bad), bad


def check_colliding_column_names():
    df = pl.DataFrame({"a": [1, 2], "A": [3, 4], "a_1": [5, 6], "a 1": [7, 8]})
    out = clean_dataset(df)[0]
    assert len(set(out.columns) & {"a", "a_1", "a_1_1", "a_1_2"}) == 4, out.columns


def check_http_routes():
    from fastapi.testclient import TestClient
    import main

    fresh()
    store.register("category", "col:z", "z", {"map": {"a": "b", "c": "d"}},
                   source="ai", confidence=.9, evidence={"delta": True},
                   auto_approve=False)
    os.environ.update(AUTH_DB=str(TMP / "auth.db"), ADMIN_USERNAME="boss",
                      ADMIN_PASSWORD="123456789")
    with TestClient(main.app) as http:
        assert http.post("/api/auth/login", json={
            "username": "boss", "password": "123456789"}).status_code == 200
        assert http.get("/rules").status_code == 200
        r = http.get("/api/rules").json()["rules"][0]
        base = f"/api/rules/{r['id']}"
        assert http.post(base + "/versions/9/approve", json={}).status_code == 400
        assert http.post(base + "/versions/1/approve", json={
            "edits": {"a": "B"}, "exclude": ["c"]}).status_code == 200
        assert store.active_rules()[0]["spec"] == {"map": {"a": "B"}}
        assert http.post(base + "/disable", json={}).status_code == 200
        assert http.post(base + "/explode", json={}).status_code == 404
        assert http.post("/api/corrections", json={
            "column": "c", "corrections": {"x": "y"}}).status_code == 200
        assert http.get("/api/rules/audit").json()["audit"]


def live():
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


if __name__ == "__main__":
    import traceback

    sys.stdout.reconfigure(encoding="utf-8")
    failed = 0
    for name, fn in [(n, f) for n, f in list(globals().items())
                     if n.startswith("check_")]:
        try:
            fn()
            print("  OK ", name[6:])
        except Exception:  # noqa: BLE001
            failed += 1
            print("  FAIL", name[6:])
            traceback.print_exc(limit=-3)
    if "--live" in sys.argv:
        live()
    print("ALL LEARNING TESTS PASSED" if not failed
          else f"{failed} LEARNING TEST(S) FAILED")
    raise SystemExit(1 if failed else 0)
