"""The learning lifecycle for numbers the engine cannot read (number_format).

A scripted model stands in for the AI, so every path is deterministic:
declarative rule -> code in the sandbox -> value list; failures fed back;
states; approval rules; reuse without AI; anonymisation; isolation.
"""

from __future__ import annotations

import re

import polars as pl
import pytest

from app import codecheck, pipeline, sandbox
from app.config import OUTPUT_DIR, UPLOAD_DIR
from app.etl import learning, operations, synthesis
from app.etl import rule_store as store
from app.etl.rules import RuleError

# a column that mixes "12.5" and "12,5": the engine has no safe reading of the
# comma values, so today they become blanks (and are then filled with the mean)
ODD = ["1.250,75", "2.400,5", "12,5", "(300)", "3,75", "(1.200,5)"]
EXPECTED = {"1.250,75": 1250.75, "2.400,5": 2400.5, "12,5": 12.5, "(300)": -300.0,
            "3,75": 3.75, "(1.200,5)": -1200.5}
GOOD_OPS = [{"op": "regex_replace", "pattern": r"^\((.+)\)$", "replacement": "-$1"},
            {"op": "regex_replace", "pattern": r"^(\d{1,3})_(\d{3})$", "replacement": "$1$2"},
            {"op": "decimal_comma"}]
BAD_OPS = [{"op": "remove", "chars": ","}]          # "12,5" -> "125": a different number
GOOD_CODE = r'''def clean(value):
    s = value.strip()
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1]
    s = s.replace(" ", "").replace("'", "").replace("_", "")
    if re.fullmatch(r"\d{1,3}(\.\d{3})+,\d+", s):
        s = s.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d+,\d+", s):
        s = s.replace(",", ".")
    if not re.fullmatch(r"\d+(\.\d+)?", s):
        return value
    return "-" + s if neg else s
'''


def oracle(v):
    """What a careful model answers for one (anonymised) value."""
    s, neg = v.strip(), False
    if s.startswith("(") and s.endswith(")"):
        s, neg = s[1:-1], True
    s = s.replace(" ", "").replace("'", "").replace("_", "")
    if re.fullmatch(r"\d{1,3}(\.\d{3})+,\d+", s):
        s = s.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d+,\d+", s):
        s = s.replace(",", ".")
    if not re.fullmatch(r"\d+(\.\d+)?", s):
        return "unknown"
    return ("-" if neg else "") + s


class Model:
    model, last_seconds = "scripted", 0.0

    def __init__(self, ops=(), code=()):
        self.ops, self.code = list(ops), list(code)
        self.prompts, self.seen, self.rule_calls = [], [], 0

    def map_values(self, system, prompt, values, allowed=None, *, seed=1):
        self.seen += values
        return {v: oracle(v) for v in values}

    def chat_json(self, system, user, schema, *, seed=1):
        self.rule_calls += 1
        self.prompts.append(user)
        if "ops" in schema["required"]:
            return {"ops": self.ops.pop(0) if self.ops else BAD_OPS}
        code = self.code.pop(0) if self.code else 'def clean(value):\n    return "999"'
        return {"code": code(user) if callable(code) else code}


def memorised(prompt):
    """What gemma3 really wrote on its second try: a lookup of the examples."""
    pairs = re.findall(r"^  '(.+?)' -> '(.+?)'$", prompt, re.M)
    body = "".join(f"    if value == {a!r}:\n        return {b!r}\n" for a, b in pairs)
    return f"def clean(value):\n{body}    return value\n"


@pytest.fixture(autouse=True)
def inline(monkeypatch):
    monkeypatch.setenv("AI_LEARNING", "inline")
    real = learning.OllamaClient
    yield
    learning.OllamaClient = real


def use(model):
    learning.OllamaClient = lambda: model
    return model


def amounts(odd=ODD, n=30):
    plain = [str(100 + i * 37) for i in range(n)] + ["12.5", "8.25", "99.9", "0.75"]
    n = len(plain)
    return pl.DataFrame({"amount": plain + odd, "ref": [f"r{i}" for i in range(n + len(odd))]})


def run(df, name="money.csv", **options):
    path = UPLOAD_DIR / name
    df.write_csv(path)
    raw = path.read_bytes()
    res = pipeline.clean_file_to_outputs(path, options)
    assert path.read_bytes() == raw, "the original file was modified"
    return pl.read_csv(OUTPUT_DIR / res["filename"]), res


def rule():
    rules = [r for r in store.list_rules() if r["kind"] == "number_format"]
    assert len(rules) == 1
    return rules[0]


def waiting(r):
    return next(v for v in r["versions"] if v["status"] == "approved")


# --------------------------------------------------------------------------- #
# the problem
# --------------------------------------------------------------------------- #
def test_unreadable_numbers_are_detected_instead_of_silently_lost():
    from app.etl.clean import clean_dataset

    out, report, *_ = clean_dataset(amounts(), {"detect_unknown_issues": True})
    issue = next(i for i in report["unknown_issues"] if i["kind"] == "number_format")
    assert sorted(v["value"] for v in issue["values"]) == sorted(ODD)
    assert issue["scope"] == "col:amount" and issue["context"]["readable_share"] > 0.8


def test_text_with_a_few_numbers_is_not_a_number_problem():
    from app.etl.clean import clean_dataset

    df = pl.DataFrame({"address": [f"Street {i}, building {i % 7}" for i in range(30)] + ["12,5"]})
    report = clean_dataset(df, {"detect_unknown_issues": True})[1]
    assert not [i for i in report["unknown_issues"] if i["kind"] == "number_format"]


# --------------------------------------------------------------------------- #
# the lifecycle
# --------------------------------------------------------------------------- #
def test_declarative_rule_is_learned_approved_and_reused_without_ai():
    m = use(Model(ops=[GOOD_OPS]))
    out, res = run(amounts())
    r = rule()
    assert r["state"] == "approved" and "ops" in waiting(r)["spec"]       # waits for a person
    assert all(t["passed"] for t in waiting(r)["tests"]) and len(waiting(r)["tests"]) >= 13
    assert m.rule_calls == 1
    learning.approve(r["id"], waiting(r)["version"])
    calls = m.rule_calls
    out, res = run(amounts(), "again.csv")
    assert out["amount"].tail(6).to_list() == list(EXPECTED.values())       # exact, not imputed
    assert m.rule_calls == calls, "the AI was asked again"
    applied = res["learning"]["applied"]
    assert applied and applied[0]["kind"] == "number_format" and "same digits" in applied[0]["why"]
    assert rule()["state"] == "active" and rule()["successes"] == 1


def test_failures_are_fed_back_then_code_is_written_and_run_in_the_sandbox():
    m = use(Model(ops=[BAD_OPS, BAD_OPS], code=[GOOD_CODE]))
    run(amounts())
    assert m.rule_calls == 3
    assert "Your previous rule failed" in m.prompts[1] and "expected_outputs" in m.prompts[1]
    r = rule()
    statuses = sorted(v["status"] for v in r["versions"])
    assert statuses == ["approved", "rejected", "rejected"]
    failed = next(v for v in r["versions"] if v["status"] == "rejected")
    assert not next(t for t in failed["tests"] if t["test"] == "expected_outputs")["passed"]
    code = waiting(r)
    assert "code" in code["spec"] and any(t["test"] == "isolated_execution" and t["passed"]
                                          for t in code["tests"])
    with pytest.raises(RuleError, match="administrator"):
        learning.approve(r["id"], code["version"])                       # not by its owner
    learning.approve(r["id"], code["version"], admin=True)
    out, _ = run(amounts(), "again.csv")
    assert out["amount"].tail(6).to_list() == list(EXPECTED.values())


def test_bad_code_is_refused_or_rejected_and_the_answers_become_a_value_list():
    m = use(Model(ops=[BAD_OPS, BAD_OPS],
                  code=["def clean(value):\n    import os\n    return value",
                        'def clean(value):\n    return "999"']))
    run(amounts())
    r = rule()
    rejected = [v for v in r["versions"] if v["status"] == "rejected"]
    liar = next(v for v in rejected if "code" in v["spec"])
    failing = {t["test"] for t in liar["tests"] if not t["passed"]}
    assert {"expected_outputs", "contract_returns_other_values_unchanged"} <= failing
    assert not any("import os" in v["spec"].get("code", "") for v in r["versions"])  # never stored
    final = waiting(r)
    assert set(final["spec"]) == {"map"} and final["spec"]["map"]["(300)"] == "-300"
    assert m.rule_calls == 4                                    # 2 + 2 attempts, then no more


def test_code_that_only_memorised_the_examples_is_rejected():
    use(Model(ops=[BAD_OPS, BAD_OPS], code=[memorised, GOOD_CODE]))
    run(amounts())
    r = rule()
    memo = next(v for v in r["versions"] if v["status"] == "rejected" and "code" in v["spec"])
    assert "if value ==" in memo["spec"]["code"]
    failing = {t["test"] for t in memo["tests"] if not t["passed"]}
    assert failing == {"generalizes_to_unseen_values"}, memo["tests"]
    assert waiting(r)["spec"]["code"] == GOOD_CODE


def test_a_problem_is_not_asked_about_twice():
    m = use(Model(ops=[GOOD_OPS]))
    run(amounts())
    calls = m.rule_calls
    run(amounts(), "same-again.csv")                     # still waiting for review
    assert m.rule_calls == calls


def test_a_new_version_must_still_do_what_the_old_one_did():
    m = use(Model(ops=[GOOD_OPS[2:]]))                      # decimal comma only...
    odd = ["1.250,75", "2.400,5", "12,5"]
    run(amounts(odd))
    r = rule()
    learning.approve(r["id"], waiting(r)["version"])
    m.ops = [[{"op": "remove", "chars": "_"}], GOOD_OPS]    # forgets the old formats, then not
    run(amounts(["1_500", "2_250"]), "second.csv")
    r = rule()
    forgot = next(v for v in r["versions"] if v["status"] == "rejected")
    assert not next(t for t in forgot["tests"] if t["test"] == "regression")["passed"]
    learning.approve(r["id"], waiting(r)["version"])
    out, _ = run(amounts(odd + ["1_500"]), "third.csv")
    assert out["amount"].tail(4).to_list() == [1250.75, 2400.5, 12.5, 1500.0]


def test_what_the_ai_sees_is_anonymised():
    m = use(Model(ops=[GOOD_OPS]))
    run(amounts())
    assert sum(v in m.seen for v in ODD) <= 1                # digits replaced...
    shapes = {re.sub(r"\d", "9", v) for v in m.seen}
    assert {re.sub(r"\d", "9", v) for v in ODD} <= shapes    # ...the shape kept
    c = synthesis.Cipher(7)
    assert c.hide("123456789") != "123456789" and c.hide("0") == "0"
    assert c.reveal(c.hide("1.250,75 ١٢٣٫٥")) == "1.250,75 ١٢٣٫٥"


def test_the_report_says_what_was_learned_and_what_is_left():
    use(Model(ops=[GOOD_OPS]))
    _, res = run(amounts())
    s = res["learning"]
    assert s["issues"] == [{"kind": "number_format", "column": "amount", "values": 6}]
    assert s["learned_now"][0]["status"] == "approved" and s["learned_now"][0]["stage"] == "ops"


# --------------------------------------------------------------------------- #
# guarantees that do not depend on the AI behaving
# --------------------------------------------------------------------------- #
def test_a_rule_can_never_change_drop_or_invent_a_digit_or_a_sign():
    # at run time a result is used only where it is the same number
    assert operations.convert(["12,5"], {"ops": [{"op": "replace", "old": ",", "new": "0"}]}) == {}
    assert operations.convert(["(300)"], {"ops": [{"op": "remove", "chars": "()"}]}) == {}
    assert operations.convert(["N/A"], {"ops": [{"op": "replace", "old": "N/A", "new": "0"}]}) == {}
    assert operations.convert(["12,5", "abc", "(300)"], {"map": {"(300)": "-300"}}) == {"(300)": "-300"}
    # where the decimal mark goes is what the tests and the reviewer judge
    assert operations.convert(["12,5"], {"ops": [{"op": "remove", "chars": ","}]}) == {"12,5": "125"}
    for bad in ({"map": {"12,5": "125.0"}}, {"map": {"N/A": "0"}}, {"map": {"(300)": "300"}},
                {"map": {"1.000": "1"}}, {"ops": [{"op": "remove", "chars": "1"}]},
                {"ops": [{"op": "regex_replace", "pattern": "(", "replacement": ""}]},
                {"ops": [{"op": "shell", "cmd": "rm"}]}, {"ops": GOOD_OPS, "map": {"a1": "1"}}):
        with pytest.raises(ValueError):
            operations.validate_format_spec(bad)
    assert operations.same_number("12,5", "12.5") and not operations.same_number("N/A", "0")


def test_the_rules_tests_cannot_be_talked_out_of():
    ok, tests = synthesis.evaluate({"ops": GOOD_OPS}, examples=["12,5"], expected={"12,5": "12.5"})
    assert not ok and not next(t for t in tests if t["test"] == "independent_expectations")["passed"]
    ok, tests = synthesis.evaluate({"code": "def clean(value):\n    return value.__class__"},
                                   examples=ODD, expected=EXPECTED)
    assert not ok and tests[-1]["test"] == "schema"


@pytest.mark.parametrize("code", [
    "def clean(value):\n    import os\n    return value",
    "def clean(value):\n    return open('/etc/passwd').read()",
    "def clean(value):\n    return ''.__class__.__mro__[1].__subclasses__()",
    "def clean(value):\n    return '{0.__class__}'.format(value)",
    "def clean(value):\n    return str((x for x in value).gi_frame.f_globals)",
    "def clean(value):\n    return getattr(value, 'upper')()",
    "def clean(value):\n    return eval(value)",
    "def clean(value):\n    global re\n    return value",
    "class X:\n    pass",
    "def clean(value):\n    def inner():\n        return 1\n    return value",
    "def clean(value):\n    str = 5\n    return value",
    "def clean(value):\n    return __builtins__",
])
def test_the_static_check_refuses_escapes(code):
    assert codecheck.check(code)
    with pytest.raises(sandbox.SandboxError, match="static check"):
        sandbox.run_code(code, ["1"])                     # the sandbox checks again itself


def test_runaway_code_is_stopped():
    with pytest.raises(sandbox.SandboxError, match="longer than"):
        sandbox.run_code("def clean(value):\n    while True:\n        pass\n    return value",
                         ["1"], seconds=1)
    outputs, errors = sandbox.run_code("def clean(value):\n    return str(1 / 0)", ["1", "2"])
    assert outputs == [None, None] and "ZeroDivisionError" in errors["0"]


def test_no_sandbox_means_code_rules_are_skipped_not_blamed(monkeypatch):
    use(Model(ops=[BAD_OPS, BAD_OPS], code=[GOOD_CODE]))
    run(amounts())
    r = rule()
    learning.approve(r["id"], waiting(r)["version"], admin=True)
    monkeypatch.delenv("SANDBOX_LOCAL")
    for name in ("a.csv", "b.csv", "c.csv"):
        out, res = run(amounts(), name)
        assert res["learning"]["skipped"] and res["learning"]["rules_applied"] == 0
    assert rule()["state"] == "active" and rule()["failures"] == 0
    monkeypatch.setenv("SANDBOX_LOCAL", "1")
    out, _ = run(amounts(), "d.csv")
    assert out["amount"].tail(6).to_list() == list(EXPECTED.values())


# --------------------------------------------------------------------------- #
# states, quarantine, providers, people
# --------------------------------------------------------------------------- #
def test_every_state_of_a_rule():
    owner = "q" * 16
    rid, v = store.add_candidate("number_format", "col:x", "x", {"map": {"1,5": "1.5"}},
                                 source="ai", confidence=0, evidence={}, owner=owner)
    state = lambda: next(r for r in store.list_rules(owner) if r["id"] == rid)["state"]  # noqa: E731
    assert state() == "candidate"
    store.set_status(rid, v, "testing")
    assert state() == "testing"
    store.set_status(rid, v, "approved", tests=[{"test": "t", "passed": True, "detail": ""}])
    assert state() == "approved"
    store.approve(rid, v, {"map": {"1,5": "1.5"}})
    assert state() == "active"
    store.record_failure([rid], "broke a file")
    store.record_failure([rid], "broke another")
    assert state() == "quarantined" and not store.active_rules(owner)
    store.set_enabled(rid, True)
    assert state() == "active"
    store.set_enabled(rid, False)
    assert state() == "deprecated"
    with pytest.raises(RuleError):
        store.set_status(rid, v, "approved")                  # no going back


def test_a_hosted_ai_needs_explicit_permission(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "openrouter")
    with pytest.raises(ValueError, match="AI_ALLOW_CLOUD"):
        learning.make_client()
    monkeypatch.setenv("AI_ALLOW_CLOUD", "yes")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        learning.make_client()
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("OPENROUTER_MODEL", "some/model")
    assert type(learning.make_client()).__name__ == "OpenRouterClient"
    monkeypatch.delenv("AI_PROVIDER")
    assert type(learning.make_client()).__name__ == "OllamaClient"


def test_code_review_is_for_the_administrator_and_shows_no_owner(boss, person):
    use(Model(ops=[BAD_OPS, BAD_OPS], code=[GOOD_CODE]))
    sara, omar = person("sara"), person("omar")
    data = amounts().write_csv()
    r, _ = sara.clean("money.csv", data, {"ai_learning": "inline"})
    assert r.status_code == 200
    mine = [x for x in sara.get("/api/rules").json()["rules"] if x["kind"] == "number_format"][0]
    version = waiting(mine)["version"]
    base = f"/api/rules/{mine['id']}/versions/{version}/approve"
    assert sara.post(base, json={}).status_code == 400                  # owner: not enough
    reviews = boss.get("/api/rules").json()["code_reviews"]
    assert len(reviews) == 1 and "owner" not in reviews[0] and "def clean" in reviews[0]["spec"]["code"]
    admin = f"/api/admin/code-rules/{mine['id']}/versions/{version}/approve"
    assert omar.post(admin, json={}).status_code == 403
    assert omar.get("/api/rules").json()["code_reviews"] == []
    decided = boss.post(admin, json={})
    assert decided.status_code == 200, decided.text
    table = sara.table("money2.csv", data)
    assert table["amount"].tail(6).to_list() == ["1250.75", "2400.5", "12.5", "-300.0", "3.75", "-1200.5"]
    assert omar.table("money.csv", data)["amount"][-1] != "12.5"        # not omar's rule
