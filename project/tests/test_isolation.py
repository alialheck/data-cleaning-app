"""Nobody sees, changes, downloads or deletes anything of anybody else's."""

from __future__ import annotations

import json
import threading

import pytest

import main
from app import jobs
from app.storage import workspace

DATA = "name,age\n" + "\n".join(f"SARA-SECRET-{i},{20 + i}" for i in range(30)) + "\n"


@pytest.fixture
def three(person):
    return person(), person("sara"), person("omar")


def test_every_file_route_with_another_persons_names(three):
    boss, sara, omar = three
    sara.upload("mine.csv", DATA)
    done = sara.post("/clean/mine.csv").json()
    outputs = [done[k] for k in done if k.endswith("filename")]
    folder = sara.ws.folder
    names = ["mine.csv", *outputs]
    sneaky = [n for x in names for n in (
        x, f"{folder}%2F{x}", f"..%2F{folder}%2F{x}", f"..%5C{folder}%5C{x}",
        f"....//{folder}//{x}", f"{folder}/{x}", f"{x}%00.csv")] + [folder, ".settings", "%2e%2e"]
    for who in (omar, boss):                      # being the administrator does not open files
        for n in sneaky:
            for method, path in (("GET", "/download/"), ("GET", "/profile/"), ("GET", "/api/profile/"),
                                 ("POST", "/clean/"), ("DELETE", "/api/files/")):
                r = who.http.request(method, path + n)
                assert r.status_code in (307, 400, 404, 405), (who.name, method, path + n, r.status_code)
                assert "SARA-SECRET" not in r.text
        assert who.get("/api/files").json()["files"] == [] and who.get("/api/history").json()["runs"] == []
    assert all(sara.get("/download/" + o).status_code == 200 for o in outputs)
    assert sara.get("/api/history").json()["runs"][0]["source"] == "mine.csv"


def test_same_names_at_the_same_moment(three):
    """Twelve uploads + cleans of one file name, from three people at once."""
    results, errors = [], []

    def go(p, n):
        try:
            data = "name,age\n" + "\n".join(f"{p.name}-{n}-{i},{i % 90}" for i in range(300)) + "\n"
            r, content = p.clean("survey.csv", data)
            assert r.status_code == 200, r.text
            assert content.decode().count(f"{p.name}-{n}-") == 300, "not my own rows"
            results.append((p.name, r.json()["filename"]))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{p.name}: {e!r}")
    threads = [threading.Thread(target=go, args=(p, n)) for n in range(4) for p in three]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len(set(results)) == 12
    for p in three:
        assert len(p.get("/api/files").json()["files"]) == 4
        assert not list(p.ws.uploads.glob(".*.part*")) and not list(p.ws.outputs.glob(".tmp*"))


def test_same_file_cleaned_twice_at_once_leaves_one_consistent_set(boss):
    boss.upload("r.csv", "name,age\n" + "\n".join(f"n{i},{i % 90}" for i in range(3000)))
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(boss.post("/clean/r.csv").json())) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert all(a["success"] for a in answers)
    ids = {line.split(",")[0] for line in boss.get("/download/cleaned_r.csv").text.splitlines()[1:]}
    changes = boss.get("/download/changes_r.csv").text.splitlines()[1:]
    assert len(ids) == 3000 and all(c.split(",")[0] in ids for c in changes)
    json.loads(boss.get("/download/report_r.json").text)


def test_settings_are_private(three):
    boss, sara, omar = three
    before = omar.get("/groups").json()
    r = sara.post("/groups/reference", files={"file": ("my ages.txt", b"0-49\n50+\n")})
    assert r.status_code == 200 and [x["label"] for x in r.json()["ranges"]] == ["0-49", "50+"]
    assert [x["label"] for x in sara.get("/groups").json()["ranges"]] == ["0-49", "50+"]
    assert omar.get("/groups").json() == before == boss.get("/groups").json()
    data = "name,age\n" + "\n".join(f"n{i},{30 + i}" for i in range(30))
    assert "0-49" in sara.table("a.csv", data, {"age_grouping": True})["age_group"].to_list()
    assert "30-49" in omar.table("a.csv", data, {"age_grouping": True})["age_group"].to_list()
    assert sara.post("/groups/reference", files={"file": ("bad.txt", b"hello")}).status_code == 400
    assert [x["label"] for x in sara.get("/groups").json()["ranges"]] == ["0-49", "50+"]
    assert sara.post("/groups/reference", files={"file": ("x.csv", b"1-2\n")}).status_code == 400


def test_background_work_uses_the_owners_settings_and_folder(three):
    _, sara, omar = three
    sara.post("/groups/reference", files={"file": ("a.txt", b"0-49\n50+\n")})
    data = "name,age\n" + "\n".join(f"n{i},{30 + i}" for i in range(30))
    for p, label in ((sara, "0-49"), (omar, "30-49")):
        job = p.post("/jobs", files=[("files", ("j.csv", data.encode()))], data={"options": '{"age_grouping": true}'}).json()
        assert p.get(job["status_url"]).json()["counts"]["done"] == 1
        assert label in p.get(f"/jobs/{job['job_id']}/download/cleaned_j.csv").text


def test_job_records_belong_to_one_account(three):
    _, sara, omar = three
    job = sara.post("/jobs", files=[("files", ("j.csv", DATA.encode()))]).json()["job_id"]
    for jid in (job, job.upper(), job + "%00", f"..%2F{job}"):
        assert omar.get(f"/jobs/{jid}").status_code == 404
        assert omar.get(f"/jobs/{jid}/download/cleaned_j.csv").status_code == 404
    assert omar.get("/jobs").json()["jobs"] == [] and len(sara.get("/jobs").json()["jobs"]) == 1
    keys = [k for k in jobs.get_client().keys("*") if sara.ws.folder in k]
    assert keys and not any(omar.ws.folder in k for k in jobs.get_client().keys("*"))


def test_delete_removes_only_your_own(three):
    _, sara, omar = three
    for p in (sara, omar):
        p.clean("x.csv", DATA.replace("SARA-SECRET", p.name))
    assert sara.delete("/api/files/x.csv").status_code == 200
    assert sara.get("/download/cleaned_x.csv").status_code == 404 and sara.get("/api/files").json()["files"] == []
    assert not [p for p in sara.ws.outputs.iterdir()]
    assert omar.get("/download/cleaned_x.csv").status_code == 200
    assert sara.delete("/api/files/x.csv").status_code == 404


def test_sessions_are_independent(three):
    _, sara, omar = three
    again = type(sara).__new__(type(sara))
    from fastapi.testclient import TestClient
    again.http = TestClient(main.app, follow_redirects=False)
    assert again.http.post("/api/auth/login", json={"username": "sara", "password": "local-Test-pass-1"}).status_code == 200
    sara.post("/api/auth/logout")
    assert sara.get("/api/files").status_code == 401
    assert again.http.get("/api/files").status_code == 200 and omar.get("/api/files").status_code == 200


def test_every_route_declares_how_it_is_protected(anyone, three):
    """A new route is denied to strangers by default; user routes must not accept
    another person's identifiers through any parameter."""
    _, sara, _ = three
    for route in main.app.routes:
        for method in getattr(route, "methods", None) or ():
            if method == "HEAD" or route.path in ("/login", "/api/auth/login", "/api/auth/request", "/healthz"):
                continue
            path = route.path
            for param in ("rule_id", "version", "user_id", "offer_id"):
                path = path.replace("{%s}" % param, "1")
            path = path.replace("{", "").replace("}", "")
            assert anyone.request(method, path).status_code == 401, (method, path)
            if path.startswith(("/admin", "/api/admin")):
                assert sara.http.request(method, path).status_code == 403, (method, path)
            assert "folder" not in path and "owner" not in path


@pytest.mark.parametrize("bad", ["", "..", "../x", "A" * 16, "a" * 15, "a" * 17, None, 5, "a" * 15 + "/"])
def test_a_folder_id_must_be_exactly_one(bad):
    with pytest.raises(ValueError):
        workspace(bad)
