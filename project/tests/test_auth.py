"""Accounts, access requests, sessions, the guard, private files, HTTPS."""

from __future__ import annotations

import os
import sqlite3
import threading
import time

from conftest import ADMIN, PASSWORD, TMP, Person
from fastapi.testclient import TestClient

import main
from app import auth, sqlite
from app.storage import workspace


def client():
    return TestClient(main.app, follow_redirects=False)


def fresh():
    return client()


def post(c, action, username, password):
    return c.post(f"/api/auth/{action}", json={"username": username, "password": password})


def admin():
    c = client()
    assert post(c, "login", "boss", PASSWORD).status_code == 200
    return c


def user_id(name):
    return next(u["id"] for u in auth.list_users() if u["username"] == name)


def approved(name="sara", password="password1"):
    assert post(client(), "request", name, password).status_code == 200
    auth.decide(user_id(name), "approve", "boss")
    c = client()
    assert post(c, "login", name, password).status_code == 200
    return c


def test_every_route_is_denied_without_a_session():
    c = fresh()
    seen = 0
    for route in main.app.routes:
        if not hasattr(route, "methods"):
            continue
        for method in getattr(route, "methods", None) or ():
            path = route.path.replace("{", "").replace("}", "").replace("rule_id", "1") \
                .replace("version", "1").replace("user_id", "1").replace("offer_id", "1")
            if path in auth.PUBLIC_PATHS or method == "HEAD":
                continue
            seen += 1
            assert c.request(method, path).status_code == 401, (method, path)
    assert seen > 20
    r = c.get("/profile/a.csv", headers={"accept": "text/html"})
    assert r.status_code == 303 and r.headers["location"] == "/login?next=%2Fprofile%2Fa.csv"
    for path in ("/static/../api/rules", "//api/rules", "/static/..%2f..%2fproject/main.py"):
        assert c.get(path).status_code in (401, 404), path
    assert c.get("/login").status_code == 200
    assert c.get("/static/amel.css").status_code == 200


def test_request_then_approval_then_sign_in():
    c = fresh()
    assert post(c, "request", "Sara", "password1").status_code == 200
    r = post(c, "login", "sara", "password1")
    assert r.status_code == 403 and "approval" in r.json()["detail"]
    assert auth.COOKIE not in c.cookies
    a = admin()
    body = a.get("/api/admin/users").json()
    assert body["pending"] == 1 and body["users"][0]["username"] == "sara"
    assert not any("password" in u for u in body["users"])
    assert a.post(f"/api/admin/users/{user_id('sara')}/approve").status_code == 200
    r = post(c, "login", "SARA", "password1")
    assert r.status_code == 200
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    page = c.get("/")
    assert page.status_code == 200 and "sara" in page.text and "no-store" in page.headers["cache-control"]


def test_rejected_request_can_be_sent_again():
    c = fresh()
    post(c, "request", "sara", "password1")
    a = admin()
    assert a.post(f"/api/admin/users/{user_id('sara')}/reject").status_code == 200
    assert post(c, "login", "sara", "password1").status_code == 401
    assert post(c, "request", "sara", "password2").status_code == 200


def test_turning_off_ends_the_session_at_once():
    fresh()
    c = approved()
    assert c.get("/").status_code == 200
    a, uid = admin(), user_id("sara")
    assert a.post(f"/api/admin/users/{uid}/disable").status_code == 200
    assert c.get("/groups").status_code == 401
    assert post(c, "login", "sara", "password1").status_code == 403
    assert a.post(f"/api/admin/users/{uid}/enable").status_code == 200
    assert post(c, "login", "sara", "password1").status_code == 200


def test_users_cannot_reach_admin_pages():
    fresh()
    c = approved()
    for path in ("/admin", "/api/admin/users", "/api/admin/health"):
        assert c.get(path).status_code == 403, path
    assert c.post("/api/admin/users/1/approve").status_code == 403
    assert c.post("/api/admin/offers/1/approve").status_code == 403
    assert "Access requests" not in c.get("/").text
    a = admin()
    assert a.get("/admin").status_code == 200 and a.get("/rules").status_code == 200


def test_admin_cannot_be_turned_off_or_taken():
    c = fresh()
    a = admin()
    assert a.post(f"/api/admin/users/{user_id('boss')}/disable").status_code == 409
    assert a.post("/api/admin/users/1/explode").status_code == 404
    assert post(c, "request", "BOSS", "password1").status_code == 409
    assert post(c, "login", "boss", "password1").status_code == 401


def test_bad_input():
    c = fresh()
    for name, pw in (("ab", "password1"), ("a" * 33, "password1"), ("a b c", "password1"),
                     ("<b>x</b>", "password1"), ("sara", "short"), ("sara", "x" * 129),
                     ("sara1234", "SARA1234")):
        assert post(c, "request", name, pw).status_code == 400, (name, pw)
    assert c.post("/api/auth/request", json={"username": ["x"], "password": 1}).status_code == 422
    assert post(c, "login", "nobody", "x" * 100_000).status_code == 401
    assert post(c, "request", "محمد.علي", "password1").status_code == 200


def test_guessing_is_limited():
    c = fresh()
    codes = [post(c, "login", "boss", f"wrong{i}").status_code for i in range(10)]
    assert codes == [401] * 8 + [429] * 2
    assert post(c, "login", "boss", PASSWORD).status_code == 429
    codes = [post(c, "request", f"user{i}", "password1").status_code for i in range(7)]
    assert codes == [200] * 5 + [429] * 2


def test_parallel_guesses_cannot_pass_the_limit():
    fresh()
    results = []

    def guess(i):
        try:
            auth.login("boss", f"wrong{i}", "10.0.0.9")
        except auth.AuthError as exc:
            results.append(exc.status)

    threads = [threading.Thread(target=guess, args=(i,)) for i in range(16)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results.count(401) == 8 and results.count(429) == 8


def test_parallel_requests_create_one_account():
    fresh()
    out = []

    def ask(i):
        try:
            auth.request_access("sara", "password1", f"10.0.1.{i}")
            out.append("ok")
        except auth.AuthError as exc:
            out.append(exc.status)

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert out.count("ok") == 1 and out.count(409) == 5


def test_cross_site_posts_are_refused():
    fresh()
    c = approved()
    for origin in ("http://evil.example", "http://testserver:8000", "null"):
        assert c.post("/api/auth/logout", headers={"origin": origin}).status_code == 403, origin
    assert c.post("/api/auth/logout", headers={"origin": "http://testserver"}).status_code == 200


def test_logout_and_expiry():
    fresh()
    c = approved()
    token = c.cookies[auth.COOKIE]
    c.post("/api/auth/logout")
    assert auth.session_user(token) is None
    c = approved("omar")
    real = time.time
    auth.time.time = lambda: real() + auth.SESSION_SECONDS + 1
    try:
        assert c.get("/groups").status_code == 401
    finally:
        auth.time.time = real
    assert auth.session_user("forged") is None and auth.session_user("x" * 500) is None


def test_database_holds_no_secrets():
    fresh()
    c = approved()
    raw = b"".join(p.read_bytes() for p in TMP.glob(os.path.basename(os.environ["AUTH_DB"]) + "*"))
    for secret in (b"password1", PASSWORD.encode(), c.cookies[auth.COOKIE].encode()):
        assert secret not in raw


def test_admin_follows_configuration():
    fresh()
    a = admin()
    os.environ["ADMIN_PASSWORD"] = "987654321"
    auth.sync_admin()
    assert a.get("/groups").status_code == 401, "old session survived a password change"
    c = client()
    assert post(c, "login", "boss", PASSWORD).status_code == 401
    assert post(c, "login", "boss", "987654321").status_code == 200
    before = sqlite3.connect(os.environ["AUTH_DB"]).execute("SELECT password FROM users").fetchall()
    auth.sync_admin()
    after = sqlite3.connect(os.environ["AUTH_DB"]).execute("SELECT password FROM users").fetchall()
    assert before == after and c.get("/groups").status_code == 200


def test_signed_in_user_can_clean_and_download():
    fresh()
    c = approved()
    r = c.post("/upload", files={"file": ("a.csv", b"a,b\n1,x\n2,y\n")})
    assert r.status_code == 200
    r = c.post("/clean/a.csv", json={})
    assert r.status_code == 200
    d = c.get("/download/" + r.json()["filename"])
    assert d.status_code == 200 and d.content


def test_old_accounts_get_a_private_folder():
    fresh()
    path = str(TMP / "old.db")
    con = sqlite3.connect(path)
    con.executescript(auth._SCHEMA.replace(",\n    folder TEXT", ""))
    con.executemany("INSERT INTO users(username, password, created) VALUES (?,?,0)",
                    [("one", "x:y"), ("two", "x:y")])
    con.commit()
    con.close()
    os.environ["AUTH_DB"] = path
    auth.pending_count()
    sqlite._ready.clear()                    # a restart must not change them
    before = sqlite3.connect(path).execute("SELECT folder FROM users").fetchall()
    auth.pending_count()
    assert sqlite3.connect(path).execute("SELECT folder FROM users").fetchall() == before
    assert len({f for f, in before}) == 2 and all(workspace(f) for f, in before)


def test_https_cookie_is_locked_to_https():
    fresh()
    c = TestClient(main.app, base_url="https://testserver", follow_redirects=False)
    r = post(c, "login", "boss", PASSWORD)
    cookie = r.headers["set-cookie"]
    assert cookie.startswith(auth.SECURE_COOKIE + "=") and "Secure" in cookie
    assert "Path=/" in cookie and "domain" not in cookie.lower()
    assert c.get("/groups").status_code == 200
    token = c.cookies[auth.SECURE_COOKIE]
    # a cookie planted by a plain HTTP page under the ordinary name is ignored
    d = TestClient(main.app, base_url="https://testserver", cookies={auth.COOKIE: token})
    assert d.get("/groups").status_code == 401
    r = c.post("/api/auth/logout")
    assert "Secure" in r.headers["set-cookie"] and auth.session_user(token) is None


def test_certificate():
    import shutil

    import serve
    for bad in ("a b", "x,DNS:evil\nfoo", "/CN=x", "a,b;c"):
        try:
            serve.subject_names(bad)
            assert False, bad
        except SystemExit:
            pass
    names = serve.subject_names("my-pc, 192.168.1.20,localhost")
    assert names == "DNS:localhost,IP:127.0.0.1,IP:::1,DNS:my-pc,IP:192.168.1.20"
    if not shutil.which("openssl"):
        print("       (openssl not found: certificate creation not checked)")
        return
    folder = TMP / "tls"
    cert, key = serve.certificate(folder, names)
    text = serve._openssl("x509", "-in", str(cert), "-noout", "-text").stdout
    assert "CA:FALSE" in text and "CA:TRUE" not in text and "DNS:my-pc" in text, text
    first = cert.read_bytes()
    serve.certificate(folder, names)
    assert cert.read_bytes() == first, "made again without a reason"
    serve.certificate(folder, serve.subject_names("other-pc"))
    assert cert.read_bytes() != first


def test_sign_ins_do_not_use_up_the_limit_for_wrong_guesses():
    """Everybody behind Docker shares one address."""
    codes = {post(client(), "login", ADMIN, PASSWORD).status_code for _ in range(auth.MAX_PER_ADDRESS + 5)}
    assert codes == {200}
    codes = [post(client(), "login", f"nobody{i}", "wrong-password").status_code
             for i in range(auth.MAX_PER_ADDRESS + 2)]
    assert codes[:auth.MAX_PER_ADDRESS] == [401] * auth.MAX_PER_ADDRESS and codes[-1] == 429


def test_security_headers_everywhere(anyone):
    boss = Person()
    for r in (anyone.get("/login"), boss.get("/"), anyone.get("/static/amel.css"), anyone.get("/api/rules")):
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
        assert "default-src 'self'" in r.headers["content-security-policy"]
    assert boss.get("/").headers["cache-control"] == "no-store"
    assert anyone.get("/healthz").json() == {"status": "ok"}
    assert anyone.get("/docs").status_code == 401


def test_many_people_signing_in_at_once():
    people = [f"user{i}" for i in range(12)]
    for name in people:
        auth.request_access(name, "password-1", name)
        auth.decide(user_id(name), "approve", ADMIN)
    tokens = []

    def go(name):
        tokens.append((name, auth.login(name, "password-1", "10.0.0.1")))
    threads = [threading.Thread(target=go, args=(n,)) for n in people]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len({t for _, t in tokens}) == 12
    assert all(auth.session_user(t)["username"] == n for n, t in tokens)
