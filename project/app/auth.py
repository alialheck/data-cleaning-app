"""Accounts, access requests and sessions (PostgreSQL, or SQLite in development).

* The admin comes from ``ADMIN_USERNAME`` / ``ADMIN_PASSWORD`` (environment or
  the git-ignored ``.env``), applied at every start - edit and restart to change.
* Anyone may request access with a username and password; the account cannot
  sign in until the admin approves it.
* Passwords are stored as salted scrypt hashes.  The session cookie is a random
  token of which only the SHA-256 is stored, so a leaked database opens nothing.
* :class:`AuthGuard` denies by default: every route needs a session unless it is
  listed as public.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote, urlsplit

import anyio
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse

from app import limits
from app.config import LOGIN_FAILURES_PER_ADDRESS, REQUESTS_PER_ADDRESS, ROOT
from app.db import register_legacy_upgrade, rowid, transaction

logger = logging.getLogger("data_cleaning_app")

COOKIE = "amel_session"
# over HTTPS: browsers only accept a __Host- cookie when it is Secure, so a plain
# HTTP page on the same host can neither read nor replace it
SECURE_COOKIE = "__Host-amel_session"
SESSION_SECONDS = 12 * 3600
WINDOW = 15 * 60                 # sliding window for the attempt limits below
MAX_PER_ACCOUNT = 8              # wrong passwords per address + username
MAX_PER_ADDRESS = LOGIN_FAILURES_PER_ADDRESS
MAX_REQUESTS = REQUESTS_PER_ADDRESS
MAX_PENDING = 200                # unanswered requests kept at once
PASSWORD_MIN, PASSWORD_MAX = 8, 128
ADMIN_PASSWORD_MIN = 12
_USERNAME = re.compile(r"[\w.\-]{3,32}")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE, password TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user', status TEXT NOT NULL DEFAULT 'pending',
    created REAL NOT NULL, decided REAL, decided_by TEXT, last_login REAL,
    folder TEXT);
CREATE INDEX IF NOT EXISTS users_status ON users(status);
CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
    expires REAL NOT NULL);
CREATE INDEX IF NOT EXISTS sessions_user ON sessions(user_id);
CREATE TABLE IF NOT EXISTS attempts (key TEXT NOT NULL, at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS attempts_key ON attempts(key, at);
"""


class AuthError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


# --------------------------------------------------------------------------- #
# storage
# --------------------------------------------------------------------------- #
def db_path():
    return Path(os.environ.get("AUTH_DB") or (ROOT / "data" / "auth" / "auth.db")).resolve()


def _add_folders(con):
    """Databases made before files were private have no folder column."""
    if "folder" not in {r["name"] for r in con.execute("PRAGMA table_info(users)")}:
        con.execute("ALTER TABLE users ADD COLUMN folder TEXT")
    con.execute("UPDATE users SET folder=lower(hex(randomblob(8))) WHERE folder IS NULL")
    con.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_folder ON users(folder)")


def _new_folder():
    """Where an account's files live.  Random, not the username: names may be
    Arabic, reserved on Windows, or differ only by a trailing dot."""
    return secrets.token_hex(8)


def _legacy(con):
    """A SQLite file made before Alembic: bring it to the baseline revision."""
    con.executescript(_SCHEMA)
    con.execute("BEGIN IMMEDIATE")
    _add_folders(con)
    con.execute("COMMIT")


register_legacy_upgrade("auth", _legacy)


def _tx(write=True):
    return transaction("auth", write=write)


# --------------------------------------------------------------------------- #
# passwords and names
# --------------------------------------------------------------------------- #
def _scrypt(password, salt):
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=5,
                          maxmem=64 * 1024 * 1024, dklen=32)


def hash_password(password):
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}:{_scrypt(password, salt).hex()}"


def verify_password(password, stored):
    salt, digest = stored.split(":")
    return hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)),
                               bytes.fromhex(digest))


# checked when the username is unknown, so both cases take the same time
_DUMMY = hash_password(secrets.token_hex(8))


def clean_username(value):
    name = unicodedata.normalize("NFKC", str(value or "")).strip().casefold()
    if not _USERNAME.fullmatch(name):
        raise AuthError(400, "Use 3 to 32 letters, numbers, dots, dashes or underscores "
                             "for the username.")
    return name


# --------------------------------------------------------------------------- #
# admin from configuration
# --------------------------------------------------------------------------- #
def _config(key):
    value = os.environ.get(key)
    if value is not None:
        return value
    try:
        lines = (ROOT / ".env").read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    for line in lines:
        name, sep, val = line.partition("=")
        if sep and name.strip() == key:
            return val.strip().strip("'\"")
    return ""


def sync_admin():
    """Make the configured account the one admin."""
    username, password = _config("ADMIN_USERNAME"), _config("ADMIN_PASSWORD")
    if not username or not password:
        logger.warning("ADMIN_USERNAME / ADMIN_PASSWORD are not set: nobody can "
                       "approve access requests")
        return
    if len(password) < ADMIN_PASSWORD_MIN or password.isdigit():
        logger.warning("ADMIN_PASSWORD is easy to guess: use at least %d characters, "
                       "not only digits", ADMIN_PASSWORD_MIN)
    username, now = clean_username(username), time.time()
    with _tx() as con:
        con.execute("UPDATE users SET role='user' WHERE role='admin' AND username<>?",
                    (username,))
        row = con.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        if row is None:
            con.execute(
                "INSERT INTO users(username, password, role, status, created, decided,"
                " decided_by, folder) VALUES (?,?,'admin','approved',?,?,'configuration',?)",
                (username, hash_password(password), now, now, _new_folder()))
        elif (row["role"] != "admin" or row["status"] != "approved"
              or not verify_password(password, row["password"])):
            con.execute("UPDATE users SET password=?, role='admin', status='approved' "
                        "WHERE id=?", (hash_password(password), row["id"]))
            con.execute("DELETE FROM sessions WHERE user_id=?", (row["id"],))


# --------------------------------------------------------------------------- #
# sign in / request access
# --------------------------------------------------------------------------- #
def _limit(con, key, maximum):
    n = con.execute("SELECT COUNT(*) FROM attempts WHERE key=? AND at>?",
                    (key, time.time() - WINDOW)).fetchone()[0]
    if n >= maximum:
        raise AuthError(429, "Too many attempts. Please wait 15 minutes and try again.")


def _attempt(con, *keys):
    now = time.time()
    con.execute("DELETE FROM attempts WHERE at<?", (now - WINDOW,))
    con.executemany("INSERT INTO attempts(key, at) VALUES (?,?)", [(k, now) for k in keys])


def login(username, password, address):
    """Check the credentials; returns a new session token."""
    wrong = AuthError(401, "Wrong username or password.")
    try:
        name = clean_username(username)
    except AuthError:
        raise wrong from None
    if not isinstance(password, str) or len(password) > PASSWORD_MAX:
        raise wrong
    account, source = f"login:{address}:{name}", f"address:{address}"
    with _tx() as con:
        _limit(con, account, MAX_PER_ACCOUNT)
        _limit(con, source, MAX_PER_ADDRESS)
        # counted before hashing, so parallel guesses cannot slip past the limit
        _attempt(con, account, source)
        user = con.execute("SELECT * FROM users WHERE username=?", (name,)).fetchone()
    if not verify_password(password, user["password"] if user else _DUMMY) or not user:
        raise wrong
    # only someone who knows the password learns the account's status
    if user["status"] == "pending":
        raise AuthError(403, "Your request is waiting for the administrator's approval.")
    if user["status"] != "approved":
        raise AuthError(403, "Your access has been turned off. Please contact the administrator.")
    token, now = secrets.token_urlsafe(32), time.time()
    with _tx() as con:
        con.execute("DELETE FROM sessions WHERE expires<?", (now,))
        con.execute("INSERT INTO sessions(token, user_id, expires) VALUES (?,?,?)",
                    (_token_hash(token), user["id"], now + SESSION_SECONDS))
        con.execute("UPDATE users SET last_login=? WHERE id=?", (now, user["id"]))
        # a success was not a wrong guess: it must not count against the address,
        # which many people can share
        con.execute("DELETE FROM attempts WHERE key=?", (account,))
        con.execute(f"DELETE FROM attempts WHERE {rowid(con)}=(SELECT MAX({rowid(con)}) "
                    "FROM attempts WHERE key=?)", (source,))
    return token


def request_access(username, password, address):
    name = clean_username(username)
    if not isinstance(password, str) or not PASSWORD_MIN <= len(password) <= PASSWORD_MAX:
        raise AuthError(400, f"Use a password of at least {PASSWORD_MIN} characters.")
    if password.casefold() == name:
        raise AuthError(400, "The password must be different from the username.")
    key = f"request:{address}"
    with _tx() as con:
        _limit(con, key, MAX_REQUESTS)
        _attempt(con, key)
    hashed = hash_password(password)
    with _tx() as con:
        pending = con.execute("SELECT COUNT(*) FROM users WHERE status='pending'").fetchone()[0]
        if pending >= MAX_PENDING:
            raise AuthError(429, "There are too many open requests. Please try again later.")
        added = con.execute(
            "INSERT INTO users(username, password, created, folder) "
            "VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
            (name, hashed, time.time(), _new_folder())).rowcount
    if not added:
        raise AuthError(409, "That username is already taken.")


def _token_hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def session_user(token):
    """The signed-in user for a cookie, or None.  Status is re-checked on every
    request, so turning an account off takes effect at once."""
    if not token or len(token) > 100:
        return None
    with _tx(write=False) as con:
        row = con.execute(
            "SELECT u.id, u.username, u.role, u.folder FROM sessions s JOIN users u ON u.id=s.user_id "
            "WHERE s.token=? AND s.expires>? AND u.status='approved'",
            (_token_hash(token), time.time())).fetchone()
    return dict(row) if row else None


def logout(token):
    if token:
        with _tx() as con:
            con.execute("DELETE FROM sessions WHERE token=?", (_token_hash(token),))


# --------------------------------------------------------------------------- #
# administration
# --------------------------------------------------------------------------- #
def pending_count():
    with _tx(write=False) as con:
        return con.execute("SELECT COUNT(*) FROM users WHERE status='pending'").fetchone()[0]


def list_users(limit=50, offset=0):
    """Open requests first (oldest first), then everyone else by name."""
    with _tx(write=False) as con:
        return [dict(r) for r in con.execute(
            "SELECT id, username, role, status, created, decided, decided_by, last_login "
            "FROM users ORDER BY status<>'pending', CASE WHEN status='pending' THEN created "
            "END, username LIMIT ? OFFSET ?", (limit, offset))]


# action -> (status it applies to, new status; None removes the request)
ACTIONS = {"approve": ("pending", "approved"), "reject": ("pending", None),
           "disable": ("approved", "disabled"), "enable": ("disabled", "approved")}


def decide(user_id, action, admin):
    before, after = ACTIONS[action]
    where, args = "WHERE id=? AND status=? AND role='user'", (user_id, before)
    with _tx() as con:
        if after is None:
            changed = con.execute(f"DELETE FROM users {where}", args).rowcount
        else:
            changed = con.execute(
                f"UPDATE users SET status=?, decided=?, decided_by=? {where}",
                (after, time.time(), admin, *args)).rowcount
        if not changed:
            raise AuthError(409, "That account has already been changed. Refresh the list.")
        if after != "approved":
            con.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))
    logger.info("account %s: %s by %s", user_id, action, admin)


# --------------------------------------------------------------------------- #
# the guard
# --------------------------------------------------------------------------- #
PUBLIC_PATHS = {"/login", "/api/auth/login", "/api/auth/request", "/healthz"}
PUBLIC_PREFIXES = ("/static/", "/logo/")
ADMIN_PREFIXES = ("/admin", "/api/admin")
_COMMON_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"same-origin"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
    # everything comes from this server; the pages' own scripts are inline
    (b"content-security-policy",
     b"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
     b"img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'self'; "
     b"frame-ancestors 'none'"),
]
# session checks have threads of their own: no other work can starve them
_session_threads = anyio.CapacityLimiter(16)


def cookie_name(request):
    return SECURE_COOKIE if request.url.scheme == "https" else COOKIE


def _under(path, prefixes):
    return any(path == p or path.startswith(p + "/") for p in prefixes)


class AuthGuard:
    """Plain ASGI middleware, so streamed downloads pass through untouched."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        request, path = Request(scope), scope["path"]
        public_file = path.startswith(PUBLIC_PREFIXES)

        async def secured(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"] += _COMMON_HEADERS
                if not public_file:
                    message["headers"].append((b"cache-control", b"no-store"))
            await send(message)

        if public_file or path == "/healthz":
            return await self.app(scope, receive, secured)

        async def refuse(response):
            await response(scope, receive, secured)

        # another site (or another app on this machine) must not act as the user
        origin = request.headers.get("origin")
        if (request.method not in ("GET", "HEAD", "OPTIONS") and origin
                and urlsplit(origin).netloc != request.headers.get("host")):
            return await refuse(JSONResponse({"detail": "Cross-site request refused."}, 403))

        token = request.cookies.get(cookie_name(request))
        user = await anyio.to_thread.run_sync(
            session_user, token, limiter=_session_threads) if token else None
        scope.setdefault("state", {})["user"] = user
        if user is None and path not in PUBLIC_PATHS:
            if request.method == "GET" and "text/html" in request.headers.get("accept", ""):
                target = path + (f"?{request.url.query}" if request.url.query else "")
                return await refuse(RedirectResponse(
                    "/login" + ("" if target == "/" else "?next=" + quote(target, safe="")), 303))
            return await refuse(JSONResponse({"detail": "Please sign in."}, 401))
        if user and not limits.requests.allow(user["folder"]):
            return await refuse(JSONResponse(
                {"detail": "Too many requests. Please slow down."}, 429,
                headers={"Retry-After": "15"}))
        if user and user["role"] != "admin" and _under(path, ADMIN_PREFIXES):
            return await refuse(JSONResponse(
                {"detail": "Only the administrator can do this."}, 403))
        return await self.app(scope, receive, secured)
