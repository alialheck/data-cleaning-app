"""Approved accounts with ready sessions for the load test.  Run it next to the
TEST copy only:  AUTH_DB=/path/of/the/copy.db python tests/load/seed.py 500"""

import os
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if not os.environ.get("AUTH_DB"):
    raise SystemExit("Set AUTH_DB to the test copy's database first.")
from app import auth  # noqa: E402

count, now = int(sys.argv[1]), time.time()
hashed = auth.hash_password("load-Test-pass-1")
with auth._tx() as con:
    for i in range(count):
        con.execute("INSERT OR IGNORE INTO users(username, password, status, created, folder) "
                    "VALUES (?,?,'approved',?,?)", (f"load{i}", hashed, now, secrets.token_hex(8)))
        user = con.execute("SELECT id FROM users WHERE username=?", (f"load{i}",)).fetchone()["id"]
        con.execute("INSERT OR REPLACE INTO sessions VALUES (?,?,?)",
                    (auth._token_hash(f"session-{i}"), user, now + 86400))
print("seeded", count)
