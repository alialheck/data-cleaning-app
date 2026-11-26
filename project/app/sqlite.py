"""The one way this app opens its SQLite databases (accounts, rule library)."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

_ready: set[Path] = set()
_preparing = threading.Lock()


def _write_ahead_log(con: sqlite3.Connection) -> None:
    """Readers never wait for a writer.  Switching needs the file for itself for a
    moment, and SQLite does not wait for that on its own."""
    for _ in range(100):
        try:
            con.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError:
            time.sleep(.05)


@contextmanager
def transaction(path: Path, prepare: Callable[[sqlite3.Connection], None], *, write: bool = True):
    """A short transaction on ``path``; ``prepare`` creates / upgrades the schema
    the first time this process opens it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        if path not in _ready:
            with _preparing:
                if path not in _ready:
                    _write_ahead_log(con)
                    prepare(con)
                    _ready.add(path)
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield con
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()
