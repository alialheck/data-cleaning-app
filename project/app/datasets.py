"""Uploaded datasets: registry (database), fingerprint, and a Parquet copy (L4).

A workbook is parsed once.  Reading Excel is slow (100,000 rows: 0.63 s); the
parsed table is kept as Parquet under the file's SHA-256, in the account's own
folder, and read back exactly (same columns, types and values: 0.01 s) by the
next profile or clean.  A CSV is not copied: Polars reads it about as fast as
Parquet (100,000 rows: 0.04 s), so a copy would cost more than it saves
(PARQUET_CSV=1 copies them too).  The upload itself is never changed or
replaced: it stays the original.

* one Parquet file per (account, fingerprint): the same file uploaded twice
  by one person is parsed and stored once; nothing is shared between accounts;
* bounded: PARQUET_MAX_MB per account, oldest-used removed first;
* the database row (``datasets``) holds owner, name, size, fingerprint, shape
  and column types - never the rows.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from pathlib import Path

import polars as pl
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import ROOT
from app.db import no_nul, transaction
from app.models import Dataset
from app.reader import read_dataset


def _int(name, default):
    try:
        return max(0, int(os.environ.get(name) or default))
    except ValueError:
        return default


def parquet_root() -> Path:
    return Path(os.environ.get("PARQUET_DIR") or ROOT / "data" / "parquet").resolve()


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def owner_of(path: Path) -> str:
    """uploads/<account folder>/<file>: the folder is the owner."""
    return Path(path).parent.name


_owner_of = owner_of


def _cached_paths(owner: str, digest: str) -> tuple[Path, Path]:
    folder = parquet_root() / owner
    return folder / f"{digest}.parquet", folder / f"{digest}.json"


def _store(owner, digest, df, warnings):
    """Write atomically: a reader never sees half a file."""
    data, meta = _cached_paths(owner, digest)
    data.parent.mkdir(parents=True, exist_ok=True)
    tmp = data.with_name(f".{secrets.token_hex(6)}.tmp")
    try:
        df.write_parquet(tmp, compression="zstd", statistics=False)
        os.replace(tmp, data)
        meta.write_text(json.dumps({"warnings": warnings}, ensure_ascii=False), encoding="utf-8")
    finally:
        tmp.unlink(missing_ok=True)
    _evict(data.parent)


def _evict(folder: Path):
    limit = _int("PARQUET_MAX_MB", 1024) * 1024 * 1024
    files = sorted(folder.glob("*.parquet"), key=lambda p: p.stat().st_atime)
    total = sum(p.stat().st_size for p in files)
    while files and total > limit:
        victim = files.pop(0)
        total -= victim.stat().st_size
        victim.unlink(missing_ok=True)
        victim.with_suffix(".json").unlink(missing_ok=True)


_SLOW_TO_PARSE = (".xlsx", ".xlsm", ".xls")


def _keeps_copy(path: Path) -> bool:
    return path.suffix.lower() in _SLOW_TO_PARSE or os.environ.get("PARQUET_CSV") == "1"


def read(path: Path, digest: str | None = None):
    """``(frame, warnings, fingerprint, from_parquet)`` for an upload."""
    path, owner = Path(path), _owner_of(path)
    digest = digest or fingerprint(path)
    if not _keeps_copy(path):
        df, warnings = read_dataset(path)
        return df, warnings, digest, False
    data, meta = _cached_paths(owner, digest)
    if data.is_file() and meta.is_file():
        try:
            df = pl.read_parquet(data)
            warnings = json.loads(meta.read_text(encoding="utf-8"))["warnings"]
            os.utime(data)                              # recently used: evicted last
            return df, warnings, digest, True
        except Exception:  # noqa: BLE001 - a damaged copy is just re-made
            data.unlink(missing_ok=True)
    df, warnings = read_dataset(path)
    _store(owner, digest, df, warnings)
    return df, warnings, digest, False


# --------------------------------------------------------------------------- #
# the registry
# --------------------------------------------------------------------------- #
def register(path: Path, digest: str, df: pl.DataFrame | None = None,
             shape: dict | None = None) -> int:
    """Record (or refresh) one upload; returns its dataset id.  ``shape``:
    rows / columns / schema when they are known without the frame."""
    path, owner = Path(path), _owner_of(path)
    now = time.time()
    values = {"owner": owner, "stored_name": path.name, "bytes": path.stat().st_size,
              "fingerprint": digest, "created": now, "last_used": now}
    if df is not None:
        values.update(rows=df.height, columns=df.width,
                      schema={c: str(t) for c, t in df.schema.items()})
    elif shape:
        values.update(rows=shape["rows"], columns=shape["columns"], schema=shape["schema"])
    values = no_nul(values)                             # column names come from the file
    with transaction("rules", owner=owner) as con:
        if con.pg:
            from sqlalchemy.dialects.postgresql import insert
        else:
            from sqlalchemy.dialects.sqlite import insert
        stmt = insert(Dataset).values(**values)
        keep = {k: stmt.excluded[k] for k in values if k not in ("owner", "stored_name", "created")}
        stmt = stmt.on_conflict_do_update(index_elements=["owner", "stored_name"], set_=keep)
        con.sa.execute(stmt)
        return con.sa.execute(sa.select(Dataset.id).where(
            Dataset.owner == owner, Dataset.stored_name == path.name)).scalar_one()


def lookup(path: Path) -> dict | None:
    """The registry row of an upload, if its size still matches."""
    path, owner = Path(path), _owner_of(path)
    with transaction("rules", write=False, owner=owner) as con, Session(con.sa) as orm:
        row = orm.scalars(sa.select(Dataset).where(
            Dataset.owner == owner, Dataset.stored_name == path.name)).first()
        if row is None or row.bytes != path.stat().st_size:
            return None
        return {"id": row.id, "fingerprint": row.fingerprint, "rows": row.rows}


def load(path: Path):
    """What profiling and cleaning read: ``(frame, warnings, info)``."""
    known = lookup(path)
    df, warnings, digest, hit = read(path, known["fingerprint"] if known else None)
    dataset_id = register(path, digest, df) if not known or known["rows"] is None else known["id"]
    return df, warnings, {"dataset_id": dataset_id, "fingerprint": digest, "parquet_hit": hit}


def forget(path: Path) -> None:
    """An upload was deleted: its registry row, and its Parquet copy unless
    another of the account's uploads is the same file."""
    path, owner = Path(path), _owner_of(path)
    with transaction("rules", owner=owner) as con:
        digest = con.sa.execute(sa.select(Dataset.fingerprint).where(
            Dataset.owner == owner, Dataset.stored_name == path.name)).scalar_one_or_none()
        con.sa.execute(sa.delete(Dataset).where(Dataset.owner == owner,
                                                Dataset.stored_name == path.name))
        still = digest and con.sa.execute(sa.select(sa.func.count()).where(
            Dataset.owner == owner, Dataset.fingerprint == digest)).scalar()
    if digest and not still:
        for p in _cached_paths(owner, digest):
            p.unlink(missing_ok=True)
