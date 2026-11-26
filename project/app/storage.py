"""Each account's private files: folders, names, atomic writes, quota."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from app.config import DATASET_DIR, MAX_USER_MB, MIN_FREE_DISK_MB, OUTPUT_DIR, UPLOAD_DIR
from app.locks import slot

for _folder in (UPLOAD_DIR, OUTPUT_DIR, DATASET_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

ARTIFACTS = ("cleaned_{stem}.csv", "cleaned_{stem}.xlsx", "audit_{stem}.csv",
             "changelog_{stem}.csv", "changes_{stem}.csv", "report_{stem}.json")
_MAX_STEM_BYTES = 180            # leaves room for "changelog_", " (99)" and ".csv"
_RESERVED = re.compile(r"(?i)^(con|prn|aux|nul|com\d|lpt\d)(\.|$)")
_FOLDER = re.compile(r"[0-9a-f]{16}")
_STALE_SECONDS = 24 * 3600


class StorageError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class Workspace(NamedTuple):
    """One account's private files."""
    folder: str
    uploads: Path
    outputs: Path
    settings: Path


def workspace(folder: str) -> Workspace:
    """The (created) private directories of an account's folder id."""
    if not isinstance(folder, str) or not _FOLDER.fullmatch(folder):
        raise ValueError("invalid folder")
    ws = Workspace(folder, UPLOAD_DIR / folder, OUTPUT_DIR / folder,
                   UPLOAD_DIR / folder / ".settings")
    ws.settings.mkdir(parents=True, exist_ok=True)
    ws.outputs.mkdir(parents=True, exist_ok=True)
    return ws


# --------------------------------------------------------------------------- #
# names
# --------------------------------------------------------------------------- #
def secure_name(filename: str | None) -> str | None:
    """Reduce a client-supplied filename to a bare name with no path parts."""
    # (not os.path: the answer must not depend on the system the server runs on)
    name = (filename or "").replace("\\", "/").rpartition("/")[2].strip()
    return None if not name or name in {".", ".."} or "\0" in name else name


def storable_name(filename: str | None) -> str | None:
    """A name that is safe on every system and to look at; None if unusable."""
    name = secure_name(filename)
    if name is None:
        return None
    # no control characters and no right-to-left overrides ("x\u202efdp.csv")
    name = "".join(ch for ch in unicodedata.normalize("NFC", name)
                   if unicodedata.category(ch) not in ("Cc", "Cf", "Cs"))
    name = re.sub(r'[<>:"|?*]', "_", name)
    stem, ext = os.path.splitext(name)
    stem = stem.strip(" .")
    if _RESERVED.match(stem + "."):
        stem = "_" + stem
    stem = stem.encode("utf-8")[:_MAX_STEM_BYTES].decode("utf-8", errors="ignore").strip(" .")
    return stem + ext.lower() if stem else None


def safe_path(directory: Path, filename: str) -> Path | None:
    """Resolve `filename` inside `directory`, or return None if it escapes."""
    name = secure_name(filename)
    if name is None or name.startswith("."):
        return None
    directory = Path(directory).resolve()
    try:
        target = (directory / name).resolve()
    except OSError:
        return None
    return target if target.parent == directory else None


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #
_naming = threading.Lock()


def _claim(directory: Path, name: str) -> Path:
    """Create an empty file under a free name ("data (2).csv").  The stem alone
    must be free too: reports are named after it, whatever the extension."""
    stem, ext = os.path.splitext(name)
    with _naming:
        taken = {p.stem.casefold() for p in directory.iterdir() if not p.name.startswith(".")}
        n = 1
        while True:
            candidate = stem if n == 1 else f"{stem} ({n})"
            if candidate.casefold() not in taken:
                try:
                    path = directory / (candidate + ext)
                    path.open("xb").close()
                    return path
                except FileExistsError:             # another process was faster
                    pass
            n += 1


@contextmanager
def incoming(ws: Workspace, name: str):
    """The temporary path of an upload; gone afterwards unless it was kept."""
    part = ws.uploads / f".{secrets.token_hex(8)}.part{os.path.splitext(name)[1]}"
    try:
        yield part
    finally:
        part.unlink(missing_ok=True)


def receive(stream, part: Path) -> int:
    with open(part, "wb") as out:
        shutil.copyfileobj(stream, out, 1024 * 1024)
        return out.tell()


def keep(ws: Workspace, name: str, part: Path) -> Path:
    """Give a complete upload its final name.  Two uploads with the same name are
    both kept, and nothing half-received is ever visible under a real name."""
    dest = _claim(ws.uploads, name)
    try:
        os.replace(part, dest)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return dest


@contextmanager
def staging(directory: Path):
    """A temporary sibling folder; whatever the block leaves in it is moved into
    ``directory`` at the end, each file in one step (never half-written)."""
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / f".tmp-{secrets.token_hex(8)}"
    temp.mkdir()
    try:
        yield temp
        for item in temp.iterdir():
            _replace(item, directory / item.name)
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def _replace(source: Path, dest: Path) -> None:
    for attempt in range(20):                # Windows refuses while a reader has it open
        try:
            return os.replace(source, dest)
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.05)


@contextmanager
def file_lock(path: Path):
    """One writer of a file's results at a time, over all processes here."""
    bucket = hashlib.sha256(str(path).encode("utf-8", "surrogatepass")).hexdigest()[:3]
    with slot(Path(tempfile.gettempdir()) / "data-cleaner-locks", bucket, wait=300) as free:
        if not free:
            raise StorageError(503, "This file is being cleaned already. Please try again.")
        yield


# --------------------------------------------------------------------------- #
# space, listing, deleting
# --------------------------------------------------------------------------- #
_measured: dict[str, tuple[float, int]] = {}       # folder -> (when, bytes)
_MEASURE_SECONDS = 60


def _used(ws: Workspace, incoming: int) -> int:
    """Bytes the account uses.  Walking the folders is slow on a shared drive, so
    it is done once a minute and what arrives in between is added up."""
    when, size = _measured.get(ws.folder, (0.0, 0))
    if time.monotonic() - when > _MEASURE_SECONDS or not when:
        size = sum(p.stat().st_size for d in (ws.uploads, ws.outputs)
                   for p in d.rglob("*") if p.is_file())
        when = time.monotonic()
    _measured[ws.folder] = (when, size + incoming)
    return size


def check_space(ws: Workspace, incoming: int) -> None:
    if shutil.disk_usage(UPLOAD_DIR).free < MIN_FREE_DISK_MB * 1024 ** 2 + incoming:
        raise StorageError(507, "The server is out of disk space. Please tell the administrator.")
    if MAX_USER_MB and _used(ws, incoming) + incoming > MAX_USER_MB * 1024 ** 2:
        _measured.pop(ws.folder, None)
        raise StorageError(413, f"Your storage is full ({MAX_USER_MB} MB). Delete files you no "
                                "longer need and try again.")


def list_files(ws: Workspace, limit: int, offset: int) -> list[dict]:
    """The account's uploads, newest first."""
    found = [(p, p.stat()) for p in ws.uploads.iterdir()
             if p.is_file() and not p.name.startswith(".")]
    found.sort(key=lambda f: -f[1].st_mtime)
    cleaned = {p.name for p in ws.outputs.glob("cleaned_*")}
    return [{"filename": p.name, "bytes": st.st_size, "uploaded": st.st_mtime,
             "cleaned": next((n for n in (f"cleaned_{p.stem}.csv", f"cleaned_{p.stem}.xlsx")
                              if n in cleaned), None)}
            for p, st in found[offset:offset + limit]]


def delete_file(ws: Workspace, path: Path) -> None:
    """Remove an upload and everything that was made from it."""
    with file_lock(path):
        for pattern in ARTIFACTS:
            (ws.outputs / pattern.format(stem=path.stem)).unlink(missing_ok=True)
        path.unlink(missing_ok=True)
    _measured.pop(ws.folder, None)


def sweep_leftovers() -> None:
    """Remove temporary files that an interrupted run left behind."""
    cutoff = time.time() - _STALE_SECONDS
    for root, pattern in ((UPLOAD_DIR, "*/.*.part*"), (OUTPUT_DIR, "*/.tmp-*")):
        for path in root.glob(pattern):
            try:
                if path.stat().st_mtime < cutoff:
                    shutil.rmtree(path) if path.is_dir() else path.unlink()
            except OSError:
                continue
