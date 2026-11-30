"""One file at a time: upload -> profile -> clean -> download, and the user's own
files, history and age-range settings."""

from __future__ import annotations

import logging
import os

from fastapi import APIRouter, Body, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse

from app import datasets
from app.cache import cache, engine_version
from app.etl import learning, rule_store
from app.etl.profile import profile_dataset
from app.etl.rulesets import detect_ruleset
from app.etl.selfcheck import PipelineError
from app.groups import load_ranges
from app.pipeline import PREVIEW_ROWS, OutputWriteError, age_reference, clean_file_to_outputs
from app.reader import ALLOWED_EXTENSIONS, FileTooLarge, UnreadableFile
from app.routes.common import MyFiles, existing, run_heavy, templates
from app.storage import (
    StorageError,
    Workspace,
    check_space,
    delete_file,
    incoming,
    keep,
    list_files,
    receive,
    storable_name,
)

logger = logging.getLogger("data_cleaning_app")
router = APIRouter()


# --------------------------------------------------------------------------- #
# pages
# --------------------------------------------------------------------------- #
@router.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "user.html")


@router.get("/profile/{filename}", response_class=HTMLResponse)
def profile_page(request: Request, filename: str, ws: MyFiles):
    """The workflow page, opened on an already-uploaded file."""
    return templates.TemplateResponse(request, "user.html",
                                      {"filename": uploaded(ws, filename).name})


# --------------------------------------------------------------------------- #
# upload
# --------------------------------------------------------------------------- #
def upload_name(filename: str | None) -> str:
    name = storable_name(filename)
    if name is None:
        raise HTTPException(400, f"Invalid filename: {filename!r}.")
    if os.path.splitext(name)[1] not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Invalid file type: {name!r}. Please upload a CSV or Excel file.")
    return name


def uploaded(ws: Workspace, filename: str):
    path = existing(ws.uploads, filename)
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Invalid file type. Please upload a CSV or Excel file.")
    return path


def space_for(ws: Workspace, size: int) -> None:
    try:
        check_space(ws, size)
    except StorageError as exc:
        raise HTTPException(exc.status, exc.message) from None


def _look(path) -> dict:
    """Read an upload once, to know that it is a table (in a worker process).
    The parsed table is kept as Parquet, so profiling and cleaning do not parse
    the file again."""
    df, warnings, digest, _ = datasets.read(path)
    return {"rows": df.height, "columns": df.width, "warnings": warnings,
            "preview_rows": min(df.height, PREVIEW_ROWS), "data": df.head(PREVIEW_ROWS).to_dicts(),
            "fingerprint": digest, "schema": {c: str(t) for c, t in df.schema.items()}}


@router.post("/upload")
async def upload_file(ws: MyFiles, file: UploadFile = File(...)):
    name = upload_name(file.filename)
    await run_in_threadpool(space_for, ws, file.size or 0)
    with incoming(ws, name) as part:
        size = await run_in_threadpool(receive, file.file, part)
        try:
            seen = await run_heavy(ws, _look, part, size=size)
        except FileTooLarge as exc:
            raise HTTPException(413, str(exc)) from None
        except UnreadableFile as exc:
            raise HTTPException(400, f"Could not read the file. {exc}") from None
        except HTTPException:
            raise
        except Exception:
            logger.exception("upload could not be read")
            raise HTTPException(400, "Could not read the file.") from None
        path = await run_in_threadpool(keep, ws, name, part)
    digest, schema = seen.pop("fingerprint"), seen.pop("schema")
    await run_in_threadpool(datasets.register, path, digest, None,
                            {"rows": seen["rows"], "columns": seen["columns"], "schema": schema})
    return {"success": True, "filename": path.name, **seen}


# --------------------------------------------------------------------------- #
# profile
# --------------------------------------------------------------------------- #
PROFILE_TTL = 3600


def _profile(path) -> dict:
    """The profile of an upload: from the cache when this file (same fingerprint)
    was profiled by this engine before, else from its Parquet copy."""
    owner, known = datasets.owner_of(path), datasets.lookup(path)

    def compute():
        df, warnings, _ = datasets.load(path)
        preset, options = detect_ruleset(df)
        return {**profile_dataset(df, options), "preset": preset, "warnings": warnings}
    if known is None:
        return compute()
    return cache.get_or_compute("profile", owner, [known["fingerprint"], engine_version()],
                                compute, PROFILE_TTL)


@router.get("/api/profile/{filename}")
async def profile_data(request: Request, filename: str, ws: MyFiles):
    path = uploaded(ws, filename)
    try:
        return await run_heavy(ws, _profile, path, request=request, size=path.stat().st_size)
    except HTTPException:
        raise
    except Exception:
        logger.exception("profile failed")
        raise HTTPException(400, "Could not profile the file.") from None


# --------------------------------------------------------------------------- #
# clean
# --------------------------------------------------------------------------- #
def failure(exc: Exception) -> tuple[int, dict]:
    """(status, body) for a failed clean.  The body is structured, so the page can
    name the kind of error and list exactly which self-checks failed."""
    if isinstance(exc, PipelineError):
        return 500, {"error": "validation_failed",
                     "message": "Cleaning was aborted because the cleaned data failed the "
                                "pipeline's self-check. No output file was written.",
                     "failed_checks": getattr(exc, "failed_checks", [])}
    if isinstance(exc, OutputWriteError):
        return 500, {"error": "output_write_failed",
                     "message": "The data cleaned successfully, but the output file could not "
                                f"be written ({exc})."}
    if isinstance(exc, (UnreadableFile, FileTooLarge)):
        return 400, {"error": "read_or_clean_failed", "message": str(exc)}
    if isinstance(exc, ValueError):
        return 400, {"error": "bad_options", "message": str(exc)}
    if isinstance(exc, HTTPException):
        return exc.status_code, {"error": "busy" if exc.status_code == 503 else
                                 "read_or_clean_failed", "message": exc.detail}
    return 400, {"error": "read_or_clean_failed",
                 "message": "The file could not be read or cleaned. Check that it is a valid "
                            f"CSV/Excel file. ({type(exc).__name__})"}


def learn_later(result: dict) -> None:
    info = result["learning"]
    if info["mode"] == "background" and info["queued_for_ai"]:
        learning.start_background()


async def clean_one(path, options, ws: Workspace, request: Request | None = None) -> dict:
    result = await run_heavy(ws, clean_file_to_outputs, path, options, ws, request=request,
                             size=path.stat().st_size)
    learn_later(result)
    return result


@router.post("/clean/{filename}")
async def clean_file(request: Request, filename: str, ws: MyFiles,
                     options: dict | None = Body(default=None)):
    path = uploaded(ws, filename)
    await run_in_threadpool(space_for, ws, path.stat().st_size)
    try:
        return {"success": True, **await clean_one(path, options, ws, request)}
    except Exception as exc:  # noqa: BLE001 - mapped to a status below
        status, body = failure(exc)
        if status >= 500 and not isinstance(exc, HTTPException):
            logger.exception("clean failed")
        raise HTTPException(status, body, headers=getattr(exc, "headers", None)) from None


@router.get("/download/{filename}")
def download_file(filename: str, ws: MyFiles):
    path = existing(ws.outputs, filename)
    return FileResponse(str(path), filename=path.name, media_type="application/octet-stream")


# --------------------------------------------------------------------------- #
# the user's own files, history and settings
# --------------------------------------------------------------------------- #
@router.get("/api/files")
def my_uploads(ws: MyFiles, limit: int = 50, offset: int = 0):
    return {"files": list_files(ws, max(1, min(limit, 200)), max(0, offset))}


@router.delete("/api/files/{filename}")
def remove_upload(filename: str, ws: MyFiles):
    """Delete an upload and everything that was made from it."""
    path = uploaded(ws, filename)
    delete_file(ws, path)
    datasets.forget(path)
    return {"success": True}


@router.get("/api/history")
def my_history(ws: MyFiles, limit: int = 50, offset: int = 0):
    return {"runs": rule_store.history(ws.folder, max(1, min(limit, 200)), max(0, offset))}


def _ranges(ranges: list[dict]) -> list[dict]:
    return [{"label": r["label"], "lo": r["lo"], "hi": r["hi"]} for r in ranges]


@router.get("/groups")
def list_age_ranges(ws: MyFiles):
    """The age ranges used for this account's files."""
    source = age_reference(ws)
    return {"reference_file": source.name if source else None,
            "ranges": _ranges(load_ranges(source) if source else [])}


@router.post("/groups/reference")
def upload_age_reference(ws: MyFiles, file: UploadFile = File(...)):
    """Use your own age ranges (a plain .txt); other accounts keep theirs."""
    name = storable_name(file.filename)
    if name is None or os.path.splitext(name)[1] != ".txt":
        raise HTTPException(400, "Upload a .txt file.")
    with incoming(ws, name) as part:
        receive(file.file, part)
        ranges = load_ranges(part)
        if not ranges:
            raise HTTPException(400, "No age ranges found in that file (expected lines like "
                                     "'18-19', '0<5', '64+').")
        for old in ws.settings.glob("*.txt"):
            old.unlink(missing_ok=True)
        os.replace(part, ws.settings / name)
    return {"success": True, "reference_file": name, "ranges": _ranges(ranges)}
