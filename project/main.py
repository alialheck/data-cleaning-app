
import asyncio
import json
import logging
import os
import secrets
import shutil
from contextlib import asynccontextmanager

from fastapi import (
    FastAPI, Request, File, Form, UploadFile, Body, Depends, HTTPException,
)
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import auth
from app.io import (
    ALLOWED_EXTENSIONS,
    BASE_DIR,
    PREVIEW_ROWS,
    FileTooLarge,
    OutputWriteError,
    Workspace,
    clean_file_to_outputs,
    read_dataset,
    safe_path,
    secure_name,
    summarize_result,
    workspace,
)
from app.limits import MAX_UPLOAD_MB, BodyLimit
from app.etl.clean import PipelineError
from app.etl import learning, rule_store
from app.etl.rules import RuleError
from app.etl.profile import profile_dataset
from app.etl.rulesets import detect_ruleset

try:
    from celery import group
    from redis.exceptions import RedisError
    from app import jobs
    from app.tasks import run_file_pipeline

    _ASYNC_IMPORT_ERROR = None
except ImportError as exc:                    
    group = None
    RedisError = ()                            
    jobs = None
    run_file_pipeline = None
    _ASYNC_IMPORT_ERROR = str(exc)


logger = logging.getLogger("data_cleaning_app")


BATCH_MAX_FILES = int(os.environ.get("CLEAN_BATCH_MAX_FILES", "50"))
BATCH_CONCURRENCY = int(
    os.environ.get("CLEAN_BATCH_CONCURRENCY", str(min(os.cpu_count() or 4, 8)))
)


@asynccontextmanager
async def lifespan(_app):
    await asyncio.to_thread(auth.sync_admin)
    yield


app = FastAPI(title="Data Cleaning App", lifespan=lifespan)
app.add_middleware(BodyLimit)
app.add_middleware(auth.AuthGuard)       # outermost: sign-in before any body is read

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
templates.env.globals["max_upload_mb"] = MAX_UPLOAD_MB

# stylesheet, scripts and fonts - bundled, so pages never call another server
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "templates" / "static")),
    name="static",
)
app.mount(
    "/logo",
    StaticFiles(directory=str(BASE_DIR / "templates" / "logo")),
    name="logo",
)


# --------------------------------------------------------------------------- #
# Sign-in, access requests, administration
# --------------------------------------------------------------------------- #
def _auth_call(call, *args):
    try:
        return call(*args)
    except auth.AuthError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message)


def _address(request):
    return request.client.host if request.client else "unknown"


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if request.state.user:
        return RedirectResponse("/", 303)
    return templates.TemplateResponse(request, "login.html")


@app.post("/api/auth/login")
def login(request: Request, username: str = Body(), password: str = Body()):
    token = _auth_call(auth.login, username, password, _address(request))
    response = JSONResponse({"success": True})
    response.set_cookie(auth.cookie_name(request), token, max_age=auth.SESSION_SECONDS,
                        httponly=True, samesite="lax", secure=request.url.scheme == "https")
    return response


@app.post("/api/auth/request")
def request_access(request: Request, username: str = Body(), password: str = Body()):
    _auth_call(auth.request_access, username, password, _address(request))
    return {"success": True}


@app.post("/api/auth/logout")
def logout(request: Request):
    auth.logout(request.cookies.get(auth.cookie_name(request)))
    response = JSONResponse({"success": True})
    response.delete_cookie(auth.cookie_name(request), httponly=True, samesite="lax",
                           secure=request.url.scheme == "https")
    return response


@app.get("/admin", response_class=HTMLResponse)
def admin_page(request: Request):
    return templates.TemplateResponse(request, "admin.html")


@app.get("/api/admin/users")
def admin_users(limit: int = 50, offset: int = 0):
    return {"users": auth.list_users(max(1, min(limit, 200)), max(0, offset)),
            "pending": auth.pending_count()}


@app.post("/api/admin/users/{user_id}/{action}")
def admin_decide(request: Request, user_id: int, action: str):
    if action not in auth.ACTIONS:
        raise HTTPException(status_code=404, detail="Not Found")
    _auth_call(auth.decide, user_id, action, request.state.user["username"])
    return {"success": True}


# --------------------------------------------------------------------------- #
# Files: every account works in its own private directories
# --------------------------------------------------------------------------- #
def my_files(request: Request) -> Workspace:
    return workspace(request.state.user["folder"])


def _save_upload(upload, dest, check=None):
    """Stream an upload to disk.  It replaces an earlier file of the same name
    only once it is complete (and ``check`` could read it)."""
    part = dest.with_name(f".{secrets.token_hex(6)}.part{dest.suffix}")
    try:
        with open(part, "wb") as out:
            shutil.copyfileobj(upload.file, out, 1024 * 1024)
        result = check(part) if check else None
        os.replace(part, dest)
        return result
    finally:
        part.unlink(missing_ok=True)


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(
        request,
        "user.html",
    )


@app.post("/upload")
def upload_file(file: UploadFile = File(...), ws: Workspace = Depends(my_files)):
    # plain ``def``: saving + reading a large file must not hold up other users

    name = secure_name(file.filename)

    if name is None:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    extension = os.path.splitext(name)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a CSV or Excel file.",
        )

    file_location = safe_path(ws.uploads, name)

    if file_location is None:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    try:
        df = _save_upload(file, file_location, read_dataset)
    except FileTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except Exception:
        logger.exception("upload failed for %r", name)
        raise HTTPException(status_code=400, detail="Could not read the file.")

    return {
        "success": True,
        "filename": name,
        "rows": df.height,
        "columns": df.width,
        "preview_rows": min(df.height, PREVIEW_ROWS),
        "data": df.head(PREVIEW_ROWS).to_dicts(),
    }


def _uploaded_file(ws, filename):
    """The path of one of the user's uploads, or the matching HTTP error."""
    file_location = safe_path(ws.uploads, filename)

    if file_location is None:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    if os.path.splitext(file_location.name)[1].lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a CSV or Excel file.",
        )

    if not file_location.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    return file_location


@app.get("/profile/{filename}", response_class=HTMLResponse)
def profile_file(request: Request, filename: str, ws: Workspace = Depends(my_files)):
    """The workflow page, opened on an already-uploaded file."""
    return templates.TemplateResponse(
        request, "user.html", {"filename": _uploaded_file(ws, filename).name}
    )


@app.get("/api/profile/{filename}")
def profile_data(filename: str, ws: Workspace = Depends(my_files)):
    # plain ``def``: reading + profiling is CPU-bound, so it runs in the threadpool
    file_location = _uploaded_file(ws, filename)

    try:
        df = read_dataset(file_location)
        _name, _preset_opts = detect_ruleset(df)
        profile = profile_dataset(df, _preset_opts)
        profile["preset"] = _name
    except Exception:
        logger.exception("profile failed for %r", file_location.name)
        raise HTTPException(
            status_code=400, detail="Could not profile the file."
        )

    return profile


def _learn_later(result):
    info = result["learning"]
    if info["mode"] == "background" and info["queued_for_ai"]:
        learning.start_background()


def _clean_one_http(file_location, options, output_dir):
    """Shared body of /clean and /clean-batch: run the pipeline, map failures
    to HTTP status codes.  Returns the result dict from ``clean_file_to_outputs``.

    Every failure response body is a structured object so the UI can name the
    kind of error and, for a validation failure, list exactly which self-checks
    failed::

        {"error": <kind>, "message": <text>,
         "failed_checks": [{"check", "title", "detail"}, ...]}
    """
    try:
        result = clean_file_to_outputs(file_location, options, output_dir)
        _learn_later(result)
        return result
    except PipelineError as e:
        logger.exception("pipeline self-check failed for %r",
                         file_location.name)
        raise HTTPException(
            status_code=500,
            detail={
                "error": "validation_failed",
                "message": (
                    "Cleaning was aborted because the cleaned data failed the "
                    "pipeline's self-check. No output file was written."
                ),
                "failed_checks": getattr(e, "failed_checks", []),
            },
        )
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail={"error": "bad_options", "message": str(e)},
        )
    except OutputWriteError as e:
        logger.exception(
            "writing cleaned output failed for %r", file_location.name)
        raise HTTPException(
            status_code=500,
            detail={
                "error": "output_write_failed",
                "message": (
                    "The data cleaned successfully, but the output file could "
                    f"not be written ({e})."
                ),
            },
        )
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 - surfaced to the client as a 400
        logger.exception("clean failed for %r", file_location.name)
        raise HTTPException(
            status_code=400,
            detail={
                "error": "read_or_clean_failed",
                "message": (
                    "The file could not be read or cleaned. Check that it is a "
                    f"valid CSV/Excel file. ({type(e).__name__})"
                ),
            },
        )


@app.post("/clean/{filename}")
async def clean_file(filename: str, options: dict | None = Body(default=None),
                     ws: Workspace = Depends(my_files)):

    file_location = _uploaded_file(ws, filename)

    # off the event loop: cleaning is CPU-bound and can take seconds
    result = await asyncio.to_thread(_clean_one_http, file_location, options, ws.outputs)
    return {"success": True, **result}


# --------------------------------------------------------------------------- #
# Age-grouping reference file (drives the "Age grouping" UI option)
# --------------------------------------------------------------------------- #
@app.get("/groups")
async def list_age_ranges():
    """The age ranges parsed from the reference text file in dataset/."""
    from app.groups import load_ranges, reference_file
    from app.io import DATASET_DIR

    ref = reference_file(DATASET_DIR)
    return {
        "reference_file": ref.name if ref else None,
        "ranges": [
            {"label": r["label"], "lo": r["lo"], "hi": r["hi"]}
            for r in load_ranges(DATASET_DIR)
        ],
    }


@app.post("/groups/reference")
async def upload_age_reference(file: UploadFile = File(...)):
    """Replace the age-range reference file (a plain .txt)."""
    from app.groups import load_ranges
    from app.io import DATASET_DIR

    name = secure_name(file.filename)
    if name is None or os.path.splitext(name)[1].lower() != ".txt":
        raise HTTPException(status_code=400, detail="Upload a .txt file.")

    dest = safe_path(DATASET_DIR, name)
    if dest is None:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    try:
        dest.write_bytes(await file.read())
    except Exception:
        logger.exception("could not save age reference %r", name)
        raise HTTPException(status_code=400, detail="Could not save the file.")

    ranges = load_ranges(dest)
    if not ranges:
        raise HTTPException(
            status_code=400,
            detail="No age ranges found in that file (expected lines like "
                   "'18-19', '0<5', '64+').",
        )
    return {"success": True, "reference_file": name,
            "ranges": [{"label": r["label"], "lo": r["lo"], "hi": r["hi"]}
                       for r in ranges]}


@app.get("/download/{filename}")
async def download_file(filename: str, ws: Workspace = Depends(my_files)):

    file_path = safe_path(ws.outputs, filename)

    if file_path is None or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    return FileResponse(
        str(file_path),
        filename=file_path.name,
        media_type="application/octet-stream",
    )


# --------------------------------------------------------------------------- #
# Learned rules: review, corrections, rollback.  Plain ``def`` endpoints, so
# SQLite and sandbox work runs in the threadpool.
# --------------------------------------------------------------------------- #
def _rule_call(call, *args, **kwargs):
    try:
        return {"success": True, "result": call(*args, **kwargs)}
    except RuleError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/rules", response_class=HTMLResponse)
def rules_page(request: Request):
    return templates.TemplateResponse(request, "rules.html")


@app.get("/api/rules")
def list_rules(limit: int = 50, offset: int = 0):
    return {"rules": rule_store.list_rules(max(1, min(limit, 200)), max(0, offset)),
            "stats": rule_store.stats()}


@app.get("/api/rules/audit")
def rules_audit(limit: int = 100, offset: int = 0):
    return {"audit": rule_store.audit_log(max(1, min(limit, 500)), max(0, offset))}


@app.post("/api/rules/learn")
def learn_now():
    """Retry queued issues (e.g. after Ollama was down)."""
    learning.start_background()
    return {"success": True}


@app.post("/api/rules/reconsider")
def reconsider_rules():
    """Let the AI look again at values it had no answer for."""
    return _rule_call(rule_store.reconsider)


@app.post("/api/rules/{rule_id}/versions/{version}/approve")
def approve_rule(rule_id: int, version: int,
                 edits: dict[str, str] | None = Body(default=None, embed=True),
                 exclude: list[str] | None = Body(default=None, embed=True)):
    return _rule_call(learning.approve, rule_id, version,
                      edits=edits, exclude=exclude or [])


@app.post("/api/rules/{rule_id}/versions/{version}/reject")
def reject_rule(rule_id: int, version: int):
    return _rule_call(rule_store.reject, rule_id, version)


@app.post("/api/rules/{rule_id}/rollback/{version}")
def rollback_rule(rule_id: int, version: int):
    return _rule_call(rule_store.rollback, rule_id, version)


@app.post("/api/rules/{rule_id}/{state}")
def toggle_rule(rule_id: int, state: str):
    if state not in ("enable", "disable"):
        raise HTTPException(status_code=404, detail="Not Found")
    return _rule_call(rule_store.set_enabled, rule_id, state == "enable")


@app.post("/api/corrections")
def add_corrections(column: str = Body(min_length=1, max_length=200),
                    corrections: dict[str, str] = Body(min_length=1, max_length=200)):
    """Teach a fix: {"column": "city", "corrections": {"Beruit": "Beirut"}}."""
    return _rule_call(learning.add_corrections, column, corrections)


def _parse_options_form(options: str | None):
    if not options:
        return None
    try:
        parsed = json.loads(options)
    except ValueError:
        raise HTTPException(
            status_code=400, detail="`options` must be valid JSON.")
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=400, detail="`options` must be a JSON object."
        )
    return parsed


async def _prepare_and_save_batch(files: list[UploadFile], ws: Workspace):
    """Validate every upload, then save them all.  Rejects the whole batch on
    any bad name / type / in-batch duplicate.  Returns ``[(name, Path), ...]``.
    """
    prepared, seen = [], set()
    for upload in files:
        name = secure_name(upload.filename)
        if name is None:
            raise HTTPException(
                status_code=400, detail=f"Invalid filename: {upload.filename!r}."
            )
        if os.path.splitext(name)[1].lower() not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type: {name!r}. Upload CSV or Excel files.",
            )
        if name in seen:
            raise HTTPException(
                status_code=400,
                detail=f"Duplicate filename in this batch: {name!r}.",
            )
        dest = safe_path(ws.uploads, name)
        if dest is None:
            raise HTTPException(
                status_code=400, detail=f"Invalid filename: {name!r}."
            )
        seen.add(name)
        prepared.append((name, dest, upload))

    saved = []
    for name, dest, upload in prepared:
        try:
            await asyncio.to_thread(_save_upload, upload, dest)
        except Exception:
            logger.exception("failed saving %r for a batch", name)
            raise HTTPException(
                status_code=400, detail=f"Could not save {name!r}."
            )
        saved.append((name, dest))
    return saved



@app.post("/clean-batch")
async def clean_batch(
    files: list[UploadFile] = File(...),
    options: str | None = Form(default=None),
    ws: Workspace = Depends(my_files),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > BATCH_MAX_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files ({len(files)}); the limit is {BATCH_MAX_FILES}.",
        )

    parsed_options = _parse_options_form(options)
    saved = await _prepare_and_save_batch(files, ws)

    semaphore = asyncio.Semaphore(BATCH_CONCURRENCY)

    async def _run(name, path):
        async with semaphore:
            try:
                result = await asyncio.to_thread(
                    clean_file_to_outputs, path, parsed_options, ws.outputs
                )
            except PipelineError as exc:
                return {"source": name, "status": "failed",
                        "error": "validation_failed",
                        "message": "The cleaned data failed the pipeline "
                                   "self-check; no output written.",
                        "failed_checks": getattr(exc, "failed_checks", [])}
            except ValueError as exc:
                return {"source": name, "status": "failed",
                        "error": "bad_options", "message": str(exc)}
            except OutputWriteError as exc:
                return {"source": name, "status": "failed",
                        "error": "output_write_failed",
                        "message": f"could not write output: {exc}"}
            except Exception as exc: 
                logger.exception("clean-batch failed for %r", name)
                return {"source": name, "status": "failed",
                        "error": "read_or_clean_failed",
                        "message": f"{type(exc).__name__}: {exc}"}

        _learn_later(result)
        summary = summarize_result(name, result)
        summary["status"] = "done"
        summary["preview"] = result["preview"]
        return summary

    results = await asyncio.gather(*(_run(n, p) for n, p in saved))
    succeeded = sum(1 for r in results if r["status"] == "done")

    return {
        "success": True,
        "total": len(results),
        "succeeded": succeeded,
        "failed": len(results) - succeeded,
        "concurrency": BATCH_CONCURRENCY,
        "results": results,
    }



def _require_async():
    if _ASYNC_IMPORT_ERROR is not None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Async job processing is unavailable ({_ASYNC_IMPORT_ERROR}). "
                "Install celery + redis in this environment, or run the Docker "
                "Compose stack. The synchronous /clean-batch endpoint needs no "
                "extra services."
            ),
        )


def _job_store(call, *args, **kwargs):
    """Run a jobs.* call; turn a Redis outage into a clean 503 (not a 500)."""
    try:
        return call(*args, **kwargs)
    except RedisError as exc:                
        raise HTTPException(
            status_code=503,
            detail=f"The job store (Redis) is unavailable: {exc}",
        )


@app.post("/jobs")
async def create_job(
    files: list[UploadFile] = File(...),
    options: str | None = Form(default=None),
    ws: Workspace = Depends(my_files),
):
    _require_async()

    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    parsed_options = _parse_options_form(options)
    saved = await _prepare_and_save_batch(files, ws)
    names = [name for name, _ in saved]

    job_id = _job_store(jobs.create_job, ws.folder, names, parsed_options)

    try:
        group(
            run_file_pipeline.s(job_id, ws.folder, name, parsed_options) for name in names
        ).apply_async()
    except Exception:
        logger.exception("could not enqueue pipelines for job %s", job_id)
        raise HTTPException(
            status_code=503,
            detail=f"Job {job_id} was created but its pipelines could not be "
            f"queued (message broker unavailable).",
        )

    return {
        "success": True,
        "job_id": job_id,
        "files": names,
        "status": "pending",
        "status_url": f"/jobs/{job_id}",
    }


@app.get("/jobs")
async def list_jobs(limit: int = 50, ws: Workspace = Depends(my_files)):
    _require_async()
    return {"jobs": _job_store(jobs.list_jobs, ws.folder, limit=max(1, min(limit, 200)))}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str, ws: Workspace = Depends(my_files)):
    _require_async()
    job = _job_store(jobs.get_job, ws.folder, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get("/jobs/{job_id}/download/{filename}")
async def download_job_file(job_id: str, filename: str,
                            ws: Workspace = Depends(my_files)):
    _require_async()
    job = _job_store(jobs.get_job, ws.folder, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    allowed = set()
    for file_entry in job["files"]:
        artifacts = (file_entry.get("summary") or {}).get("artifacts") or {}
        allowed.update(artifacts.values())

    name = secure_name(filename)
    if name is None or name not in allowed:
        raise HTTPException(
            status_code=404,
            detail="That file is not an output of this job (or it is not ready yet).",
        )

    file_path = safe_path(ws.outputs, name)
    if file_path is None or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    return FileResponse(
        str(file_path),
        filename=file_path.name,
        media_type="application/octet-stream",
    )
