
import asyncio
import json
import logging
import os

from fastapi import (
    FastAPI, Request, File, Form, UploadFile, Body, HTTPException,
)
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.io import (
    ALLOWED_EXTENSIONS,
    BASE_DIR,
    OUTPUT_DIR,
    PREVIEW_ROWS,
    UPLOAD_DIR,
    OutputWriteError,
    clean_file_to_outputs,
    read_dataset,
    safe_path,
    secure_name,
    summarize_result,
)
from app.etl.clean import PipelineError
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


app = FastAPI(title="Data Cleaning App")

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app.mount(
    "/logo",
    StaticFiles(directory=str(BASE_DIR / "templates" / "logo")),
    name="logo",
)


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(
        "user.html",
        {"request": request}
    )


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):

    name = secure_name(file.filename)

    if name is None:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    extension = os.path.splitext(name)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a CSV or Excel file.",
        )

    file_location = safe_path(UPLOAD_DIR, name)

    if file_location is None:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    try:
        content = await file.read()

        with open(file_location, "wb") as f:
            f.write(content)

        df = read_dataset(file_location)

    except HTTPException:
        raise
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


@app.get("/profile/{filename}", response_class=HTMLResponse)
async def profile_file(request: Request, filename: str):

    file_location = safe_path(UPLOAD_DIR, filename)

    if file_location is None:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    if os.path.splitext(file_location.name)[1].lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a CSV or Excel file.",
        )

    if not file_location.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    try:
        df = read_dataset(file_location)
        _name, _preset_opts = detect_ruleset(df)
        profile = profile_dataset(df, _preset_opts)
        profile["preset"] = _name

    except HTTPException:
        raise
    except Exception:
        logger.exception("profile failed for %r", file_location.name)
        raise HTTPException(
            status_code=400, detail="Could not profile the file."
        )

    return templates.TemplateResponse(
        "profile.html",
        {
            "request": request,
            "profile": profile,
            "filename": file_location.name,
        },
    )


def _clean_one_http(file_location, options):
    """Shared body of /clean and /clean-batch: run the pipeline, map failures
    to HTTP status codes.  Returns the result dict from ``clean_file_to_outputs``.

    Every failure response body is a structured object so the UI can name the
    kind of error and, for a validation failure, list exactly which self-checks
    failed::

        {"error": <kind>, "message": <text>,
         "failed_checks": [{"check", "title", "detail"}, ...]}
    """
    try:
        return clean_file_to_outputs(file_location, options)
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
async def clean_file(filename: str, options: dict | None = Body(default=None)):

    file_location = safe_path(UPLOAD_DIR, filename)

    if file_location is None:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    extension = os.path.splitext(file_location.name)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a CSV or Excel file.",
        )

    if not file_location.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    result = _clean_one_http(file_location, options)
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
async def download_file(filename: str):

    file_path = safe_path(OUTPUT_DIR, filename)

    if file_path is None or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    return FileResponse(
        str(file_path),
        filename=file_path.name,
        media_type="application/octet-stream",
    )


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


async def _prepare_and_save_batch(files: list[UploadFile]):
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
        dest = safe_path(UPLOAD_DIR, name)
        if dest is None:
            raise HTTPException(
                status_code=400, detail=f"Invalid filename: {name!r}."
            )
        seen.add(name)
        prepared.append((name, dest, upload))

    saved = []
    for name, dest, upload in prepared:
        try:
            content = await upload.read()
            with open(dest, "wb") as out:
                out.write(content)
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
):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > BATCH_MAX_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files ({len(files)}); the limit is {BATCH_MAX_FILES}.",
        )

    parsed_options = _parse_options_form(options)
    saved = await _prepare_and_save_batch(files)

    semaphore = asyncio.Semaphore(BATCH_CONCURRENCY)

    async def _run(name, path):
        async with semaphore:
            try:
                result = await asyncio.to_thread(
                    clean_file_to_outputs, path, parsed_options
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
):
    _require_async()

    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    parsed_options = _parse_options_form(options)
    saved = await _prepare_and_save_batch(files)
    names = [name for name, _ in saved]

    job_id = _job_store(jobs.create_job, names, parsed_options)

    try:
        group(
            run_file_pipeline.s(job_id, name, parsed_options) for name in names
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
async def list_jobs(limit: int = 50):
    _require_async()
    return {"jobs": _job_store(jobs.list_jobs, limit=max(1, min(limit, 200)))}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    _require_async()
    job = _job_store(jobs.get_job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get("/jobs/{job_id}/download/{filename}")
async def download_job_file(job_id: str, filename: str):
    _require_async()
    job = _job_store(jobs.get_job, job_id)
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

    file_path = safe_path(OUTPUT_DIR, name)
    if file_path is None or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    return FileResponse(
        str(file_path),
        filename=file_path.name,
        media_type="application/octet-stream",
    )
