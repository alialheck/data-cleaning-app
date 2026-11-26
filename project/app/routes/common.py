"""What every route module needs: templates, the user's workspace, the heavy gate."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.templating import Jinja2Templates

from app.config import MAX_UPLOAD_MB, ROOT
from app.limits import busy, heavy
from app.storage import StorageError, Workspace, safe_path, workspace
from app.workers import WorkerDied, WorkerTimeout

templates = Jinja2Templates(directory=str(ROOT / "templates"))
templates.env.globals["max_upload_mb"] = MAX_UPLOAD_MB


def my_files(request: Request) -> Workspace:
    return workspace(request.state.user["folder"])


MyFiles = Annotated[Workspace, Depends(my_files)]


async def run_heavy(ws: Workspace, fn, *args, request: Request | None = None, size: int = 0):
    """Run CPU- / memory-heavy work when it is this user's turn."""
    async def still_wanted() -> bool:
        return request is None or not await request.is_disconnected()

    try:
        return await heavy.run(ws.folder, fn, *args, still_wanted=still_wanted, size=size)
    except WorkerDied:
        raise HTTPException(507, "The file needed more memory than the server has. "
                                 "Try a smaller file.") from None
    except WorkerTimeout:
        raise HTTPException(504, "The file took too long to process. Try a smaller file.") from None
    except StorageError as exc:
        raise busy(exc.message) if exc.status == 503 else HTTPException(exc.status, exc.message)


def existing(directory, filename: str, missing: str = "File not found."):
    """The path of one of the user's files, or 404."""
    path = safe_path(directory, filename)
    if path is None or not path.is_file():
        raise HTTPException(404, missing)
    return path
