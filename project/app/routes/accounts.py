"""Sign-in, access requests, administration, health."""

from __future__ import annotations

import shutil

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from app import auth, config, db, jobs, limits
from app.cache import cache
from app.etl import rule_store
from app.routes.common import templates

router = APIRouter()


def _address(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _checked(call, *args):
    try:
        return call(*args)
    except auth.AuthError as exc:
        raise HTTPException(exc.status, exc.message) from None


async def _password_work(request: Request, call, username, password):
    """Password hashing is slow on purpose: it waits for its own few threads, so
    a burst of sign-ins cannot hold up anybody who is already working."""
    address = _address(request)
    try:
        return await limits.signin.run(address, call, username, password, address)
    except auth.AuthError as exc:
        raise HTTPException(exc.status, exc.message) from None


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if request.state.user:
        return RedirectResponse("/", 303)
    return templates.TemplateResponse(request, "login.html")


@router.post("/api/auth/login")
async def login(request: Request, username: str = Body(), password: str = Body()):
    token = await _password_work(request, auth.login, username, password)
    response = JSONResponse({"success": True})
    response.set_cookie(auth.cookie_name(request), token, max_age=auth.SESSION_SECONDS,
                        httponly=True, samesite="lax", secure=request.url.scheme == "https")
    return response


@router.post("/api/auth/request")
async def request_access(request: Request, username: str = Body(), password: str = Body()):
    await _password_work(request, auth.request_access, username, password)
    return {"success": True}


@router.post("/api/auth/logout")
def logout(request: Request):
    auth.logout(request.cookies.get(auth.cookie_name(request)))
    response = JSONResponse({"success": True})
    response.delete_cookie(auth.cookie_name(request), httponly=True, samesite="lax",
                           secure=request.url.scheme == "https")
    return response


@router.get("/admin", response_class=HTMLResponse)
def admin_page(request: Request):
    return templates.TemplateResponse(request, "admin.html")


@router.get("/api/admin/users")
def admin_users(limit: int = 50, offset: int = 0):
    return {"users": auth.list_users(max(1, min(limit, 200)), max(0, offset)),
            "pending": auth.pending_count()}


@router.post("/api/admin/users/{user_id}/{action}")
def admin_decide(request: Request, user_id: int, action: str):
    if action not in auth.ACTIONS:
        raise HTTPException(404, "Not Found")
    _checked(auth.decide, user_id, action, request.state.user["username"])
    return {"success": True}


@router.get("/healthz")
def healthz():
    """For the container health check; says nothing about the system."""
    return {"status": "ok"}


@router.get("/api/admin/health")
def health():
    """What the administrator needs to see when something is slow."""
    def ok(call):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - this page reports failures
            return {"error": type(exc).__name__}

    return {
        "cleaning": {"running": limits.heavy.running, "waiting": limits.heavy.waiting,
                     "places": limits.heavy.slots},
        "redis": ok(jobs.queue_status),
        "accounts_waiting": ok(auth.pending_count),
        "ai_questions_open": ok(rule_store.open_issue_count),
        "disk_free_mb": shutil.disk_usage(config.UPLOAD_DIR).free // 1024 ** 2,
        # this process's view: hit rates per kind of entry, L1 size, Redis on/off
        "cache": ok(cache.stats),
        "database": ok(lambda: {"backend": db.engine("rules").dialect.name,
                                "pool": db.engine("rules").pool.status()}),
    }
