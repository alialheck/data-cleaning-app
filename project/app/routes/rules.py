"""Learned rules: everybody reviews their own; the administrator also looks after
the shared library and decides what enters it."""

from __future__ import annotations

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse

from app.etl import learning, rule_store
from app.etl.rules import RuleError
from app.limits import sandbox
from app.routes.common import templates

router = APIRouter()


def _me(request: Request) -> str:
    return request.state.user["folder"]


def _owners(request: Request) -> tuple[str, ...]:
    """Whose rules this person may change."""
    me = _me(request)
    return (me, rule_store.SHARED) if request.state.user["role"] == "admin" else (me,)


def _call(call, *args, **kwargs):
    try:
        return {"success": True, "result": call(*args, **kwargs)}
    except RuleError as exc:
        raise HTTPException(404 if str(exc).startswith("no such") else 400, str(exc)) from None


async def _tested(request: Request, call, *args, **kwargs):
    """Each test of a rule starts a process, so only a few run at a time."""
    return await sandbox.run(_me(request), lambda: _call(call, *args, **kwargs))


def _page(limit: int, offset: int, top: int = 200) -> tuple[int, int]:
    return max(1, min(limit, top)), max(0, offset)


@router.get("/rules", response_class=HTMLResponse)
def rules_page(request: Request):
    return templates.TemplateResponse(request, "rules.html")


def _admin(request: Request) -> bool:
    return request.state.user["role"] == "admin"


@router.get("/api/rules")
def list_rules(request: Request, limit: int = 50, offset: int = 0):
    admin = _admin(request)
    return {"rules": rule_store.list_rules(_me(request), *_page(limit, offset)),
            "stats": rule_store.stats(_me(request)), "admin": admin,
            "offers": rule_store.list_offers() if admin else [],
            # AI-written code of every account, without whose it is
            "code_reviews": rule_store.code_reviews() if admin else []}


@router.get("/api/rules/audit")
def rules_audit(request: Request, limit: int = 100, offset: int = 0):
    return {"audit": rule_store.audit_log(_me(request), *_page(limit, offset, 500))}


@router.get("/api/rules/activity")
def rules_activity(request: Request, limit: int = 30):
    """Recent AI requests, failed tests and rule failures (the dashboard)."""
    return {"activity": rule_store.activity(_me(request), _page(limit, 0, 100)[0])}


@router.post("/api/rules/learn")
def learn_now():
    """Retry queued issues (e.g. after Ollama was down)."""
    learning.start_background()
    return {"success": True}


@router.post("/api/rules/reconsider")
def reconsider_rules(request: Request):
    """Let the AI look again at values it had no answer for."""
    return _call(rule_store.reconsider, _me(request))


@router.post("/api/rules/{rule_id}/versions/{version}/approve")
async def approve_rule(request: Request, rule_id: int, version: int,
                       edits: dict[str, str] | None = Body(default=None, embed=True),
                       exclude: list[str] | None = Body(default=None, embed=True)):
    return await _tested(request, learning.approve, rule_id, version, edits=edits,
                         exclude=exclude or [], owners=_owners(request), admin=_admin(request))


@router.post("/api/admin/code-rules/{rule_id}/versions/{version}/{decision}")
async def decide_code_rule(request: Request, rule_id: int, version: int, decision: str):
    """The administrator decides on AI-written code, whoever's data it came from."""
    if not _admin(request) or decision not in ("approve", "reject"):
        raise HTTPException(404, "Not Found")
    if not any(r["id"] == rule_id and r["version"] == version
               for r in rule_store.code_reviews(500)):
        raise HTTPException(404, "no such code waiting for review")
    if decision == "reject":
        return await run_in_threadpool(_call, rule_store.reject, rule_id, version)
    return await _tested(request, learning.approve, rule_id, version, admin=True)


@router.post("/api/rules/{rule_id}/versions/{version}/reject")
def reject_rule(request: Request, rule_id: int, version: int):
    return _call(rule_store.reject, rule_id, version, owners=_owners(request))


@router.post("/api/rules/{rule_id}/rollback/{version}")
def rollback_rule(request: Request, rule_id: int, version: int):
    return _call(rule_store.rollback, rule_id, version, owners=_owners(request))


@router.post("/api/rules/{rule_id}/offer")
def offer_rule(request: Request, rule_id: int):
    """Offer a generic rule of yours to everyone.  Only the rule itself is shown
    to the administrator: not whose it is, nor the data it came from."""
    return _call(rule_store.offer, rule_id, _me(request))


@router.post("/api/rules/{rule_id}/{state}")
def toggle_rule(request: Request, rule_id: int, state: str):
    if state not in ("enable", "disable"):
        raise HTTPException(404, "Not Found")
    return _call(rule_store.set_enabled, rule_id, state == "enable", owners=_owners(request))


@router.post("/api/admin/offers/{offer_id}/{decision}")
async def decide_offer(request: Request, offer_id: int, decision: str):
    if decision == "approve":
        return await _tested(request, learning.approve_offer, offer_id)
    if decision == "reject":
        return await run_in_threadpool(_call, rule_store.close_offer, offer_id, "rejected")
    raise HTTPException(404, "Not Found")


@router.post("/api/corrections")
async def add_corrections(request: Request, column: str = Body(min_length=1, max_length=200),
                          corrections: dict[str, str] = Body(min_length=1, max_length=200)):
    """Teach a fix for your own files: {"column": "city", "corrections":
    {"Beruit": "Beirut"}}."""
    return await _tested(request, learning.add_corrections, column, corrections, _me(request))
