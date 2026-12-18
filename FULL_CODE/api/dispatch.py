"""SAFFRON Dispatch on the website: /api/dispatch/...

The browser picks a week, region, store and team, never a phone number: the recipient always comes from FULL_CODE/.env
through whatsapp_agent.contact_manager. Nothing is sent without a POST from a person pressing Send. No token or secret
is ever returned.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from whatsapp_agent import data_adapter, dispatch
from whatsapp_agent.client import WhatsAppError
from whatsapp_agent.contact_manager import RecipientRefused

router = APIRouter(prefix="/api/dispatch")

ERROR_CODES = {"disabled": 409, "not_configured": 409, "refused": 403, "window_closed": 409, "token": 502, "not_allowed": 502,
               "rate_limit": 429, "rejected": 502, "network": 503, "uncertain": 504}


class Selection(BaseModel):
    week: str | None = Field(None, max_length=10)
    region: str | None = Field(None, max_length=80)
    store_id: str | None = Field(None, max_length=40)
    department: str | None = Field(None, max_length=60)


def _fail(exc: Exception):
    if isinstance(exc, WhatsAppError):
        raise HTTPException(ERROR_CODES.get(exc.kind, 502), str(exc), headers={"X-Dispatch-Error": exc.kind})
    if isinstance(exc, RecipientRefused):
        raise HTTPException(403, str(exc), headers={"X-Dispatch-Error": "refused"})
    if isinstance(exc, LookupError):
        raise HTTPException(404, str(exc).strip("'\""))
    if isinstance(exc, ValueError):
        raise HTTPException(422, str(exc))
    raise exc


@router.get("/status")
def status() -> dict:
    return dispatch.status()


@router.get("/options")
def options(week: str | None = None, region: str | None = None) -> dict:
    return data_adapter.options(week, region)


@router.post("/preview")
def preview(sel: Selection) -> dict:
    try:
        return dispatch.preview(sel.week, sel.region, sel.store_id, sel.department)
    except Exception as exc:
        _fail(exc)


@router.post("/send")
def send(sel: Selection) -> dict:
    try:
        return dispatch.create_and_send(sel.week, sel.region, sel.store_id, sel.department)
    except Exception as exc:
        _fail(exc)


@router.post("/test")
def test() -> dict:
    try:
        return dispatch.send_test()
    except Exception as exc:
        _fail(exc)


@router.get("/briefings")
def briefings() -> dict:
    return {"briefings": dispatch.briefings(), "activity": dispatch.activity()}


@router.post("/briefings/{briefing_id}/items/{item_no}/verify")
def verify(briefing_id: str, item_no: int) -> dict:
    try:
        return dispatch.verify(briefing_id, item_no)
    except Exception as exc:
        _fail(exc)


@router.post("/help/{request_id}/done")
def help_done(request_id: int) -> dict:
    return dispatch.close_help(request_id)
