"""The webhook Meta calls with the manager's replies and with delivery receipts. It runs as its own small server, so
the Zenvo website can stay private on 127.0.0.1:8600 while only this is put on the internet (through a Cloudflare
Quick Tunnel during the demo):

    python FULL_CODE/whatsapp_agent/webhook_server.py          ->  http://127.0.0.1:8000/webhook
    cloudflared tunnel --url http://127.0.0.1:8000              ->  https://<random>.trycloudflare.com/webhook

GET  /webhook  Meta's one-time check: answers hub.challenge only if hub.verify_token matches WHATSAPP_VERIFY_TOKEN.
POST /webhook  Checks X-Hub-Signature-256 (HMAC-SHA256 of the raw body with WHATSAPP_APP_SECRET) before reading
               anything, saves each event once, answers 200 at once and handles the events afterwards.
GET  /health   For checking the tunnel; says nothing secret.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import sys
from pathlib import Path

FULL_CODE = Path(__file__).resolve().parents[1]
if str(FULL_CODE) not in sys.path:
    sys.path.insert(0, str(FULL_CODE))

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from whatsapp_agent import config
from whatsapp_agent import database as db
from whatsapp_agent.client import Client
from whatsapp_agent.message_handler import process_event

MAX_BODY = 1024 * 1024
log = logging.getLogger("saffron.webhook")

app = FastAPI(title="SAFFRON Dispatch webhook", docs_url=None, redoc_url=None, openapi_url=None)


def signature_ok(secret: str, body: bytes, header: str | None) -> bool:
    if not secret or not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header[7:])


def events(payload: dict, phone_number_id: str) -> list[tuple[str, str, str | None, str | None, dict]]:
    """(key, kind, wamid, sender, data) for every message and status in a webhook body meant for our number."""
    out = []
    if payload.get("object") != "whatsapp_business_account":
        return out
    for entry in payload.get("entry") or []:
        for change in entry.get("changes") or []:
            if change.get("field") != "messages":
                continue
            value = change.get("value") or {}
            if str((value.get("metadata") or {}).get("phone_number_id", "")) != phone_number_id:
                continue
            for m in value.get("messages") or []:
                if m.get("id"):
                    out.append((f"msg:{m['id']}", "message", m["id"], str(m.get("from", "")), m))
            for s in value.get("statuses") or []:
                if s.get("id") and s.get("status"):
                    out.append((f"status:{s['id']}:{s['status']}", "status", s["id"], None, s))
    return out


@app.get("/health")
def health() -> dict:
    cfg = config.load()
    return {"ok": True, "configured": not cfg.missing, "enabled": cfg.enabled}


@app.get("/webhook", response_class=PlainTextResponse)
def verify(mode: str = Query("", alias="hub.mode"), token: str = Query("", alias="hub.verify_token"),
           challenge: str = Query("", alias="hub.challenge")) -> str:
    cfg = config.load()
    if mode == "subscribe" and cfg.verify_token and hmac.compare_digest(token, cfg.verify_token) and challenge:
        return challenge
    raise HTTPException(403, "Verification failed.")


@app.post("/webhook")
async def receive(request: Request, background: BackgroundTasks) -> dict:
    body = await request.body()
    if len(body) > MAX_BODY:
        raise HTTPException(413, "Too large.")
    cfg = config.load()
    if not signature_ok(cfg.app_secret, body, request.headers.get("x-hub-signature-256")):
        log.warning("Refused a webhook call with a missing or wrong signature")
        raise HTTPException(403, "Bad signature.")
    try:
        payload = json.loads(body)
    except ValueError:
        raise HTTPException(400, "Not JSON.")
    fresh = []
    with db.connect() as con:
        for key, kind, wamid, sender, data in events(payload, cfg.phone_number_id):
            if db.store_event(con, key, kind, wamid, sender, data):
                fresh.append(key)
    if fresh:
        background.add_task(handle, fresh)
    return {"ok": True}


def handle(keys: list[str]) -> None:
    cfg = config.load()
    client = Client(cfg)
    for key in keys:
        process_event(key, cfg, client)


if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="SAFFRON Dispatch webhook (put this, not the website, behind the tunnel)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from whatsapp_agent import scheduler
    scheduler.start_if_enabled()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info", access_log=False)
