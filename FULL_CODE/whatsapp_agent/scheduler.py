"""Optional weekly briefing, off unless WHATSAPP_SCHEDULER_ENABLED=true. It runs inside the webhook server, once a
week at WHATSAPP_REPORT_DAY / WHATSAPP_REPORT_HOUR (WHATSAPP_TIMEZONE), for WHATSAPP_SCHEDULE_STORE and
WHATSAPP_SCHEDULE_DEPARTMENT, using the latest week. It sends only to the allowed recipient and only while the 24-hour
window is open; otherwise it records that it skipped. Each week is sent at most once.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime
from zoneinfo import ZoneInfo

from voice.assistant import setting
from whatsapp_agent import config
from whatsapp_agent import database as db

log = logging.getLogger("saffron.scheduler")
CHECK_SECONDS = 60
_stop = threading.Event()


def due(cfg: config.Settings, now: datetime) -> str | None:
    """The run key (ISO week) when a run is due now, else None."""
    if now.strftime("%a").lower()[:3] != cfg.report_day or now.hour != cfg.report_hour:
        return None
    year, week, _ = now.isocalendar()
    return f"{year}-W{week:02d}"


def run_once(key: str) -> str:
    from whatsapp_agent import dispatch
    from whatsapp_agent.client import WhatsAppError

    with db.connect() as con:
        if db.one(con, "SELECT 1 FROM audit_events WHERE kind IN ('scheduled_sent', 'scheduled_skipped') AND detail LIKE ?", f"{key}%"):
            return "already"
    store = setting("WHATSAPP_SCHEDULE_STORE") or None
    team = setting("WHATSAPP_SCHEDULE_DEPARTMENT") or None
    try:
        dispatch.create_and_send(None, None, store, team)
        kind, detail = "scheduled_sent", f"{key}: weekly briefing sent"
    except (WhatsAppError, LookupError, Exception) as exc:   # never crash the webhook server
        kind, detail = "scheduled_skipped", f"{key}: {exc}"
    with db.connect() as con:
        db.audit(con, kind, detail)
    return kind


def _loop() -> None:
    while not _stop.wait(CHECK_SECONDS):
        cfg = config.load()
        if not cfg.scheduler_enabled:
            continue
        try:
            key = due(cfg, datetime.now(ZoneInfo(cfg.timezone)))
        except Exception:
            key = None
        if key:
            log.info("Weekly briefing: %s", run_once(key))


def start_if_enabled() -> bool:
    if not config.load().scheduler_enabled:
        return False
    threading.Thread(target=_loop, name="saffron-scheduler", daemon=True).start()
    return True
