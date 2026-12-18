"""The actions the website and the scheduler use: preview, create-and-send, test message, status. One place, so both
follow the same recipient rules and the same records.
"""
from __future__ import annotations

from whatsapp_agent import briefing_generator as bg
from whatsapp_agent import config, data_adapter
from whatsapp_agent import database as db
from whatsapp_agent.client import Client, WhatsAppError
from whatsapp_agent.contact_manager import recipient
from whatsapp_agent.message_handler import deliver_briefing


def preview(week: str | None, region: str | None, store_id: str | None, department: str | None) -> dict:
    b = bg.build(week, region, store_id, department)
    return {"briefing": b, "body": bg.briefing_body(b), "text": bg.briefing_text(b),
            "buttons": ["Acknowledge", *(["View Evidence"] if b["items"] else []), "Need Help"]}


def create_and_send(week: str | None, region: str | None, store_id: str | None, department: str | None, *, client: Client | None = None) -> dict:
    cfg = config.load()
    client = client or Client(cfg)
    client._ready()
    number = recipient(cfg)
    b = bg.build(week, region, store_id, department)
    with db.connect() as con:
        if not db.window(con, number)["open"]:
            raise WhatsAppError("window_closed", config.WINDOW_CLOSED)
        # A new briefing for the same store and team replaces the old one, so its buttons stop working.
        con.execute("UPDATE briefings SET closed = 1 WHERE recipient = ? AND closed = 0 AND COALESCE(store_id, '') = ? AND department = ?",
                    (number, store_id or "", b["department"]))
        db.save_briefing(con, b, number)
    wamid = deliver_briefing(client, b["id"])
    return {"briefing_id": b["id"], "wamid": wamid}


def send_test(*, client: Client | None = None) -> dict:
    """hello_world is pre-approved on Meta test numbers, so it works even before the manager has written in."""
    cfg = config.load()
    client = client or Client(cfg)
    return {"wamid": client.template("hello_world", "en_US", kind="test")}


def status() -> dict:
    cfg = config.load()
    out = cfg.public()
    out["dataset"] = data_adapter.dataset()
    with db.connect() as con:
        number = recipient(cfg) if (cfg.demo_number if cfg.demo_mode else cfg.allowed_numbers) else None
        out["window"] = db.window(con, number) if number else {"open": False, "last_inbound_at": None, "closes_at": None}
        out["opted_out"] = bool(db.conversation(con, number)["opted_out"]) if number else False
        last = db.one(con, "SELECT at FROM audit_events WHERE kind = 'message_received' ORDER BY id DESC LIMIT 1")
        out["last_message_at"] = last["at"] if last else None
        hook = db.one(con, "SELECT received_at FROM incoming_events ORDER BY received_at DESC LIMIT 1")
        out["last_webhook_at"] = hook["received_at"] if hook else None
    from whatsapp_agent import voice_processor
    out["voice"] = voice_processor.status()
    return out


def briefings(limit: int = 20) -> list[dict]:
    with db.connect() as con:
        rows = db.rows(con, "SELECT id, created_at, week, store_name, department, status, acknowledged_at, closed, dataset_version "
                            "FROM briefings ORDER BY created_at DESC, rowid DESC LIMIT ?", limit)
        current = data_adapter.dataset()["version"]
        for r in rows:
            r["items"] = db.items(con, r["id"])
            r["messages"] = db.rows(con, "SELECT kind, status, error, created_at, updated_at FROM outgoing_messages WHERE briefing_id = ? ORDER BY id", r["id"])
            r["stale"] = r["dataset_version"] != current
            r["help"] = db.rows(con, "SELECT id, item_no, text, status, created_at FROM assistance_requests WHERE briefing_id = ? ORDER BY id", r["id"])
    return rows


def activity(limit: int = 40) -> list[dict]:
    with db.connect() as con:
        return db.rows(con, "SELECT at, briefing_id, kind, detail FROM audit_events ORDER BY id DESC LIMIT ?", limit)


def verify(briefing_id: str, item_no: int) -> dict:
    """Only a person on the website can confirm a reported fix."""
    with db.connect() as con:
        it = db.one(con, "SELECT status FROM briefing_items WHERE briefing_id = ? AND item_no = ?", briefing_id, item_no)
        if not it:
            raise LookupError("There is no such item.")
        if it["status"] != "reported_fixed":
            raise ValueError("Only an item the manager reported fixed can be marked checked.")
        db.set_item_status(con, briefing_id, item_no, "verified_resolved", by="a supervisor on the Zenvo website")
    return {"ok": True}


def close_help(request_id: int) -> dict:
    with db.connect() as con:
        con.execute("UPDATE assistance_requests SET status = 'done' WHERE id = ?", (request_id,))
        db.audit(con, "help_closed", f"Help request {request_id} marked done")
    return {"ok": True}
