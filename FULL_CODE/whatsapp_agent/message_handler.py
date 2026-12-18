"""What happens when a briefing is sent and when the manager answers: buttons, list choices, typed commands, voice notes.

Rules:
- Only the allowed number's messages change anything; others are recorded and ignored, with no reply.
- Every button id is an opaque token stored here. A token is refused if it belongs to another number, to a briefing made
  from different data than is open now, to a closed briefing, or (for Confirm / Edit / Cancel) if it was used already.
- A status change always goes through a confirmation (Confirm / Edit / Cancel) before it is saved.
- "Reported fixed" never becomes "verified resolved" here; only a person on the website can do that.
- Delivery receipts update the message tracker and are never answered, so there are no reply loops.
"""
from __future__ import annotations

import logging
import re
import secrets
from datetime import UTC

from whatsapp_agent import ai_processor, data_adapter, report_sender, voice_processor
from whatsapp_agent import briefing_generator as bg
from whatsapp_agent import database as db
from whatsapp_agent.client import Client, WhatsAppError
from whatsapp_agent.config import Settings, mask
from whatsapp_agent.contact_manager import may_command

log = logging.getLogger("saffron.dispatch")

MENU = ("*SAFFRON Dispatch*\nReply with any of these:\n"
        "• *report* – this week's briefing\n• *top issues* – the priority fixes in full\n• *critical* – what to fix today\n"
        "• *evidence* – what customers wrote\n• *emerging* – problems growing fast\n• *compare* – this week vs last week\n"
        "• *pdf* – the report as a PDF\n• *pending* – what is still open\n• *fixed 2* or *progress 2* – update problem 2\n"
        "• *acknowledge* – confirm you have read the briefing\n• *I need help* – ask for help\n• *stop* – no more messages")
NO_BRIEFING = "No briefing has been sent to this number yet. Ask the Zenvo team to send one from the SAFFRON Dispatch page."
STALE = "That button belongs to an older briefing and can no longer be used. Reply *report* for the latest one."
AUDIO = ("audio/ogg", "audio/mpeg", "audio/mp4", "audio/aac", "audio/amr")


# ----------------------------------------------------------------------------------------------------------------------
# Tokens
# ----------------------------------------------------------------------------------------------------------------------
def token(con, briefing_id: str, action: str, item_no: int | None = None, *, ref: int | None = None, single_use: bool = False) -> str:
    t = secrets.token_urlsafe(9)
    con.execute("INSERT INTO button_tokens (token, briefing_id, item_no, action, ref, single_use, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (t, briefing_id, item_no, action, ref, int(single_use), db.now()))
    return "sd:" + t


def briefing_buttons(con, b: dict) -> list[tuple[str, str]]:
    out = [(token(con, b["id"], "ack"), "Acknowledge")]
    if b["items"]:
        out.append((token(con, b["id"], "evidence"), "View Evidence"))
    out.append((token(con, b["id"], "help"), "Need Help"))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Sending a briefing (from the website, the scheduler or a "report" reply)
# ----------------------------------------------------------------------------------------------------------------------
def deliver_briefing(client: Client, briefing_id: str) -> str:
    with db.connect() as con:
        b = db.briefing(con, briefing_id)
        snap = b["snapshot"]
        buttons = briefing_buttons(con, snap)
    body = bg.briefing_body(snap)
    footer = "Steps are suggestions, not rules"
    try:
        if len(bg.briefing_text(snap)) > len(body) + 200 and len(snap["items"]) > 0 and len(body) >= bg.BODY_LIMIT - 1:
            client.text(bg.briefing_text(snap), kind="briefing_detail", briefing_id=briefing_id)
        wamid = client.buttons(body, buttons, header="SAFFRON | Weekly briefing", footer=footer, kind="briefing", briefing_id=briefing_id)
    except WhatsAppError as exc:
        with db.connect() as con:
            con.execute("UPDATE briefings SET status = ? WHERE id = ?", ("uncertain" if exc.kind == "uncertain" else "failed", briefing_id))
        raise
    with db.connect() as con:
        con.execute("UPDATE briefings SET status = 'sent' WHERE id = ?", (briefing_id,))
        db.audit(con, "briefing_sent", "Weekly briefing submitted to WhatsApp", briefing_id)
    return wamid


# ----------------------------------------------------------------------------------------------------------------------
# Incoming events
# ----------------------------------------------------------------------------------------------------------------------
def process_event(event_key: str, cfg: Settings, client: Client) -> None:
    """Handle one saved webhook event. Errors are recorded on the event, never raised to the webhook."""
    with db.connect() as con:
        ev = db.one(con, "SELECT * FROM incoming_events WHERE event_key = ? AND processed_at IS NULL", event_key)
    if not ev:
        return
    import json
    payload = json.loads(ev["payload"])
    error = None
    try:
        if ev["kind"] == "status":
            errs = payload.get("errors") or []
            detail = (errs[0].get("title") or errs[0].get("message")) if errs else None
            with db.connect() as con:
                db.apply_status(con, payload["id"], payload["status"], detail)
        else:
            handle_message(payload, cfg, client)
    except Exception as exc:          # recorded, and the webhook still answers 200 so Meta does not resend forever
        error = f"{type(exc).__name__}: {exc}"[:500]
        log.exception("Could not process WhatsApp event %s", event_key)
    with db.connect() as con:
        con.execute("UPDATE incoming_events SET processed_at = ?, error = ? WHERE event_key = ?", (db.now(), error, event_key))


def handle_message(msg: dict, cfg: Settings, client: Client) -> None:
    sender = str(msg.get("from", ""))
    if not may_command(cfg, sender):
        with db.connect() as con:
            db.audit(con, "ignored_sender", f"Message from {mask(sender)}, which is not the allowed number")
        return
    from datetime import datetime
    at = None
    if str(msg.get("timestamp", "")).isdigit():
        at = datetime.fromtimestamp(int(msg["timestamp"]), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with db.connect() as con:
        db.touch_inbound(con, sender, at)
        db.audit(con, "message_received", f"{msg.get('type', 'unknown')} message from the manager")
    kind = msg.get("type")
    if kind == "text":
        handle_text(sender, str(msg.get("text", {}).get("body", "")), cfg, client)
    elif kind == "interactive":
        i = msg.get("interactive", {})
        reply = i.get("button_reply") or i.get("list_reply") or {}
        handle_button(sender, str(reply.get("id", "")), cfg, client)
    elif kind == "button":                      # a quick-reply on a template message
        handle_text(sender, str(msg.get("button", {}).get("text", "")), cfg, client)
    elif kind == "audio":
        handle_voice(sender, msg.get("audio", {}), cfg, client)
    else:
        reply(client, "I can read text, button taps and voice notes. Reply *menu* to see what I can do.")


def reply(client: Client, text: str, briefing_id: str | None = None) -> None:
    try:
        client.text(bg._cut(text, bg.TEXT_LIMIT), kind="reply", briefing_id=briefing_id)
    except WhatsAppError as exc:
        with db.connect() as con:
            db.audit(con, "reply_failed", str(exc), briefing_id)


def _valid(con, sender: str, briefing_id: str) -> dict | None:
    b = db.briefing(con, briefing_id)
    if not b or b["recipient"] != sender or b["closed"]:
        return None
    if b["dataset_version"] != data_adapter.dataset()["version"]:
        return None
    return b


# ----------------------------------------------------------------------------------------------------------------------
# Buttons and list choices
# ----------------------------------------------------------------------------------------------------------------------
def handle_button(sender: str, button_id: str, cfg: Settings, client: Client) -> None:
    if not button_id.startswith("sd:"):
        return reply(client, STALE)
    with db.connect() as con:
        t = db.one(con, "SELECT * FROM button_tokens WHERE token = ?", button_id[3:])
        b = _valid(con, sender, t["briefing_id"]) if t else None
        if not t or not b:
            db.audit(con, "stale_button", "A button from an old or unknown briefing was refused", t["briefing_id"] if t else None)
            stale = True
        elif t["single_use"] and t["used_at"]:
            stale = True
        else:
            stale = False
            if t["single_use"]:
                con.execute("UPDATE button_tokens SET used_at = ? WHERE token = ?", (db.now(), t["token"]))
    if stale:
        return reply(client, STALE if not (t and t["used_at"]) else "That choice was already made.")
    action, item_no = t["action"], t["item_no"]
    item = next((i for i in b["items"] if i["item_no"] == item_no), None) if item_no else None
    if item_no and not item:
        return reply(client, STALE)
    if action == "ack":
        return acknowledge(b, client)
    if action == "evidence":
        return send_evidence(b, client)
    if action == "help":
        return ask_for_help(sender, b, item_no, client)
    if action == "item":
        return send_item(b, item, client)
    if action in ("fixed", "progress"):
        return propose(sender, b, item, "reported_fixed" if action == "fixed" else "in_progress", None, "button", client)
    if action in ("confirm", "edit", "cancel"):
        return decide(sender, b, t["ref"], action, client)
    return reply(client, STALE)


def acknowledge(b: dict, client: Client) -> None:
    with db.connect() as con:
        cur = db.one(con, "SELECT acknowledged_at FROM briefings WHERE id = ?", b["id"])
        first = not cur["acknowledged_at"]
        if first:
            con.execute("UPDATE briefings SET acknowledged_at = ? WHERE id = ?", (db.now(), b["id"]))
            db.audit(con, "briefing_acknowledged", "The manager acknowledged the briefing", b["id"])
    reply(client, "Thanks, the briefing is marked as read. Reply *pending* any time to see what is still open." if first
          else "This briefing was already acknowledged.", b["id"])


def send_evidence(b: dict, client: Client) -> None:
    snap = b["snapshot"]
    with db.connect() as con:
        db.audit(con, "evidence_requested", "The manager asked for the evidence", b["id"])
        rows = [(token(con, b["id"], "item", it["no"]), bg._cut(f"{it['no']}. {it['problem']}", 24),
                 bg._cut(f"{it['urgency']} · {it['complaints']} messages", 72)) for it in snap["items"]]
    reply(client, bg.evidence_text(snap), b["id"])
    if rows:
        try:
            client.choice_list("Pick a problem to see its messages and update it.", "Choose a problem", rows, kind="item_list", briefing_id=b["id"])
        except WhatsAppError as exc:
            with db.connect() as con:
                db.audit(con, "reply_failed", str(exc), b["id"])


def send_item(b: dict, item: dict, client: Client) -> None:
    snap_item = next(i for i in b["snapshot"]["items"] if i["no"] == item["item_no"])
    if item["status"] == "verified_resolved":
        return reply(client, f"*{item['problem']}* has been checked and marked resolved.", b["id"])
    with db.connect() as con:
        buttons = [(token(con, b["id"], "fixed", item["item_no"]), "Report Fixed"),
                   (token(con, b["id"], "progress", item["item_no"]), "In Progress"),
                   (token(con, b["id"], "help", item["item_no"]), "Need Help")]
    reply(client, bg.evidence_text(b["snapshot"], snap_item), b["id"])
    body = bg.item_card(b["snapshot"], snap_item) + f"\n\nNow: {db.STATUS_WORDS[item['status']]}"
    try:
        client.buttons(bg._cut(body, bg.BODY_LIMIT), buttons, kind="item_card", briefing_id=b["id"])
    except WhatsAppError as exc:
        with db.connect() as con:
            db.audit(con, "reply_failed", str(exc), b["id"])


def ask_for_help(sender: str, b: dict, item_no: int | None, client: Client) -> None:
    with db.connect() as con:
        db.set_state(con, sender, "awaiting_help", b["id"], item_no)
    team = next((i["team"] for i in b["items"] if i["item_no"] == item_no), None) if item_no else None
    reply(client, "What do you need help with? Send it in one message"
          + (f" and the {team} team will see it in Zenvo." if team else " and it will be shown in Zenvo.")
          + " Reply *cancel* to stop.", b["id"])


def save_help(sender: str, text: str, client: Client) -> None:
    with db.connect() as con:
        c = db.conversation(con, sender)
        con.execute("INSERT INTO assistance_requests (briefing_id, item_no, text, created_at) VALUES (?, ?, ?, ?)",
                    (c["state_briefing"], c["state_item"], text[:1000], db.now()))
        db.audit(con, "help_requested", text[:200], c["state_briefing"])
        db.set_state(con, sender, None)
    reply(client, "Thanks, your request is saved and shown on the SAFFRON Dispatch page in Zenvo. A supervisor will follow it up.", c["state_briefing"])


def propose(sender: str, b: dict, item: dict, status: str, note: str | None, source: str, client: Client) -> None:
    """Ask the manager to confirm a change before it is saved."""
    if item["status"] == "verified_resolved":
        return reply(client, f"*{item['problem']}* is already checked and resolved, so it cannot be changed here.", b["id"])
    with db.connect() as con:
        con.execute("UPDATE confirmations SET state = 'replaced', decided_at = ? WHERE briefing_id = ? AND state IN ('awaiting', 'editing')",
                    (db.now(), b["id"]))
        cid = int(con.execute("INSERT INTO confirmations (briefing_id, item_no, new_status, note, source, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                              (b["id"], item["item_no"], status, note, source, db.now())).lastrowid)
        buttons = [(token(con, b["id"], a, item["item_no"], ref=cid, single_use=True), t) for a, t in
                   (("confirm", "Confirm"), ("edit", "Edit"), ("cancel", "Cancel"))]
        db.audit(con, "confirmation_requested", f"Item {item['item_no']}: {db.STATUS_WORDS[status]}", b["id"])
    words = "has been fixed" if status == "reported_fixed" else "is in progress"
    body = f"You are reporting that *{item['problem']}* {words}." + (f"\nNote: {note}" if note else "") + "\nShall I save this update?"
    try:
        client.buttons(bg._cut(body, bg.BODY_LIMIT), buttons, kind="confirmation", briefing_id=b["id"])
    except WhatsAppError as exc:
        with db.connect() as con:
            db.audit(con, "reply_failed", str(exc), b["id"])


def decide(sender: str, b: dict, confirmation_id: int, action: str, client: Client) -> None:
    with db.connect() as con:
        c = db.one(con, "SELECT * FROM confirmations WHERE id = ? AND briefing_id = ?", confirmation_id, b["id"])
        if not c or c["state"] not in ("awaiting", "editing"):
            stale = True
        else:
            stale = False
            item = next(i for i in b["items"] if i["item_no"] == c["item_no"])
            if action == "confirm":
                if item["status"] == "verified_resolved":
                    con.execute("UPDATE confirmations SET state = 'refused', decided_at = ? WHERE id = ?", (db.now(), c["id"]))
                else:
                    con.execute("UPDATE confirmations SET state = 'confirmed', decided_at = ? WHERE id = ?", (db.now(), c["id"]))
                    db.set_item_status(con, b["id"], c["item_no"], c["new_status"], c["note"], by=f"manager via WhatsApp ({c['source']})")
            elif action == "cancel":
                con.execute("UPDATE confirmations SET state = 'cancelled', decided_at = ? WHERE id = ?", (db.now(), c["id"]))
                db.audit(con, "confirmation_cancelled", f"Item {c['item_no']}", b["id"])
                db.set_state(con, sender, None)
            else:
                con.execute("UPDATE confirmations SET state = 'editing' WHERE id = ?", (c["id"],))
                db.set_state(con, sender, "awaiting_note", b["id"], c["item_no"], c["id"])
    if stale:
        return reply(client, "That update was already saved or cancelled.", b["id"])
    if action == "confirm":
        if item["status"] == "verified_resolved":
            return reply(client, f"*{item['problem']}* is already checked and resolved, so nothing was changed.", b["id"])
        extra = " Someone will check it before it is marked resolved." if c["new_status"] == "reported_fixed" else ""
        return reply(client, f"Saved: *{item['problem']}* – {db.STATUS_WORDS[c['new_status']].lower()}.{extra}", b["id"])
    if action == "cancel":
        return reply(client, "Cancelled. Nothing was changed.", b["id"])
    reply(client, "Type a short note about what was done or what is still left, and I will ask you to confirm again.", b["id"])


def save_note(sender: str, text: str, cfg: Settings, client: Client) -> None:
    with db.connect() as con:
        conv = db.conversation(con, sender)
        c = db.one(con, "SELECT * FROM confirmations WHERE id = ? AND state = 'editing'", conv["state_ref"])
        db.set_state(con, sender, None)
        b = _valid(con, sender, c["briefing_id"]) if c else None
    if not c or not b:
        return reply(client, STALE)
    item = next(i for i in b["items"] if i["item_no"] == c["item_no"])
    propose(sender, b, item, c["new_status"], text.strip()[:300], c["source"], client)


# ----------------------------------------------------------------------------------------------------------------------
# Typed messages
# ----------------------------------------------------------------------------------------------------------------------
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def handle_text(sender: str, text: str, cfg: Settings, client: Client, *, from_voice: bool = False) -> None:
    t = _norm(text)
    with db.connect() as con:
        conv = db.conversation(con, sender)
        b = db.latest_briefing(con, sender)
    if t in ("stop", "unsubscribe"):
        with db.connect() as con:
            con.execute("UPDATE conversations SET opted_out = 1, state = NULL WHERE number = ?", (sender,))
            db.audit(con, "opted_out", "The manager sent STOP")
        try:
            client.text("You will not get more messages from SAFFRON Dispatch. Send *start* to turn them back on.", kind="stop_confirmation")
        except WhatsAppError:
            pass
        return
    if t == "start":
        with db.connect() as con:
            con.execute("UPDATE conversations SET opted_out = 0 WHERE number = ?", (sender,))
            db.audit(con, "opted_in", "The manager sent START")
        return reply(client, MENU)
    if conv["opted_out"]:
        return
    if t == "cancel" and conv["state"]:
        with db.connect() as con:
            if conv["state"] == "awaiting_note":
                con.execute("UPDATE confirmations SET state = 'cancelled', decided_at = ? WHERE id = ?", (db.now(), conv["state_ref"]))
            db.set_state(con, sender, None)
        return reply(client, "Cancelled. Nothing was changed.")
    if conv["state"] == "awaiting_help" and t:
        return save_help(sender, text, client)
    if conv["state"] == "awaiting_note" and t:
        return save_note(sender, text, cfg, client)
    if t in ("hi", "hello", "hey", "hi saffron", "hello saffron", "menu", "help", "options"):
        return reply(client, ("Hi! The conversation is open, so briefings can be sent now.\n\n" if not b else "") + MENU)
    if not b:
        return reply(client, NO_BRIEFING)
    if not _valid_current(b):
        return reply(client, "The data in Zenvo has changed since your last briefing. Ask the Zenvo team to send a new one.")
    snap = b["snapshot"]
    m = re.fullmatch(r"(?:report )?(fixed|done|progress|in progress) (\d+)", t)
    if m:
        item = next((i for i in b["items"] if i["item_no"] == int(m.group(2))), None)
        if not item:
            return reply(client, f"There is no problem {m.group(2)} in your briefing. Reply *pending* to see the list.", b["id"])
        status = "reported_fixed" if m.group(1) in ("fixed", "done") else "in_progress"
        return propose(sender, b, item, status, None, "voice" if from_voice else "text", client)
    if t in ("report", "weekly report", "show weekly report", "briefing", "show report", "weekly briefing"):
        try:
            return deliver_briefing(client, b["id"]) and None
        except WhatsAppError as exc:
            return reply(client, str(exc), b["id"])
    if t in ("top issues", "what are my top issues", "top fixes", "issues", "priorities", "my top issues"):
        return reply(client, bg.briefing_text(snap), b["id"])
    if t in ("critical", "show critical complaints", "critical complaints", "urgent", "fix today"):
        return reply(client, bg.critical_text(snap), b["id"])
    if t in ("evidence", "show evidence", "view evidence"):
        return send_evidence(b, client)
    if t in ("emerging", "show emerging issues", "emerging issues", "warnings", "growing"):
        return reply(client, bg.emerging_text(snap), b["id"])
    if t in ("compare", "compare with last week", "last week", "vs last week"):
        return reply(client, bg.compare_text(snap), b["id"])
    if t in ("pdf", "send pdf", "report pdf", "send report", "pdf report"):
        try:
            report_sender.send_pdf(client, b["id"])
        except (WhatsAppError, LookupError) as exc:
            reply(client, str(exc), b["id"])
        return
    if t in ("acknowledge", "acknowledge report", "ack", "noted", "ok noted", "seen"):
        return acknowledge(b, client)
    if t in ("pending", "show pending actions", "pending actions", "open", "status"):
        return reply(client, pending_text(b), b["id"])
    if t in ("fixed", "report fixed", "report an issue as fixed", "done", "in progress", "progress"):
        return send_evidence(b, client) if b["items"] else reply(client, "There is nothing in this briefing to update.", b["id"])
    if t in ("i need help", "need help", "help me", "assistance"):
        return ask_for_help(sender, b, None, client)
    if t in ("confirm", "yes") or t == "cancel":
        return reply(client, "Use the Confirm or Cancel buttons on the update message, or reply *pending* to see what is open.", b["id"])
    if cfg.ai_enabled and t:
        return interpret(sender, text, b, cfg, client, from_voice)
    reply(client, "Sorry, I did not understand that. Reply *menu* to see what I can do.", b["id"])


def _valid_current(b: dict) -> bool:
    return b["dataset_version"] == data_adapter.dataset()["version"]


def pending_text(b: dict) -> str:
    if not b["items"]:
        return "Nothing is open: this briefing had no problems for your team."
    lines = [f"*Open actions · {bg.scope_line(b['snapshot'])}*"]
    for it in b["items"]:
        lines.append(f"{it['item_no']}. {it['problem']} – {db.STATUS_WORDS[it['status']]}")
    lines.append("\nReply *fixed 2* or *progress 2* to update problem 2.")
    return "\n".join(lines)


def interpret(sender: str, text: str, b: dict, cfg: Settings, client: Client, from_voice: bool) -> None:
    """Optional AI reading of a free-form reply. It only drafts; the manager still confirms every change."""
    try:
        draft = ai_processor.extract(text, b["items"])
    except ai_processor.Unavailable:
        return reply(client, "Sorry, I did not understand that. Reply *menu* to see what I can do.", b["id"])
    if draft["help"]:
        with db.connect() as con:
            con.execute("INSERT INTO assistance_requests (briefing_id, item_no, text, created_at) VALUES (?, ?, ?, ?)",
                        (b["id"], None, draft["help"][:1000], db.now()))
            db.audit(con, "help_requested", draft["help"][:200], b["id"])
        reply(client, f"I have saved your request for help: “{draft['help']}”", b["id"])
    if draft["updates"]:
        u = draft["updates"][0]
        item = next(i for i in b["items"] if i["item_no"] == u["item"])
        propose(sender, b, item, u["status"], u["note"] or None, "voice" if from_voice else "ai", client)
        if len(draft["updates"]) > 1:
            reply(client, "After this one, send the next update the same way.", b["id"])
    elif not draft["help"]:
        reply(client, "I could not match that to a problem in your briefing. Reply *pending* to see the list.", b["id"])


# ----------------------------------------------------------------------------------------------------------------------
# Voice notes
# ----------------------------------------------------------------------------------------------------------------------
def handle_voice(sender: str, audio: dict, cfg: Settings, client: Client) -> None:
    if not voice_processor.available():
        return reply(client, "Voice notes are not set up on this computer yet. Please type your update instead.")
    try:
        data, mime = client.download_media(str(audio.get("id", "")), AUDIO)
        text = voice_processor.transcribe(data, mime)
    except (WhatsAppError, voice_processor.Unavailable) as exc:
        return reply(client, f"Sorry, I could not read that voice note ({exc}). Please type your update.")
    if not text:
        return reply(client, "I could not hear any words in that voice note. Please try again or type it.")
    reply(client, f"I heard: “{bg._cut(text, 500)}”")
    handle_text(sender, text, cfg, client, from_voice=True)
