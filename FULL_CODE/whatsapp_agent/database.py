"""SQLite store shared by the website's API and the webhook server (two processes), in local_state/whatsapp_demo.db.

WAL mode and a busy timeout let both write safely. Every webhook event has a unique key, so Meta delivering the same
event twice changes nothing the second time. A manager's report that something is fixed is never treated as verified:
only a person on the website can mark it verified resolved.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from whatsapp_agent.config import SERVICE_WINDOW_HOURS, STATE_DIR

DB_PATH = STATE_DIR / "whatsapp_demo.db"

# Item statuses, in the order they normally happen. reported_fixed means "the manager says so, not yet checked".
ITEM_STATUSES = ("pending", "in_progress", "reported_fixed", "verified_resolved")
STATUS_WORDS = {"pending": "Not started", "in_progress": "In progress", "reported_fixed": "Reported fixed, waiting to be checked",
                "verified_resolved": "Checked and resolved"}
DELIVERY_ORDER = {"uncertain": 0, "accepted": 1, "sent": 2, "delivered": 3, "read": 4}

SCHEMA = """
CREATE TABLE IF NOT EXISTS briefings (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, dataset_key TEXT NOT NULL, dataset_version TEXT NOT NULL,
    week TEXT NOT NULL, region TEXT NOT NULL, store_id TEXT, store_name TEXT, department TEXT, recipient TEXT NOT NULL,
    snapshot TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'draft', acknowledged_at TEXT, closed INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS briefing_items (
    briefing_id TEXT NOT NULL, item_no INTEGER NOT NULL, problem TEXT NOT NULL, problem_id TEXT, team TEXT,
    severity TEXT, urgency TEXT, complaints INTEGER, stores INTEGER, step TEXT, evidence_ids TEXT,
    status TEXT NOT NULL DEFAULT 'pending', note TEXT, updated_at TEXT, verified_at TEXT,
    PRIMARY KEY (briefing_id, item_no));
CREATE TABLE IF NOT EXISTS outgoing_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, wamid TEXT UNIQUE, briefing_id TEXT, kind TEXT NOT NULL, recipient TEXT,
    status TEXT NOT NULL, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS incoming_events (
    event_key TEXT PRIMARY KEY, kind TEXT NOT NULL, wamid TEXT, sender TEXT, payload TEXT NOT NULL,
    received_at TEXT NOT NULL, processed_at TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS button_tokens (
    token TEXT PRIMARY KEY, briefing_id TEXT NOT NULL, item_no INTEGER, action TEXT NOT NULL, ref INTEGER,
    single_use INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, used_at TEXT);
CREATE TABLE IF NOT EXISTS confirmations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, briefing_id TEXT NOT NULL, item_no INTEGER NOT NULL, new_status TEXT NOT NULL,
    note TEXT, source TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'awaiting', created_at TEXT NOT NULL, decided_at TEXT);
CREATE TABLE IF NOT EXISTS assistance_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT, briefing_id TEXT, item_no INTEGER, text TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS conversations (
    number TEXT PRIMARY KEY, last_inbound_at TEXT, state TEXT, state_briefing TEXT, state_item INTEGER, state_ref INTEGER,
    opted_out INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, briefing_id TEXT, kind TEXT NOT NULL, detail TEXT);
"""

_init_lock = threading.Lock()
_ready: set[str] = set()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def _path() -> Path:
    return Path(DB_PATH)


@contextmanager
def connect():
    """One short transaction. Commits on success, rolls back on error."""
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=10, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA busy_timeout = 10000")
        key = str(path)
        if key not in _ready:
            with _init_lock:
                if key not in _ready:
                    con.execute("PRAGMA journal_mode = WAL")
                    con.executescript(SCHEMA)
                    _ready.add(key)
        con.execute("BEGIN IMMEDIATE")
        yield con
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def audit(con, kind: str, detail: str = "", briefing_id: str | None = None) -> None:
    con.execute("INSERT INTO audit_events (at, briefing_id, kind, detail) VALUES (?, ?, ?, ?)", (now(), briefing_id, kind, detail[:500]))


def rows(con, sql: str, *args) -> list[dict]:
    return [dict(r) for r in con.execute(sql, args).fetchall()]


def one(con, sql: str, *args) -> dict | None:
    r = con.execute(sql, args).fetchone()
    return dict(r) if r else None


# ----------------------------------------------------------------------------------------------------------------------
# Briefings
# ----------------------------------------------------------------------------------------------------------------------
def save_briefing(con, b: dict, recipient: str) -> None:
    con.execute(
        "INSERT INTO briefings (id, created_at, dataset_key, dataset_version, week, region, store_id, store_name, department, recipient, snapshot) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (b["id"], now(), b["dataset"]["key"], b["dataset"]["version"], b["week"], b["region"], b["store"]["id"], b["store"]["name"],
         b["department"], recipient, json.dumps(b, ensure_ascii=False)))
    for it in b["items"]:
        con.execute(
            "INSERT INTO briefing_items (briefing_id, item_no, problem, problem_id, team, severity, urgency, complaints, stores, step, evidence_ids) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (b["id"], it["no"], it["problem"], it["problem_id"], it["team"], it["severity"], it["urgency"], it["complaints"], it["stores"],
             it["step"], json.dumps(it["evidence_ids"])))
    audit(con, "briefing_created", f"{b['store']['name']} · {b['department_label']} · week of {b['week']}", b["id"])


def briefing(con, briefing_id: str) -> dict | None:
    b = one(con, "SELECT * FROM briefings WHERE id = ?", briefing_id)
    if b:
        b["snapshot"] = json.loads(b["snapshot"])
        b["items"] = items(con, briefing_id)
    return b


def items(con, briefing_id: str) -> list[dict]:
    out = rows(con, "SELECT * FROM briefing_items WHERE briefing_id = ? ORDER BY item_no", briefing_id)
    for it in out:
        it["evidence_ids"] = json.loads(it["evidence_ids"] or "[]")
    return out


def latest_briefing(con, number: str) -> dict | None:
    b = one(con, "SELECT id FROM briefings WHERE recipient = ? AND status IN ('sent', 'uncertain') AND closed = 0 ORDER BY created_at DESC, rowid DESC LIMIT 1", number)
    return briefing(con, b["id"]) if b else None


def set_item_status(con, briefing_id: str, item_no: int, status: str, note: str | None = None, *, by: str) -> None:
    if status not in ITEM_STATUSES:
        raise ValueError(status)
    stamp = now()
    con.execute("UPDATE briefing_items SET status = ?, note = COALESCE(?, note), updated_at = ?, verified_at = CASE WHEN ? = 'verified_resolved' THEN ? ELSE verified_at END "
                "WHERE briefing_id = ? AND item_no = ?", (status, note, stamp, status, stamp, briefing_id, item_no))
    audit(con, f"item_{status}", f"Item {item_no} by {by}" + (f": {note}" if note else ""), briefing_id)


# ----------------------------------------------------------------------------------------------------------------------
# Messages and delivery
# ----------------------------------------------------------------------------------------------------------------------
def record_outgoing(con, *, kind: str, briefing_id: str | None, recipient: str, status: str, wamid: str | None = None, error: str | None = None) -> int:
    stamp = now()
    cur = con.execute("INSERT INTO outgoing_messages (wamid, briefing_id, kind, recipient, status, error, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                      (wamid, briefing_id, kind, recipient, status, error, stamp, stamp))
    return int(cur.lastrowid)


def apply_status(con, wamid: str, status: str, error: str | None) -> bool:
    """Move a message forward (accepted → sent → delivered → read); failed always wins. Old or repeated news is ignored."""
    msg = one(con, "SELECT * FROM outgoing_messages WHERE wamid = ?", wamid)
    if not msg:
        return False
    if status == "failed":
        new = "failed"
    elif msg["status"] == "failed" or DELIVERY_ORDER.get(status, -1) <= DELIVERY_ORDER.get(msg["status"], -1):
        return False
    else:
        new = status
    con.execute("UPDATE outgoing_messages SET status = ?, error = COALESCE(?, error), updated_at = ? WHERE wamid = ?", (new, error, now(), wamid))
    audit(con, f"message_{new}", f"{msg['kind']} message" + (f": {error}" if error else ""), msg["briefing_id"])
    return True


def store_event(con, key: str, kind: str, wamid: str | None, sender: str | None, payload: dict) -> bool:
    """Save an incoming event once. False means it was already saved (Meta sent it again)."""
    cur = con.execute("INSERT OR IGNORE INTO incoming_events (event_key, kind, wamid, sender, payload, received_at) VALUES (?, ?, ?, ?, ?, ?)",
                      (key, kind, wamid, sender, json.dumps(payload, ensure_ascii=False), now()))
    return cur.rowcount == 1


# ----------------------------------------------------------------------------------------------------------------------
# Conversation and the 24-hour service window
# ----------------------------------------------------------------------------------------------------------------------
def conversation(con, number: str) -> dict:
    c = one(con, "SELECT * FROM conversations WHERE number = ?", number)
    if not c:
        con.execute("INSERT OR IGNORE INTO conversations (number) VALUES (?)", (number,))
        c = one(con, "SELECT * FROM conversations WHERE number = ?", number)
    return c


def touch_inbound(con, number: str, at: str | None = None) -> None:
    conversation(con, number)
    con.execute("UPDATE conversations SET last_inbound_at = ? WHERE number = ? AND (last_inbound_at IS NULL OR last_inbound_at < ?)",
                (at or now(), number, at or now()))


def set_state(con, number: str, state: str | None, briefing_id: str | None = None, item_no: int | None = None, ref: int | None = None) -> None:
    conversation(con, number)
    con.execute("UPDATE conversations SET state = ?, state_briefing = ?, state_item = ?, state_ref = ? WHERE number = ?",
                (state, briefing_id, item_no, ref, number))


def window(con, number: str) -> dict:
    """Whether free-form messages may be sent: only within 24 hours of the manager's last message."""
    c = one(con, "SELECT last_inbound_at FROM conversations WHERE number = ?", number)
    last = parse_time(c["last_inbound_at"]) if c else None
    if not last:
        return {"open": False, "last_inbound_at": None, "closes_at": None}
    closes = last + timedelta(hours=SERVICE_WINDOW_HOURS)
    return {"open": datetime.now(timezone.utc) < closes, "last_inbound_at": c["last_inbound_at"],
            "closes_at": closes.strftime("%Y-%m-%dT%H:%M:%SZ")}
