"""SAFFRON Dispatch (whatsapp_agent/). Nothing here reaches Meta: every request goes to a fake that records it."""
import hashlib
import hmac
import json
import subprocess
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient

from api.main import app as website
from whatsapp_agent import ai_processor, config, data_adapter, dispatch, webhook_server
from whatsapp_agent import briefing_generator as bg
from whatsapp_agent import client as wa_client
from whatsapp_agent import database as db
from whatsapp_agent import message_handler as mh
from whatsapp_agent.client import Client, WhatsAppError, validate
from whatsapp_agent.contact_manager import RecipientRefused, may_command, recipient

ROOT = Path(__file__).resolve().parents[2]
WEEK = "2026-05-18"
STORE = "ST-D69EG"
MANAGER = "919000000001"          # made-up numbers, never real ones
STRANGER = "919000000002"
PHONE_ID = "1234567890"
SECRET = "test-app-secret"
TOKEN = "test-access-token"
SETTINGS = {"WHATSAPP_ACCESS_TOKEN": TOKEN, "WHATSAPP_PHONE_NUMBER_ID": PHONE_ID, "WHATSAPP_APP_SECRET": SECRET,
            "WHATSAPP_VERIFY_TOKEN": "verify-me", "WHATSAPP_ENABLED": "true", "WHATSAPP_DEMO_MODE": "true",
            "WHATSAPP_DEMO_NUMBER": "+91 90000 00001"}


class FakeResponse:
    def __init__(self, status=200, body=None, content=b""):
        self.status_code, self._body, self.content = status, body or {}, content

    def json(self):
        return self._body


class FakeMeta:
    """Stands in for graph.facebook.com and records every request."""

    def __init__(self):
        self.sent, self.fail_with, self.fail_next, self.calls = [], None, [], 0

    def request(self, method, url, headers=None, timeout=None, **kw):
        assert headers == {"Authorization": f"Bearer {TOKEN}"} and timeout
        self.calls += 1
        if self.fail_next:
            raise self.fail_next.pop(0)
        if self.fail_with:
            if isinstance(self.fail_with, Exception):
                raise self.fail_with
            return self.fail_with
        if url.endswith("/media"):
            return FakeResponse(body={"id": "media-1"})
        body = kw.get("json")
        self.sent.append(body)
        return FakeResponse(body={"messages": [{"id": f"wamid.{len(self.sent)}"}]})

    def last(self):
        return self.sent[-1]

    def texts(self):
        return [m["text"]["body"] for m in self.sent if m["type"] == "text"]


@pytest.fixture
def env(monkeypatch, tmp_path):
    values = dict(SETTINGS)
    monkeypatch.setattr(config, "setting", lambda name: values.get(name, ""))
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "whatsapp_demo.db")
    meta = FakeMeta()
    real = Client.__init__

    def init(self, cfg, session=None):
        real(self, cfg, session or meta)
    monkeypatch.setattr(Client, "__init__", init)
    return values, meta


def cfg():
    return config.load()


def inbound(text=None, *, sender=MANAGER, button=None, mid=None, kind=None):
    m = {"from": sender, "id": mid or f"in.{text or button}.{sender}", "timestamp": "1800000000"}
    if button:
        m.update(type="interactive", interactive={"type": "button_reply", "button_reply": {"id": button, "title": "x"}})
    elif kind:
        m.update(type=kind, **{kind: {"id": "media-9", "mime_type": "audio/ogg"}})
    else:
        m.update(type="text", text={"body": text})
    return m


def say(text=None, **kw):
    mh.handle_message(inbound(text, **kw), cfg(), Client(cfg()))


def open_window():
    with db.connect() as con:
        db.touch_inbound(con, MANAGER)


def buttons(msg):
    return {b["reply"]["title"]: b["reply"]["id"] for b in msg["interactive"]["action"]["buttons"]}


def signed(body: bytes, secret=SECRET):
    return {"X-Hub-Signature-256": "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest(),
            "Content-Type": "application/json"}


def hook(messages=(), statuses=(), phone_id=PHONE_ID):
    return {"object": "whatsapp_business_account", "entry": [{"id": "waba", "changes": [{"field": "messages", "value": {
        "messaging_product": "whatsapp", "metadata": {"phone_number_id": phone_id}, "messages": list(messages), "statuses": list(statuses)}}]}]}


# ----------------------------------------------------------------------------------------------------------------------
def test_settings_default_to_safe_and_hide_secrets(env):
    values, _ = env
    for k in ("WHATSAPP_ENABLED", "WHATSAPP_DEMO_MODE"):
        values.pop(k)
    c = cfg()
    assert c.demo_mode and not c.enabled and not c.can_send and c.demo_number == "919000000001"
    shown = json.dumps(c.public())
    assert TOKEN not in shown and SECRET not in shown and "verify-me" not in shown and "919000000001" not in shown
    assert "0001" in c.public()["recipient"]


def test_demo_mode_only_reaches_the_demo_number(env):
    values, _ = env
    assert recipient(cfg()) == MANAGER and recipient(cfg(), "+91-90000-00001") == MANAGER
    with pytest.raises(RecipientRefused):
        recipient(cfg(), STRANGER)
    assert may_command(cfg(), MANAGER) and not may_command(cfg(), STRANGER)
    values.update(WHATSAPP_DEMO_MODE="false", WHATSAPP_ALLOWED_NUMBERS=STRANGER)
    assert recipient(cfg()) == STRANGER and not may_command(cfg(), MANAGER)
    with pytest.raises(RecipientRefused):
        recipient(cfg(), MANAGER)


def test_messages_whatsapp_would_refuse_are_stopped_first():
    def msg(n, title="Fine"):
        return {"type": "interactive", "interactive": {"type": "button", "body": {"text": "Hi"}, "action": {"buttons": [
            {"type": "reply", "reply": {"id": f"b{i}", "title": title}} for i in range(n)]}}}
    validate(msg(3))
    for bad in (msg(4), msg(1, "A title far too long here"), {"type": "text", "text": {"body": "x" * 4097}}):
        with pytest.raises(ValueError):
            validate(bad)
    rows = [{"id": f"r{i}", "title": "Row"} for i in range(11)]
    with pytest.raises(ValueError):
        validate({"type": "interactive", "interactive": {"type": "list", "body": {"text": "Hi"},
                                                         "action": {"button": "Pick", "sections": [{"title": "s", "rows": rows}]}}})


def test_briefing_shows_the_same_numbers_as_the_store_page():
    with TestClient(website) as c:
        page = c.get("/api/store", params={"id": STORE, "week": WEEK}).json()
    b = bg.build(WEEK, None, STORE, None)
    assert b["stats"]["feedback"] == page["kpis"]["messages"]
    assert [i["problem"] for i in b["items"]] == [p["problem"] for p in page["problems"][:5]]
    assert len(bg.briefing_body(b)) <= 1024 and len(bg.briefing_text(b)) <= 4096
    assert "Suggested" in bg.briefing_text(b) and all("Agent:" not in e["text"] for i in b["items"] for e in i["examples"])
    hr = bg.build(WEEK, None, STORE, "HR")
    assert all(i["team"] == "HR" for i in hr["items"])
    with pytest.raises(LookupError):
        bg.build(WEEK, None, STORE, "Not a team")


def test_nothing_is_sent_before_the_manager_writes_in(env):
    _, meta = env
    with pytest.raises(WhatsAppError) as e:
        dispatch.create_and_send(WEEK, None, STORE, None)
    assert e.value.kind == "window_closed" and meta.sent == []
    dispatch.send_test()                                     # a template is allowed outside the window
    assert meta.last()["type"] == "template" and meta.last()["to"] == MANAGER


def test_full_conversation_with_buttons(env):
    _, meta = env
    say("Hi SAFFRON")
    assert "SAFFRON Dispatch" in meta.texts()[-1]
    out = dispatch.create_and_send(WEEK, None, STORE, None)
    brief = meta.last()
    assert brief["to"] == MANAGER and list(buttons(brief)) == ["Acknowledge", "View Evidence", "Need Help"]
    assert all(len(i) <= 200 and MANAGER not in i for i in buttons(brief).values())

    say(button=buttons(brief)["Acknowledge"])
    assert "marked as read" in meta.texts()[-1]
    say(button=buttons(brief)["Acknowledge"], mid="again")
    assert "already acknowledged" in meta.texts()[-1]

    say(button=buttons(brief)["View Evidence"])
    pick = meta.last()["interactive"]["action"]["sections"][0]["rows"][0]
    say(button=pick["id"])
    card = meta.last()
    assert list(buttons(card)) == ["Report Fixed", "In Progress", "Need Help"]
    say(button=buttons(card)["Report Fixed"])
    ask = meta.last()
    assert list(buttons(ask)) == ["Confirm", "Edit", "Cancel"] and "Shall I save" in ask["interactive"]["body"]["text"]
    with db.connect() as con:
        assert db.items(con, out["briefing_id"])[0]["status"] == "pending"      # nothing saved before Confirm

    say(button=buttons(ask)["Confirm"])
    assert "Someone will check it" in meta.texts()[-1]
    say(button=buttons(ask)["Confirm"], mid="twice")
    assert "already made" in meta.texts()[-1]
    with db.connect() as con:
        item = db.items(con, out["briefing_id"])[0]
    assert item["status"] == "reported_fixed"                                   # never verified by the manager

    dispatch.verify(out["briefing_id"], 1)
    with db.connect() as con:
        assert db.items(con, out["briefing_id"])[0]["status"] == "verified_resolved"
    say(button=buttons(card)["In Progress"], mid="late")
    assert "already checked" in meta.texts()[-1]


def test_typed_commands_edit_note_and_help(env):
    _, meta = env
    open_window()
    out = dispatch.create_and_send(WEEK, None, STORE, None)
    say("fixed 2")
    ask = meta.last()
    say(button=buttons(ask)["Edit"])
    say("Cleared the backlog with two extra staff")
    again = meta.last()
    assert "two extra staff" in again["interactive"]["body"]["text"]
    say(button=buttons(again)["Confirm"])
    with db.connect() as con:
        it = db.items(con, out["briefing_id"])[1]
    assert it["status"] == "reported_fixed" and "two extra staff" in it["note"]
    say("pending")
    assert "Reported fixed" in meta.texts()[-1]
    say("fixed 9")
    assert "no problem 9" in meta.texts()[-1]
    say("I need help")
    say("Need a technician for the chiller")
    with db.connect() as con:
        assert db.rows(con, "SELECT text FROM assistance_requests")[0]["text"] == "Need a technician for the chiller"
    for cmd, words in (("compare", "last week"), ("critical", "fix today"), ("emerging", "Growing fast"), ("evidence", "Evidence")):
        say(cmd, mid=f"cmd.{cmd}")
        assert words.lower() in " ".join(meta.texts()[-2:]).lower()
    say("pdf")
    assert meta.last()["type"] == "document" and meta.last()["document"]["filename"].endswith(".pdf")


def test_strangers_old_buttons_and_changed_data_are_refused(env, monkeypatch):
    _, meta = env
    open_window()
    dispatch.create_and_send(WEEK, None, STORE, None)
    ack = buttons(meta.last())["Acknowledge"]
    before = len(meta.sent)
    say(button=ack, sender=STRANGER)
    assert len(meta.sent) == before                                             # no reply at all to a stranger
    say(button="sd:made-up-token")
    assert "older briefing" in meta.texts()[-1]
    dispatch.create_and_send(WEEK, None, STORE, None)                          # replaces the first briefing
    say(button=ack, mid="old")
    assert "older briefing" in meta.texts()[-1]
    fresh = buttons(meta.sent[-2] if meta.last()["type"] == "text" else meta.last())["Acknowledge"]
    monkeypatch.setattr(data_adapter, "dataset", lambda: {"key": "x", "name": "x", "version": "changed"})
    say(button=fresh, mid="new-data")
    assert "older briefing" in meta.texts()[-1]


def test_stop_and_start(env):
    _, meta = env
    open_window()
    dispatch.create_and_send(WEEK, None, STORE, None)
    say("STOP")
    with pytest.raises(WhatsAppError) as e:
        dispatch.create_and_send(WEEK, None, STORE, None)
    assert e.value.kind == "refused"
    say("start", mid="start")
    dispatch.create_and_send(WEEK, None, STORE, None)


def test_errors_are_recorded_and_a_timeout_is_never_resent(env):
    _, meta = env
    open_window()
    meta.fail_with = requests.exceptions.ReadTimeout()
    with pytest.raises(WhatsAppError) as e:
        dispatch.create_and_send(WEEK, None, STORE, None)
    assert e.value.kind == "uncertain"
    with db.connect() as con:
        assert db.one(con, "SELECT status FROM briefings")["status"] == "uncertain"
        assert [r["status"] for r in db.rows(con, "SELECT status FROM outgoing_messages")] == ["uncertain"]
    meta.fail_with = None


def test_a_stalled_connection_is_tried_once_more_because_nothing_was_sent(env):
    _, meta = env
    open_window()
    stall = requests.exceptions.ReadTimeout(f"Read timed out. (read timeout={wa_client.CONNECT_TIMEOUT})")
    meta.fail_next = [stall]
    dispatch.create_and_send(WEEK, None, STORE, None)
    assert meta.calls == 2 and len(meta.sent) == 1
    with db.connect() as con:
        assert db.one(con, "SELECT status FROM briefings")["status"] != "uncertain"
    meta.fail_next = [stall, stall]
    with pytest.raises(WhatsAppError) as e:
        dispatch.send_test()
    assert e.value.kind == "network" and "nothing was sent" in str(e.value)
    meta.fail_next = [requests.exceptions.ReadTimeout(f"Read timed out. (read timeout={wa_client.READ_TIMEOUT})")]
    calls = meta.calls
    with pytest.raises(WhatsAppError) as e:
        dispatch.send_test()
    assert e.value.kind == "uncertain" and meta.calls == calls + 1


def test_the_briefing_footer_has_only_text(env):
    _, meta = env
    open_window()
    dispatch.create_and_send(WEEK, None, STORE, None)
    footer = next(m for m in meta.sent if m["type"] == "interactive")["interactive"]["footer"]
    assert footer == {"text": "Steps are suggestions, not rules"}
    with pytest.raises(WhatsAppError):
        wa_client.validate({"type": "interactive", "interactive": {"type": "button", "body": {"text": "x"}, "footer": {"type": "text", "text": "y"},
                                                                "action": {"buttons": [{"type": "reply", "reply": {"id": "a", "title": "A"}}]}}})


def test_meta_errors_are_explained(env):
    _, meta = env
    meta.fail_with = FakeResponse(401, {"error": {"code": 190, "message": "Session expired"}})
    with pytest.raises(WhatsAppError) as e:
        dispatch.send_test()
    assert e.value.kind == "token" and "access token" in str(e.value)
    meta.fail_with = FakeResponse(400, {"error": {"code": 131030}})
    with pytest.raises(WhatsAppError) as e:
        dispatch.send_test()
    assert e.value.kind == "not_allowed"


def test_delivery_receipts_only_move_forward(env):
    open_window()
    dispatch.create_and_send(WEEK, None, STORE, None)
    with db.connect() as con:
        wamid = db.one(con, "SELECT wamid FROM outgoing_messages WHERE kind = 'briefing'")["wamid"]
        assert db.apply_status(con, wamid, "delivered", None)
        assert not db.apply_status(con, wamid, "sent", None)                   # late news is ignored
        assert db.apply_status(con, wamid, "read", None)
        assert db.apply_status(con, wamid, "failed", "Number not on WhatsApp")
        assert not db.apply_status(con, wamid, "read", None)
        assert db.one(con, "SELECT status FROM outgoing_messages WHERE wamid = ?", wamid)["status"] == "failed"


def test_webhook_checks_signature_and_saves_each_event_once(env):
    _, meta = env
    open_window()
    with TestClient(webhook_server.app) as c:
        ok = c.get("/webhook", params={"hub.mode": "subscribe", "hub.verify_token": "verify-me", "hub.challenge": "42"})
        assert ok.status_code == 200 and ok.text == "42"
        assert c.get("/webhook", params={"hub.mode": "subscribe", "hub.verify_token": "wrong", "hub.challenge": "42"}).status_code == 403

        body = json.dumps(hook([inbound("menu", mid="wamid.in.1")])).encode()
        assert c.post("/webhook", content=body, headers=signed(body, "wrong-secret")).status_code == 403
        assert c.post("/webhook", content=body, headers={"Content-Type": "application/json"}).status_code == 403
        assert meta.sent == []
        assert c.post("/webhook", content=body, headers=signed(body)).status_code == 200
        assert c.post("/webhook", content=body, headers=signed(body)).status_code == 200     # Meta resends it
        assert len(meta.sent) == 1 and "SAFFRON Dispatch" in meta.texts()[0]

        other = json.dumps(hook([inbound("menu", mid="wamid.in.2")], phone_id="999")).encode()
        c.post("/webhook", content=other, headers=signed(other))
        assert len(meta.sent) == 1                                              # for another number: ignored

        receipt = json.dumps(hook(statuses=[{"id": "wamid.1", "status": "read", "recipient_id": MANAGER}])).encode()
        c.post("/webhook", content=receipt, headers=signed(receipt))
        assert len(meta.sent) == 1                                              # receipts are never answered
        assert c.get("/health").json() == {"ok": True, "configured": True, "enabled": True}
    with db.connect() as con:
        assert db.one(con, "SELECT COUNT(*) AS n FROM incoming_events")["n"] == 2      # one message, one receipt


def test_ai_drafts_are_checked_and_still_need_confirming(env):
    raw = {"updates": [{"item": 1, "status": "reported_fixed", "note": "done"}, {"item": 1, "status": "in_progress", "note": "dup"},
                       {"item": 7, "status": "reported_fixed", "note": "no such item"}, {"item": 2, "status": "verified_resolved", "note": "x"}],
           "help": "send a plumber"}
    items = [{"item_no": 1, "problem": "A", "status": "pending"}, {"item_no": 2, "problem": "B", "status": "pending"}]
    got = ai_processor.extract("whatever", items, call=lambda t, i: raw)
    assert got == {"updates": [{"item": 1, "status": "reported_fixed", "note": "done"}], "help": "send a plumber"}
    with pytest.raises(ai_processor.Unavailable):
        ai_processor.extract("x", items, call=lambda t, i: (_ for _ in ()).throw(ValueError("bad json")))


def test_website_api_never_takes_a_number_or_shows_a_secret(env):
    _, meta = env
    with TestClient(website) as c:
        st = c.get("/api/dispatch/status")
        assert st.status_code == 200 and TOKEN not in st.text and SECRET not in st.text and MANAGER not in st.text
        pre = c.post("/api/dispatch/preview", json={"week": WEEK, "store_id": STORE}).json()
        assert pre["buttons"] == ["Acknowledge", "View Evidence", "Need Help"] and meta.sent == []
        closed = c.post("/api/dispatch/send", json={"week": WEEK, "store_id": STORE})
        assert closed.status_code == 409 and "Hi SAFFRON" in closed.json()["detail"]
        open_window()
        sent = c.post("/api/dispatch/send", json={"week": WEEK, "store_id": STORE, "to": STRANGER, "recipient": STRANGER})
        assert sent.status_code == 200 and all(m["to"] == MANAGER for m in meta.sent)
        tracked = c.get("/api/dispatch/briefings").json()["briefings"]
        assert tracked[0]["id"] == sent.json()["briefing_id"] and MANAGER not in json.dumps(tracked)
        assert c.post(f"/api/dispatch/briefings/{tracked[0]['id']}/items/1/verify").status_code == 422   # not reported fixed yet


def test_private_files_stay_out_of_git():
    paths = ("FULL_CODE/local_state/whatsapp_demo.db", "FULL_CODE/.env")
    if (ROOT / ".git").exists():
        for path in paths:
            assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0, path
    else:
        manifest = json.loads((ROOT / "FULL_CODE/docs/PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
        assert set(paths).isdisjoint(manifest)
    assert "graph.facebook.com" not in "".join(p.read_text() for p in (ROOT / "FULL_CODE/web/dist").rglob("*.js"))
    assert wa_client.TIMEOUT[1] <= 30
