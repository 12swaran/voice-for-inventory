"""Sends messages through the official Meta WhatsApp Cloud API: https://graph.facebook.com/{version}/{phone_number_id}/messages

A message is recorded as "accepted" when Meta returns its id; "sent", "delivered" and "read" only come later from the
webhook. If a request times out after it was sent we cannot know whether it went, so it is recorded as "uncertain" and
never resent automatically. A timeout while connecting means nothing reached Meta, so that one request is tried once more. Every number is checked by contact_manager, so nothing can reach anyone but the allowed recipient.
"""
from __future__ import annotations

import re

import requests

from whatsapp_agent import database as db
from whatsapp_agent.config import GRAPH_URL, WINDOW_CLOSED, Settings, mask
from whatsapp_agent.contact_manager import recipient

CONNECT_TIMEOUT, READ_TIMEOUT = 10, 30       # seconds; kept different so a stalled TLS handshake can be told apart
TIMEOUT = (CONNECT_TIMEOUT, READ_TIMEOUT)
MAX_MEDIA_BYTES = 16 * 1024 * 1024
LIMITS = {"body": 1024, "text": 4096, "header": 60, "footer": 60, "button_title": 20, "button_id": 200,
          "list_button": 20, "row_title": 24, "row_description": 72, "row_id": 200, "caption": 1024, "filename": 240}


def _never_sent(exc: requests.exceptions.Timeout) -> bool:
    """True when the timeout happened before the request left this computer.

    requests reports a stalled TLS handshake as a ReadTimeout carrying the *connect* limit ("read timeout=10"), so the
    limit in the message tells a handshake stall apart from Meta not answering a request it already received.
    """
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return True
    found = re.search(r"read timeout=([\d.]+)", str(exc))
    return bool(found) and float(found.group(1)) == CONNECT_TIMEOUT


class WhatsAppError(Exception):
    """kind: disabled, not_configured, refused, window_closed, token, not_allowed, rate_limit, rejected, network, uncertain."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def _check(value: str, limit_key: str, what: str) -> str:
    if not value or len(value) > LIMITS[limit_key]:
        raise ValueError(f"{what} must be 1–{LIMITS[limit_key]} characters.")
    return value


def validate(payload: dict) -> dict:
    """Refuse a payload WhatsApp would reject, before it is sent."""
    kind = payload["type"]
    if kind == "text":
        _check(payload["text"]["body"], "text", "A text message")
    elif kind == "interactive":
        i = payload["interactive"]
        _check(i["body"]["text"], "body", "The message")
        if "header" in i:
            _check(i["header"]["text"], "header", "The heading")
        if "footer" in i:
            if set(i["footer"]) != {"text"}:
                raise WhatsAppError("rejected", "The footer may only contain text.")
            _check(i["footer"]["text"], "footer", "The footer")
        if i["type"] == "button":
            buttons = i["action"]["buttons"]
            if not 1 <= len(buttons) <= 3:
                raise ValueError("A message can have one to three buttons.")
            ids = [b["reply"]["id"] for b in buttons]
            if len(set(ids)) != len(ids):
                raise ValueError("Button ids must be different.")
            for b in buttons:
                _check(b["reply"]["title"], "button_title", "A button title")
                _check(b["reply"]["id"], "button_id", "A button id")
        elif i["type"] == "list":
            _check(i["action"]["button"], "list_button", "The list button")
            rows = [r for s in i["action"]["sections"] for r in s["rows"]]
            if not 1 <= len(rows) <= 10:
                raise ValueError("A list can have one to ten rows.")
            for r in rows:
                _check(r["title"], "row_title", "A list row title")
                _check(r["id"], "row_id", "A list row id")
                if r.get("description"):
                    _check(r["description"], "row_description", "A list row description")
        else:
            raise ValueError(f"Unsupported interactive type {i['type']}.")
    elif kind == "document":
        if payload["document"].get("caption"):
            _check(payload["document"]["caption"], "caption", "The caption")
        _check(payload["document"]["filename"], "filename", "The file name")
    elif kind != "template":
        raise ValueError(f"Unsupported message type {kind}.")
    return payload


def _error_from(response) -> WhatsAppError:
    try:
        err = response.json().get("error", {})
    except ValueError:
        err = {}
    code = err.get("code")
    detail = err.get("error_data", {}).get("details") or err.get("message") or f"HTTP {response.status_code}"
    if code == 190 or response.status_code == 401:
        return WhatsAppError("token", "The WhatsApp access token has expired or is wrong. Make a new one in Meta → WhatsApp → API Setup and update WHATSAPP_ACCESS_TOKEN.")
    if code == 131047:
        return WhatsAppError("window_closed", WINDOW_CLOSED)
    if code == 131030:
        return WhatsAppError("not_allowed", "Meta refused the number: add it as a test recipient in Meta → WhatsApp → API Setup.")
    if code in (4, 80007, 130429, 131048, 131056):
        return WhatsAppError("rate_limit", "WhatsApp is limiting how fast messages can be sent. Wait a minute and try again.")
    return WhatsAppError("rejected", f"WhatsApp refused the message: {detail}")


class Client:
    def __init__(self, cfg: Settings, session=None):
        self.cfg = cfg
        self.http = session or requests.Session()

    # ------------------------------------------------------------------------------------------------------------------
    def _url(self, path: str) -> str:
        return f"{GRAPH_URL}/{self.cfg.api_version}/{path}"

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.cfg.access_token}"}

    def _ready(self) -> None:
        if not self.cfg.enabled:
            raise WhatsAppError("disabled", "WhatsApp sending is off. Set WHATSAPP_ENABLED=true in FULL_CODE/.env.")
        if self.cfg.missing:
            raise WhatsAppError("not_configured", f"Add {', '.join(self.cfg.missing)} to FULL_CODE/.env.")

    def _request(self, method: str, url: str, **kw):
        for attempt in (1, 2):
            try:
                response = self.http.request(method, url, headers=self._headers(), timeout=TIMEOUT, **kw)
                break
            except requests.exceptions.Timeout as exc:
                if not _never_sent(exc):
                    raise WhatsAppError("uncertain", "WhatsApp did not answer in time, so it is not known whether the message went. Check the phone before sending again.") from exc
                if attempt == 2:
                    raise WhatsAppError("network", "Could not reach WhatsApp, so nothing was sent. Check the internet connection and try again.") from exc
            except requests.exceptions.ConnectionError as exc:
                raise WhatsAppError("network", "Could not reach WhatsApp. Check the internet connection.") from exc
        if response.status_code >= 400:
            raise _error_from(response)
        return response

    # ------------------------------------------------------------------------------------------------------------------
    def send(self, payload: dict, *, kind: str, briefing_id: str | None = None, to: str | None = None, needs_window: bool = True) -> str:
        """Send one message to the allowed recipient and record it. Returns the WhatsApp message id."""
        self._ready()
        number = recipient(self.cfg, to)
        with db.connect() as con:
            conv = db.conversation(con, number)
            open_window = db.window(con, number)["open"]
        if conv["opted_out"] and kind not in ("stop_confirmation",):
            raise WhatsAppError("refused", "The manager sent STOP. Messages resume after they send START.")
        if needs_window and payload["type"] != "template" and not open_window:
            raise WhatsAppError("window_closed", WINDOW_CLOSED)
        body = validate({"messaging_product": "whatsapp", "recipient_type": "individual", "to": number, **payload})
        try:
            response = self._request("POST", self._url(f"{self.cfg.phone_number_id}/messages"), json=body)
        except WhatsAppError as exc:
            with db.connect() as con:
                db.record_outgoing(con, kind=kind, briefing_id=briefing_id, recipient=mask(number),
                                   status="uncertain" if exc.kind == "uncertain" else "failed", error=str(exc))
                db.audit(con, "send_uncertain" if exc.kind == "uncertain" else "send_failed", f"{kind}: {exc}", briefing_id)
            raise
        wamid = (response.json().get("messages") or [{}])[0].get("id")
        if not wamid:
            raise WhatsAppError("rejected", "WhatsApp answered without a message id.")
        with db.connect() as con:
            db.record_outgoing(con, kind=kind, briefing_id=briefing_id, recipient=mask(number), status="accepted", wamid=wamid)
            db.audit(con, "message_accepted", f"{kind} message accepted by WhatsApp", briefing_id)
        return wamid

    def text(self, body: str, **kw) -> str:
        return self.send({"type": "text", "text": {"preview_url": False, "body": body}}, **kw)

    def buttons(self, body: str, buttons: list[tuple[str, str]], *, header: str | None = None, footer: str | None = None, **kw) -> str:
        inter = {"type": "button", "body": {"text": body},
                 "action": {"buttons": [{"type": "reply", "reply": {"id": i, "title": t}} for i, t in buttons]}}
        if header:
            inter["header"] = {"type": "text", "text": header}
        if footer:
            inter["footer"] = {"text": footer}          # unlike the header, Meta refuses a "type" here
        return self.send({"type": "interactive", "interactive": inter}, **kw)

    def choice_list(self, body: str, button: str, rows: list[tuple[str, str, str]], *, header: str | None = None, **kw) -> str:
        inter = {"type": "list", "body": {"text": body},
                 "action": {"button": button, "sections": [{"title": "Choose one", "rows": [
                     {"id": i, "title": t, **({"description": d} if d else {})} for i, t, d in rows]}]}}
        if header:
            inter["header"] = {"type": "text", "text": header}
        return self.send({"type": "interactive", "interactive": inter}, **kw)

    def template(self, name: str = "hello_world", language: str = "en_US", **kw) -> str:
        """A pre-approved template: the only kind allowed outside the 24-hour window (hello_world exists on test numbers)."""
        return self.send({"type": "template", "template": {"name": name, "language": {"code": language}}}, needs_window=False, **kw)

    def upload_media(self, data: bytes, filename: str, mime: str = "application/pdf") -> str:
        self._ready()
        if len(data) > MAX_MEDIA_BYTES:
            raise WhatsAppError("rejected", "The file is larger than WhatsApp allows.")
        response = self._request("POST", self._url(f"{self.cfg.phone_number_id}/media"),
                                 data={"messaging_product": "whatsapp", "type": mime}, files={"file": (filename, data, mime)})
        media_id = response.json().get("id")
        if not media_id:
            raise WhatsAppError("rejected", "WhatsApp did not return an id for the uploaded file.")
        return media_id

    def document(self, media_id: str, filename: str, caption: str = "", **kw) -> str:
        doc = {"id": media_id, "filename": filename}
        if caption:
            doc["caption"] = caption
        return self.send({"type": "document", "document": doc}, **kw)

    def download_media(self, media_id: str, allowed: tuple[str, ...]) -> tuple[bytes, str]:
        """Fetch a file a manager sent (a voice note), after checking its type and size."""
        self._ready()
        info = self._request("GET", self._url(media_id)).json()
        mime = str(info.get("mime_type", "")).split(";")[0].strip()
        if mime not in allowed:
            raise WhatsAppError("rejected", f"Files of type {mime or 'unknown'} are not accepted.")
        if int(info.get("file_size") or 0) > MAX_MEDIA_BYTES:
            raise WhatsAppError("rejected", "The file is too large.")
        url = str(info.get("url", ""))
        if not url.startswith("https://"):
            raise WhatsAppError("rejected", "WhatsApp gave an unexpected download address.")
        data = self._request("GET", url).content
        if len(data) > MAX_MEDIA_BYTES:
            raise WhatsAppError("rejected", "The file is too large.")
        return data, mime

    def sender_number(self) -> str | None:
        """The display number of the Meta test sender, for the website's QR code."""
        self._ready()
        return self._request("GET", self._url(self.cfg.phone_number_id), params={"fields": "display_phone_number"}).json().get("display_phone_number")
