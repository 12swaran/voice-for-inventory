# SAFFRON Dispatch: progress

Last updated 18 Dec 2026.

## Built

- **`whatsapp_agent/`** is a package of its own. It reads the same active dataset and ranking as the website, and changes nothing in the classifier, the detector, the priority formula or the competition files.
  - `config.py` reads settings fresh from `.env`. Sending is off by default and demo mode is on by default.
  - `contact_manager.py` holds the recipient rules: in demo mode, only the demo number; otherwise, only the allow-list.
  - `data_adapter.py` and `briefing_generator.py` build the briefing. Its numbers and top five problems match the store page. Messages that are too long are shortened to fit WhatsApp's limits.
  - `client.py` sends text, reply buttons, lists, templates, documents and media uploads.
    - Each payload is checked before it is sent.
    - Meta's error codes become plain-word messages.
    - A timeout is recorded as "not known if it went" and never retried.
  - `database.py` keeps its records in SQLite (WAL, so the two servers can share it):
    - briefings and their items;
    - outgoing messages and their delivery status (which only moves forward);
    - incoming events, saved once per Meta event id;
    - one-use button tokens and confirmations;
    - help requests, the 24-hour window, and an audit log.
  - `message_handler.py` handles buttons, lists, typed commands, Edit notes, help requests, and STOP / START.
    - Every change asks for **Confirm / Edit / Cancel** first.
    - A "reported fixed" item is only ever marked verified on the website.
    - The handler refuses buttons from old briefings, other numbers, or data that has changed since.
  - `webhook_server.py` is a separate app on port 8000 for the tunnel.
    - It handles Meta's verification and checks the HMAC signature on every call.
    - It ignores events for other phone numbers.
    - It answers at once and does the work in the background.
  - `report_sender.py` builds the one-page PDF with the existing report code, then uploads and sends it.
  - Three parts are optional and off unless set up:
    - `ai_processor.py` drafts updates with Gemini, checked against a JSON schema and checked again in code.
    - `voice_processor.py` reads voice notes with whisper.cpp on this computer.
    - `scheduler.py` sends a weekly briefing.
- **Website:**
  - `api/dispatch.py` serves the routes under `/api/dispatch/...`. It never accepts a phone number and never returns a secret.
  - **Reports → Send on WhatsApp** has three parts:
    - a connection checklist;
    - a store and team picker with a WhatsApp-style preview, and a confirm step before sending;
    - a live tracker showing delivery, acknowledgement, item status, notes, help requests, **Mark checked**, and every step.
- **Tests:** `tests/test_whatsapp.py` has 15 tests against a fake Meta.
- **Docs:** `docs/WHATSAPP_SETUP.md`.

## Checked

- **Full test suite:** 214 passed. Nothing in the tests contacts Meta.
- **Website:** the view loads with no settings and lists the missing `.env` lines. The preview matches the store page.

## Not checked yet

- **Real delivery:** no message has been sent to a real phone. That needs the Meta settings in `.env`, the webhook server and the tunnel, and an explicit go-ahead to send.
- **Voice notes:** not tried end to end. ffmpeg and whisper.cpp are not installed on this computer.
- **AI reading:** not tried against the live Gemini API. Only the checking code is tested.
