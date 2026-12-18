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
- **Real send (19 Dec 2026):** with real Meta settings, the `hello_world` test went from Meta's test number to the demo number, and it arrived on the phone. Note that the token from API Setup lasts only about 24 hours.
- **Two-way messages (19 Dec 2026):** through an ngrok tunnel, the phone's "Hi SAFFRON" and "menu" reached the webhook with valid signatures, the menu reply arrived, and Meta's sent, delivered and read receipts were recorded. This needed the app linked to the WhatsApp Business Account (`subscribed_apps`). The first reply was recorded as "not known if it went" after a one-time network stall, and it was not resent.
- **Briefing on a real phone (19 Dec 2026):** a briefing sent from the website arrived. **Acknowledge** and **View Evidence** worked, and so did the typed commands "Hii", "Menu" and "Compare". All 7 replies were delivered and read. Two fixes came out of this test. First, Meta refuses a `type` key in a button message's footer. Second, a stalled TLS handshake was being reported as "not known if it went". It is now recognised as "nothing was sent" and tried once more.

## Not checked yet

- **Reporting a fix on a real phone:** Report Fixed → Confirm on the phone, then **Mark checked** on the website. The fake-Meta tests cover it.
- **Voice notes:** not tried end to end. ffmpeg and whisper.cpp are not installed on this computer.
- **AI reading:** not tried against the live Gemini API. Only the checking code is tested.
