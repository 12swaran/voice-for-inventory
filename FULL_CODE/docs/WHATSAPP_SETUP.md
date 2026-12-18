# SAFFRON Dispatch: setting up WhatsApp

SAFFRON Dispatch sends a store manager this week's briefing on WhatsApp and records what they answer: Acknowledge, View Evidence, Need Help, Report Fixed, In Progress, or typed commands. It uses the official **Meta WhatsApp Cloud API** with Meta's free test number.

Everything else in Zenvo works without it. If none of the settings below are present, the **Reports → Send on WhatsApp** view shows what is missing, and nothing is sent.

## How it fits together

```
 Zenvo website (private)          webhook server (public via tunnel)          Meta
 127.0.0.1:8600                   127.0.0.1:8000  ◄── cloudflared ◄─────────  replies, delivery receipts
 Reports → Send on WhatsApp  ──►  whatsapp_agent  ──────────────────────────► graph.facebook.com/…/messages
            └──────────── both use local_state/whatsapp_demo.db (SQLite) ──┘
```

- Only the webhook server goes on the internet. The website stays on this computer.
- The browser never picks a phone number and never sees a token.
- In demo mode, every message goes to the single number in `WHATSAPP_DEMO_NUMBER`. A reply from any other number is recorded and ignored.

## 1. Meta: get a test number

1. Go to [developers.facebook.com](https://developers.facebook.com/), choose **My Apps → Create app**, and pick the **Business** type.
2. Add the **WhatsApp** product, then open **WhatsApp → API Setup**. Meta gives you a free test sender number.
3. On that page, copy:
   - the **Phone number ID** (not the phone number itself);
   - the **WhatsApp Business Account ID**;
   - the **temporary access token**. It expires after about a day. For longer demos, make a permanent token with a System User in Business Settings.
4. Under **To**, add your own phone number and confirm the code WhatsApp sends you. The test number can only message numbers on this list.
5. Go to **App settings → Basic** and copy the **App secret**.

Never paste the token or the app secret into a chat, a screenshot, GitHub or a coding assistant. They belong only in the private file below.

## 2. Put the settings in `FULL_CODE/.env`

That file is git-ignored and left out of the competition ZIP. If you don't have it yet, copy the blank template with `cp FULL_CODE/.env.example FULL_CODE/.env`. Then fill in these lines:

```
WHATSAPP_ENABLED=true
WHATSAPP_DEMO_MODE=true
WHATSAPP_DEMO_NUMBER=91XXXXXXXXXX          # your own number, with country code
WHATSAPP_ACCESS_TOKEN=...
WHATSAPP_PHONE_NUMBER_ID=...
WHATSAPP_BUSINESS_ACCOUNT_ID=...
WHATSAPP_APP_SECRET=...
WHATSAPP_VERIFY_TOKEN=...                  # make up any long random word; you type it into Meta in step 4
WHATSAPP_API_VERSION=v23.0
```

Optional settings:

| Setting | What it does |
|---|---|
| `WHATSAPP_AI_ENABLED=true` | Reads free-form replies ("freezer fixed, still short of staff") with Gemini. Uses the `GEMINI_API_KEY` Zenvo already has. The manager still confirms every change. |
| `WHATSAPP_WHISPER_MODEL=/path/to/ggml-base.bin` | Turns voice notes into text on this computer. Also needs `ffmpeg` and whisper.cpp (`brew install ffmpeg whisper-cpp`). |
| `WHATSAPP_SCHEDULER_ENABLED=true` | Sends a weekly briefing automatically. Set the time with `WHATSAPP_REPORT_DAY=monday`, `WHATSAPP_REPORT_HOUR=8` and `WHATSAPP_TIMEZONE=Asia/Kolkata`, and the target with `WHATSAPP_SCHEDULE_STORE=ST-…` and `WHATSAPP_SCHEDULE_DEPARTMENT=Store Ops`. It only sends while the 24-hour window is open. |
| `WHATSAPP_DEMO_MODE=false` with `WHATSAPP_ALLOWED_NUMBERS=91…,91…` | Sends outside demo mode, but still only to the listed numbers. |

## 3. Start the two servers

Run each in its own terminal, from the project folder. The first is the website:

```bash
.venv/bin/python FULL_CODE/api/main.py
```

The second is the webhook server, on 127.0.0.1:8000:

```bash
.venv/bin/python FULL_CODE/whatsapp_agent/webhook_server.py
```

## 4. Connect Meta to the webhook

1. Install Cloudflare's tunnel once:

   ```bash
   brew install cloudflared
   ```

2. Open a public address to the webhook server, and **only** to it (never port 8600):

   ```bash
   cloudflared tunnel --url http://127.0.0.1:8000
   ```

   It prints an address like `https://something-random.trycloudflare.com`. That address changes every time you restart the tunnel.

   If ngrok is already set up on your computer, `ngrok http 8000` does the same job.
3. In Meta, open **WhatsApp → Configuration → Webhook → Edit** and enter:
   - **Callback URL:** `https://something-random.trycloudflare.com/webhook`
   - **Verify token:** the same value as `WHATSAPP_VERIFY_TOKEN`
   In Meta's newer layout this page is under **Use cases → Connect with customers through WhatsApp → Customize → Configuration**.
4. Press **Verify and save**, then **subscribe** to the `messages` field.
5. Link your app to your WhatsApp Business Account, once. On a test number Meta often skips this, and then your real messages never reach the webhook, even though Meta's **Test** button works. In Graph API Explorer, with your app and token, send **POST** to `<WHATSAPP_BUSINESS_ACCOUNT_ID>/subscribed_apps`. A **GET** to the same path should then list your app.

You do not need anything under **Production setup** (registering your own number, payment, business verification) for the demo.

Every call Meta makes is checked against `X-Hub-Signature-256` using the app secret. Calls without a valid signature are refused.

## 5. Try it

1. From your phone, send **Hi SAFFRON** to the Meta test number. WhatsApp only allows business messages within 24 hours of the person's last message. In **Reports → Send on WhatsApp**, the connection card turns green and shows when that window closes.
2. Pick a store and a team, read the preview, press **Send on WhatsApp**, and confirm.
3. On the phone, press **Acknowledge**, **View Evidence**, pick a problem, then **Report Fixed → Confirm**. The website updates within a few seconds.
4. On the website, press **Mark checked**. A fix the manager reports is never treated as verified until a person does this.

You can type any of these instead of pressing buttons: `menu`, `report`, `top issues`, `critical`, `evidence`, `emerging`, `compare`, `pdf`, `pending`, `fixed 2`, `progress 2`, `acknowledge`, `I need help`, `stop` / `start`.

**Send a test message** on the website sends Meta's pre-approved `hello_world` template. It works even before the manager has written in.

## When something goes wrong

| What you see | What to do |
|---|---|
| "The WhatsApp access token has expired or is wrong" | Make a new token in API Setup, update `WHATSAPP_ACCESS_TOKEN`, then send again. Settings are read fresh each time, so no restart is needed. |
| "Meta refused the number: add it as a test recipient" | Add the number under **To** in API Setup and confirm the code. |
| "Please send Hi SAFFRON…" | The 24-hour window is closed. Send any message from the phone. |
| Meta says the webhook could not be verified | Check that the webhook server and the tunnel are both running, that the URL ends in `/webhook`, and that the verify token matches exactly. |
| Meta's **Test** button reaches the webhook, but messages from the phone never do | Your app is not linked to the WhatsApp Business Account. Do step 4.5 (`subscribed_apps`). |
| Replies stop arriving after a restart | The tunnel address changed. Paste the new one into Meta. |
| "Not known if it went" | WhatsApp did not answer in time. The message is never resent automatically, so check the phone before sending again. |

Records are kept in `FULL_CODE/local_state/whatsapp_demo.db`. To start fresh, stop both servers and delete that file.
