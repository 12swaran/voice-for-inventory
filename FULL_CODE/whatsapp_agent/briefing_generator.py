"""Turns one selection (week, region, store, team) into a saved briefing snapshot and the WhatsApp words for it.

Every number comes from data_adapter. If there are fewer than five problems only those are listed; if there are none
the message says so. Suggested next steps are the project's existing recommendations and are labelled as suggestions.
"""
from __future__ import annotations

import secrets

from whatsapp_agent import data_adapter

BODY_LIMIT = 1024          # WhatsApp interactive message body
TEXT_LIMIT = 4096          # WhatsApp text message
HEADER_LIMIT = 60
ICON = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "⚪"}


def new_id() -> str:
    return "B" + secrets.token_hex(5)


def build(week: str | None, region: str | None, store_id: str | None, department: str | None) -> dict:
    data = data_adapter.briefing_data(week, region, store_id, department)
    data["id"] = new_id()
    data["department_label"] = data["department"]
    return data


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def scope_line(b: dict) -> str:
    return f"{b['store']['name']} · {b['department_label']}"


def summary_lines(b: dict) -> list[str]:
    s = b["stats"]
    lines = [f"Store: {b['store']['name']}", f"Team: {b['department_label']}", f"Week: {b['week_label']}", "",
             f"Messages this week: {s['feedback']:,} ({s['complaints']:,} complaints)",
             f"To fix today: {s['critical']:,}  ·  Within a day: {s['high']:,}",
             f"Growing fast at one store: {len(b['emerging'])}"]
    return lines


def item_line(it: dict, short: bool = False) -> str:
    head = f"{it['no']}. {ICON.get(it['severity'], '')} *{it['problem']}*"
    if short:
        return f"{head}\n   {it['complaints']} messages · {it['urgency'].lower()}"
    return f"{head}\n   {it['urgency']} · {it['complaints']} messages · {it['stores']} {'store' if it['stores'] == 1 else 'stores'}\n   Suggested: {it['step']}"


def briefing_text(b: dict) -> str:
    """The full briefing, for a text message (WhatsApp formatting: *bold*)."""
    parts = ["*SAFFRON | Weekly operations briefing*", *summary_lines(b), ""]
    if b["items"]:
        parts.append("*Top priority fixes*")
        parts += [item_line(it) for it in b["items"]]
    else:
        parts.append("Nothing needs this team at this store this week.")
    if b["emerging"]:
        parts += ["", "*Growing fast*"] + [f"• {e['store']}: {e['problem']}, {e['observed']} when about {e['expected']} were expected"
                                           for e in b["emerging"][:3]]
    parts += ["", "Suggested steps are recommendations, not company rules. Messages are what customers wrote and have not been checked."]
    return _cut("\n".join(parts), TEXT_LIMIT)


def briefing_body(b: dict) -> str:
    """A shorter version that fits in one message with buttons (1024 characters)."""
    lines = summary_lines(b) + [""]
    if b["items"]:
        lines.append("*Top priority fixes*")
        for it in b["items"]:
            lines.append(item_line(it, short=True))
    else:
        lines.append("Nothing needs this team at this store this week.")
    body = "\n".join(lines)
    while len(body) > BODY_LIMIT and len(lines) > 8:
        lines.pop()
        body = "\n".join(lines + ["…and more in the report."])
    return _cut(body, BODY_LIMIT)


def item_card(b: dict, it: dict) -> str:
    lines = [f"{ICON.get(it['severity'], '')} *{it['problem']}*", "",
             f"How soon: {it['urgency']}", f"Messages: {it['complaints']} at {it['stores']} {'store' if it['stores'] == 1 else 'stores'}",
             f"Change: {it['change']}", f"Suggested action: {it['step']}"]
    return _cut("\n".join(lines), BODY_LIMIT)


def evidence_text(b: dict, it: dict | None = None) -> str:
    chosen = [it] if it else b["items"]
    if not chosen:
        return "There is no evidence to show: nothing needs this team at this store this week."
    out = [f"*Evidence · {scope_line(b)} · {b['week_label']}*"]
    for x in chosen:
        out += ["", f"*{x['no']}. {x['problem']}*: {x['complaints']} messages"]
        for e in x.get("examples", [])[:3 if it else 1]:
            out.append(f"• {e['id']} ({e['channel']}, {e['store']}): “{e['text']}”")
        more = len(x["evidence_ids"]) - len(x.get("examples", [])[:3 if it else 1])
        if more > 0:
            out.append(f"  …{more} more in Zenvo")
    return _cut("\n".join(out), TEXT_LIMIT)


def compare_text(b: dict) -> str:
    now, before = b["stats"], b["last_week"]

    def change(k):
        d = now[k] - before[k]
        return "same as last week" if d == 0 else f"{'+' if d > 0 else ''}{d} on last week"
    return "\n".join([f"*This week vs last week · {scope_line(b)}*",
                      f"Messages: {now['feedback']} ({change('feedback')})",
                      f"Complaints: {now['complaints']} ({change('complaints')})",
                      f"To fix today: {now['critical']} ({change('critical')})",
                      f"Within a day: {now['high']} ({change('high')})"])


def emerging_text(b: dict) -> str:
    if not b["emerging"]:
        return f"No store is showing a problem growing unusually fast for {scope_line(b)} this week."
    return "\n".join([f"*Growing fast · {b['week_label']}*"] + [f"• {e['store']}: {e['problem']}, {e['observed']} messages when about {e['expected']} were expected"
                                                               for e in b["emerging"]])


def critical_text(b: dict) -> str:
    crit = [it for it in b["items"] if it["severity"] == "critical"]
    if not crit:
        return f"Nothing to fix today for {scope_line(b)} this week. {b['stats']['high']} messages should be handled within a day."
    return "\n".join([f"*To fix today · {scope_line(b)}*"] + [item_line(it) for it in crit])
