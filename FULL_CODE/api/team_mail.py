"""Emailing each team its problems for a week, with a team-only report attached (Reports → Email the teams).

The browser sends the emails with EmailJS. This file only prepares them: who gets one, what it says and the PDF, and it keeps
the team contacts and a log of what was sent. Contacts and the log stay in local_state/, which is never pushed or zipped.
The EmailJS IDs are read from the private FULL_CODE/.env at run time, so they are never built into the website's files.
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from functools import lru_cache
from html import escape
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from api.dashboard import dates, problems_json, view
from voice import dashboard_data as dd
from voice.assistant import setting
from voice.backend import SEVERITY, summary
from voice.reports import prepare_region_brief, render_brief_pdf

router = APIRouter(prefix="/api")

STATE_ROOT = Path(__file__).resolve().parents[1] / "local_state"
EMAILJS_SETTINGS = {"public_key": "EMAILJS_PUBLIC_KEY", "service_id": "EMAILJS_SERVICE_ID", "template_id": "EMAILJS_TEMPLATE_ID"}
EMAIL_RE = re.compile(r"^[^@\s,;<>]+@[^@\s,;<>]+\.[^@\s,;<>]{2,}$")
MAX_ADDRESSES = 10
TOP_PROBLEMS = 5
LIMIT_BYTES = 45_000          # EmailJS rejects large requests on the free plan; the report plus the message stay under this
_lock = threading.Lock()


# ----------------------------------------------------------------------------------------------------------------------
# Where things are kept
# ----------------------------------------------------------------------------------------------------------------------
def state_dir() -> Path:
    """local_state/ for the original data, local_state/datasets/<key>/ for a processed one, like the corrections database."""
    key = dd.active_dataset()["dataset_key"]
    if not key or key == "original":
        return STATE_ROOT
    if "/" in key or "\\" in key or ".." in key:
        raise HTTPException(400, "Unexpected dataset name.")
    return STATE_ROOT / "datasets" / key


def _read(name: str, default):
    try:
        return json.loads((state_dir() / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(name: str, data) -> None:
    path = state_dir() / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def teams() -> list[str]:
    """Teams named in the data, without the bucket for messages nobody can act on."""
    m, _, _, _ = _base()
    return sorted(t for t in m["owner_function"].dropna().astype(str).unique() if not t.lower().startswith("none"))


def _base():
    from api.dashboard import base_data
    return base_data()


# ----------------------------------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------------------------------
@router.get("/email/config")
def email_config() -> dict:
    values = {k: setting(env) for k, env in EMAILJS_SETTINGS.items()}
    missing = [EMAILJS_SETTINGS[k] for k, v in values.items() if not v]
    return {"ready": not missing, "missing": missing, **values}


# ----------------------------------------------------------------------------------------------------------------------
# Contacts
# ----------------------------------------------------------------------------------------------------------------------
class Contact(BaseModel):
    team: str
    name: str = Field("", max_length=80)
    emails: list[str] = Field(default_factory=list)


class Contacts(BaseModel):
    contacts: list[Contact]


def saved_contacts() -> dict[str, dict]:
    raw = _read("contacts.json", {})
    return raw if isinstance(raw, dict) else {}


@router.get("/contacts")
def get_contacts() -> dict:
    saved = saved_contacts()
    return {"contacts": [{"team": t, "name": saved.get(t, {}).get("name") or t,
                          "emails": saved.get(t, {}).get("emails", [])} for t in teams()]}


@router.put("/contacts")
def put_contacts(body: Contacts) -> dict:
    known = set(teams())
    clean: dict[str, dict] = {}
    for c in body.contacts:
        if c.team not in known:
            raise HTTPException(422, f"There is no team called {c.team} in this data.")
        emails = list(dict.fromkeys(e.strip() for e in c.emails if e.strip()))
        bad = [e for e in emails if not EMAIL_RE.match(e)]
        if bad:
            raise HTTPException(422, f"{c.team}: {bad[0]} is not an email address.")
        if len(emails) > MAX_ADDRESSES:
            raise HTTPException(422, f"{c.team}: use at most {MAX_ADDRESSES} addresses.")
        clean[c.team] = {"name": c.name.strip() or c.team, "emails": emails}
    with _lock:
        saved = saved_contacts()
        saved.update(clean)
        _write("contacts.json", saved)
    return get_contacts()


# ----------------------------------------------------------------------------------------------------------------------
# What each team gets
# ----------------------------------------------------------------------------------------------------------------------
def slug(team: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", team).strip("-")


def file_name(team: str, week: pd.Timestamp) -> str:
    return f"Zenvo_{slug(team)}_{week:%Y-%m-%d}.pdf"


def needs_action(rows: pd.DataFrame) -> pd.DataFrame:
    """The same rule as the Reports page's team chart: a clear action to take, or serious."""
    return rows[rows["actionable"].eq(1) | rows["severity"].isin(["high", "critical"])]


@lru_cache(maxsize=64)
def _team_pdf(token: str, art: str, week: str, team: str) -> bytes:
    v = view(week, None)
    rows = v.m[v.m["owner_function"].eq(team)]
    flags = v.alerts[v.alerts["owner_function"].eq(team)] if not v.alerts.empty and "owner_function" in v.alerts else v.alerts
    cur = rows[rows["week_start"].eq(v.week)]
    brief = prepare_region_brief(v.m, flags, v.week, f"{team} team", summary_fn=summary, severity_rank=SEVERITY, _region_df=rows)
    brief["note"] = (f"Every message this week about a problem {team} handles, in every region, "
                     f"{int(cur['store_id_resolved'].isna().sum())} of them without a store named. "
                     f"{int(pd.to_numeric(cur['needs_review'], errors='coerce').fillna(0).sum())} need a person to check.")
    brief["appendix_note"] = f"Every case is in Zenvo: What to fix, team {team}."
    return render_brief_pdf(brief)


def team_pdf(week: pd.Timestamp, team: str) -> bytes:
    art = dd.active_artifacts_dir()
    return _team_pdf(dd.cache_token(art), str(art), week.strftime("%Y-%m-%d"), team)


def base64_size(n: int) -> int:
    return 4 * ((n + 2) // 3)


def message(team: str, name: str, week: pd.Timestamp, counts: dict, problems: list[dict], warnings: list[dict]) -> tuple[str, str, str]:
    """Subject, plain one-line summary and the email body (HTML, every value escaped)."""
    when = dates(week)
    if counts["fix_today"]:
        subject = f"{team}: {counts['fix_today']} to fix today, week of {when}"
    else:
        subject = f"{team}: {counts['to_act']} messages to look at, week of {when}"
    soon = [f"{n} today" if k == "fix_today" else f"{n} within a day"
            for k, n in (("fix_today", counts["fix_today"]), ("within_day", counts["within_day"])) if n]
    line = f"{counts['to_act']} {'message needs' if counts['to_act'] == 1 else 'messages need'} your team"
    line += f". Fix {' and '.join(soon)}." if soon else "."
    cell = "padding:6px 8px;border-bottom:1px solid #e5e7eb;vertical-align:top;text-align:left"
    rows = "".join(
        f"<tr><td style='{cell};white-space:nowrap'><b>{escape(p['urgency'])}</b></td>"
        f"<td style='{cell}'>{escape(p['problem'])}<br><span style='color:#6b7280'>{p['complaints']} messages, "
        f"{p['stores']} {'store' if p['stores'] == 1 else 'stores'}</span></td>"
        f"<td style='{cell}'>{escape(p['step'])}</td></tr>" for p in problems)
    warn = "".join(f"<li>{escape(w['store'])}: {escape(w['problem'])}, {w['observed']} messages when about {w['expected']} were expected.</li>"
                   for w in warnings)
    body = (
        f"<p>Here is what customers and staff told us this week ({escape(when)}) about the things {escape(team)} looks after.</p>"
        f"<p><b>{escape(line)}</b></p>"
        + (f"<p>Start with these:</p><table style='border-collapse:collapse;font-size:14px'>"
           f"<tr><th style='{cell}'>How soon</th><th style='{cell}'>Problem</th><th style='{cell}'>What to do</th></tr>{rows}</table>"
           if problems else "<p>Nothing needs your team this week.</p>")
        + (f"<p><b>Growing fast at one store</b></p><ul>{warn}</ul>" if warn else "")
        + f"<p>The attached report ({escape(file_name(team, week))}) has the details and the customers' own words. "
          f"Every case is in Zenvo under What to fix.</p>"
        + "<p style='color:#6b7280;font-size:12px'>Sent from Zenvo. Messages are what people wrote and have not been checked. "
          "The next steps are suggestions, not company rules.</p>"
    )
    return subject, line, body


def last_sent(week: str, team: str) -> dict | None:
    hits = [e for e in _read("email_log.json", []) if e.get("week") == week and e.get("team") == team and e.get("ok")]
    return hits[-1] if hits else None


@router.get("/email/preview")
def email_preview(week: str | None = None) -> dict:
    v = view(week, None)
    w = v.week.strftime("%Y-%m-%d")
    saved = saved_contacts()
    out = []
    for team in teams():
        rows = v.scoped[v.scoped["owner_function"].eq(team)]
        cur = rows[rows["week_start"].eq(v.week)]
        act = needs_action(cur)
        counts = {"messages": len(cur), "to_act": len(act), "fix_today": int(act["severity"].eq("critical").sum()),
                  "within_day": int(act["severity"].eq("high").sum())}
        ff = v.ff[v.ff["owner_function"].eq(team)] if not v.ff.empty else v.ff
        top = summary(rows, v.week, flags=ff)
        problems = problems_json(top.head(TOP_PROBLEMS)) if not top.empty else []
        warnings = [{"store": str(r.get("store_name") or r["store_id"]), "problem": str(r.get("issue_type") or r["issue_type_id"]),
                     "observed": int(round(float(r["observed"]))), "expected": round(float(r["expected"]), 1)}
                    for r in ff.to_dict("records")]
        contact = saved.get(team, {})
        name = contact.get("name") or team
        subject, line, body = message(team, name, v.week, counts, problems, warnings)
        pdf = team_pdf(v.week, team)
        size = base64_size(len(pdf)) + len(body.encode("utf-8"))
        out.append({
            "team": team, "to_name": name, "emails": contact.get("emails", []), "has_contact": bool(contact.get("emails")),
            "counts": counts, "problems": problems, "warnings": len(warnings),
            "subject": subject, "summary": line, "message_html": body,
            "file_name": file_name(team, v.week), "pdf_bytes": len(pdf), "fits": size <= LIMIT_BYTES,
            "has_news": counts["to_act"] > 0, "last_sent": last_sent(w, team),
        })
    return {"week": w, "week_label": dates(v.week), "teams": out, "limit_bytes": LIMIT_BYTES}


@router.get("/email/team.pdf")
def email_team_pdf(team: str, week: str | None = None) -> Response:
    if team not in teams():
        raise HTTPException(404, f"There is no team called {team} in this data.")
    v = view(week, None)
    return Response(team_pdf(v.week, team), media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="{file_name(team, v.week)}"'})


# ----------------------------------------------------------------------------------------------------------------------
# What was sent
# ----------------------------------------------------------------------------------------------------------------------
class Sent(BaseModel):
    week: str
    team: str
    to: list[str]
    ok: bool
    error: str = Field("", max_length=500)


@router.post("/email/sent")
def email_sent(body: Sent) -> dict:
    if body.team not in teams():
        raise HTTPException(404, f"There is no team called {body.team} in this data.")
    entry = {**body.model_dump(), "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with _lock:
        log = _read("email_log.json", [])
        log = (log if isinstance(log, list) else [])[-499:] + [entry]
        _write("email_log.json", log)
    return entry
