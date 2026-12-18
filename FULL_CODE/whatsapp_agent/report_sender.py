"""The briefing as a one-page PDF, made by the project's own report code (voice.reports), uploaded through the
WhatsApp media API and sent as a document. The PDF is only made from the same data the briefing was made from.
"""
from __future__ import annotations

import re

import pandas as pd

from voice.backend import SEVERITY, summary
from voice.reports import prepare_region_brief, render_brief_pdf
from whatsapp_agent import data_adapter
from whatsapp_agent import database as db
from whatsapp_agent.client import Client


def file_name(b: dict) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{b['store_name'] or 'All_stores'}_{b['department']}").strip("_")[:80]
    return f"SAFFRON_{slug}_{b['week']}.pdf"


def pdf(b: dict) -> bytes:
    """Build the PDF for a saved briefing row (store_id, department, week, region)."""
    if b["dataset_version"] != data_adapter.dataset()["version"]:
        raise LookupError("The data in Zenvo has changed since this briefing was made, so its PDF cannot be made. Send a new briefing.")
    region = None if b["region"] == data_adapter.dd.ALL_REGIONS else b["region"]
    d = data_adapter.scoped_data(b["week"], region, b["store_id"], b["department"])
    v = d["v"]
    # The report code puts the title in the PDF's file link, which must be plain ASCII.
    title = f"{b['store_name'] or 'All stores'} - {b['department']}".encode("ascii", "replace").decode()
    brief = prepare_region_brief(v.m, d["flags"], v.week, title, summary_fn=summary, severity_rank=SEVERITY, _region_df=d["rows"])
    cur = d["cur"]
    brief["note"] = (f"Messages this week for {b['department'].lower() if b['department'] != data_adapter.ALL_TEAMS else 'every team'} "
                     f"at {b['store_name'] or 'every store'}. "
                     f"{int(pd.to_numeric(cur['needs_review'], errors='coerce').fillna(0).sum())} need a person to check.")
    brief["appendix_note"] = "Every case is in Zenvo, on the store's page."
    return render_brief_pdf(brief)


def send_pdf(client: Client, briefing_id: str) -> str:
    with db.connect() as con:
        b = db.briefing(con, briefing_id)
    if not b:
        raise LookupError("That briefing no longer exists.")
    data = pdf(b)
    name = file_name(b)
    media_id = client.upload_media(data, name)
    wamid = client.document(media_id, name, caption=f"SAFFRON report · {b['store_name']} · {b['snapshot']['week_label']}",
                            kind="pdf", briefing_id=briefing_id)
    with db.connect() as con:
        db.audit(con, "pdf_sent", f"{name} ({len(data) // 1024} KB) submitted to WhatsApp", briefing_id)
    return wamid
