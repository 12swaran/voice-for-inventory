"""Emailing each team its problems (api/team_mail.py). Nothing here sends an email: the browser does that with EmailJS."""
import base64
import json
import re
import subprocess
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import team_mail
from api.main import app
from voice import dashboard_data as dd

ROOT = Path(__file__).resolve().parents[2]
WEEK = "2026-09-07"
TEAMS = ["Digital", "HR", "Merchandising", "Store Ops", "Supply Chain"]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(team_mail, "STATE_ROOT", tmp_path)
    with TestClient(app) as c:
        yield c


def test_settings_come_from_the_private_file(client, monkeypatch):
    values = {"EMAILJS_PUBLIC_KEY": "pk", "EMAILJS_SERVICE_ID": "service_x", "EMAILJS_TEMPLATE_ID": ""}
    monkeypatch.setattr(team_mail, "setting", lambda name: values.get(name, ""))
    cfg = client.get("/api/email/config").json()
    assert not cfg["ready"] and cfg["missing"] == ["EMAILJS_TEMPLATE_ID"] and cfg["service_id"] == "service_x"
    values["EMAILJS_TEMPLATE_ID"] = "template_x"
    assert client.get("/api/email/config").json()["ready"]


def test_contacts_are_checked_and_kept_on_this_computer(client, tmp_path):
    got = client.get("/api/contacts").json()["contacts"]
    assert [c["team"] for c in got] == TEAMS and all(c["emails"] == [] for c in got)
    bad = client.put("/api/contacts", json={"contacts": [{"team": "HR", "emails": ["not-an-address"]}]})
    assert bad.status_code == 422 and "HR" in bad.json()["detail"]
    assert client.put("/api/contacts", json={"contacts": [{"team": "Sales", "emails": []}]}).status_code == 422
    ok = client.put("/api/contacts", json={"contacts": [{"team": "HR", "name": "Priya", "emails": ["hr@example.com", "hr@example.com", " lead@example.com "]}]})
    hr = next(c for c in ok.json()["contacts"] if c["team"] == "HR")
    assert hr == {"team": "HR", "name": "Priya", "emails": ["hr@example.com", "lead@example.com"]}
    assert (tmp_path / "contacts.json").is_file()
    client.put("/api/contacts", json={"contacts": [{"team": "Digital", "emails": ["d@example.com"]}]})
    after = {c["team"]: c for c in client.get("/api/contacts").json()["contacts"]}
    assert after["HR"]["emails"] == ["hr@example.com", "lead@example.com"] and after["Digital"]["emails"] == ["d@example.com"]


def test_each_team_gets_only_its_own_problems(client):
    client.put("/api/contacts", json={"contacts": [{"team": "Store Ops", "emails": ["ops@example.com"]}]})
    p = client.get("/api/email/preview", params={"week": WEEK}).json()
    assert [t["team"] for t in p["teams"]] == TEAMS
    m, _, _ = dd.load_artifacts(dd.ART)
    cur = m[m["week_start"].eq(WEEK)]
    for t in p["teams"]:
        rows = team_mail.needs_action(cur[cur["owner_function"].eq(t["team"])])
        assert t["counts"]["to_act"] == len(rows)
        assert t["counts"]["fix_today"] == int(rows["severity"].eq("critical").sum())
        assert all(pr["team"] == t["team"] for pr in t["problems"]) and len(t["problems"]) <= team_mail.TOP_PROBLEMS
        assert t["team"] in t["subject"] and t["file_name"] == f"Zenvo_{team_mail.slug(t['team'])}_{WEEK}.pdf"
        assert "<script" not in t["message_html"].lower()
    ops = next(t for t in p["teams"] if t["team"] == "Store Ops")
    assert ops["has_contact"] and ops["emails"] == ["ops@example.com"] and ops["counts"]["fix_today"] > 0
    assert "to fix today" in ops["subject"] and "Fix " in ops["summary"]
    assert not next(t for t in p["teams"] if t["team"] == "HR")["has_contact"]


def pdf_text(pdf: bytes) -> bytes:
    """The text drawn on the page: the PDF's compressed streams, unpacked."""
    out = b""
    for raw in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", pdf, re.DOTALL):
        try:
            out += zlib.decompress(raw)
        except zlib.error:
            out += raw
    return out


def test_team_report_is_small_and_about_the_team(client):
    p = client.get("/api/email/preview", params={"week": WEEK}).json()
    for t in p["teams"]:
        r = client.get("/api/email/team.pdf", params={"week": WEEK, "team": t["team"]})
        assert r.status_code == 200 and r.content[:5] == b"%PDF-" and len(r.content) < 40_000
        assert len(base64.b64encode(r.content)) + len(t["message_html"].encode()) < team_mail.LIMIT_BYTES and t["fits"]
    brief = pdf_text(client.get("/api/email/team.pdf", params={"week": WEEK, "team": "Store Ops"}).content)
    assert b"Store Ops team" in brief and b"chain-wide brief" not in brief and b"What to fix, team Store Ops" in brief
    assert b"IT29" not in brief                                   # a Digital warning stays out of the Store Ops report
    assert client.get("/api/email/team.pdf", params={"week": WEEK, "team": "Nobody"}).status_code == 404


def test_sent_emails_are_remembered(client, tmp_path):
    assert client.post("/api/email/sent", json={"week": WEEK, "team": "HR", "to": ["hr@example.com"], "ok": False, "error": "x"}).status_code == 200
    hr = next(t for t in client.get("/api/email/preview", params={"week": WEEK}).json()["teams"] if t["team"] == "HR")
    assert hr["last_sent"] is None                                # a failed send does not count
    client.post("/api/email/sent", json={"week": WEEK, "team": "HR", "to": ["hr@example.com"], "ok": True})
    hr = next(t for t in client.get("/api/email/preview", params={"week": WEEK}).json()["teams"] if t["team"] == "HR")
    assert hr["last_sent"]["to"] == ["hr@example.com"] and (tmp_path / "email_log.json").is_file()
    other = next(t for t in client.get("/api/email/preview", params={"week": "2026-08-31"}).json()["teams"] if t["team"] == "HR")
    assert other["last_sent"] is None


def test_private_settings_and_contacts_are_never_committed():
    paths = ("FULL_CODE/.env", "FULL_CODE/local_state/contacts.json", "FULL_CODE/local_state/email_log.json")
    if (ROOT / ".git").exists():
        for path in paths:
            assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0, path
    else:
        manifest = json.loads((ROOT / "FULL_CODE/docs/PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
        assert set(paths).isdisjoint(manifest)
    built = " ".join(p.read_text(encoding="utf-8", errors="ignore") for p in (ROOT / "FULL_CODE/web/dist").rglob("*.js"))
    private = [team_mail.setting(name) for name in team_mail.EMAILJS_SETTINGS.values()]     # this computer's own IDs, if set
    for value in ["EMAILJS_PUBLIC_KEY", *filter(None, private)]:
        assert value not in built
