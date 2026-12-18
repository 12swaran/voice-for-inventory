"""The website: how it starts, that the built pages are served, and the theme, motion and accessibility rules."""
from __future__ import annotations

from pathlib import Path
import re
import sys

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
FULL_CODE = ROOT / "FULL_CODE"
WEB = FULL_CODE / "web"
if str(FULL_CODE) not in sys.path:
    sys.path.insert(0, str(FULL_CODE))

import dashboard as launcher
from api.main import app

ROUTES = ["/", "/ask", "/fix", "/warnings", "/stores", "/reports", "/try", "/judges"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_launcher_starts_the_python_server():
    cmd = launcher.build_launch_command()
    assert cmd[0] == sys.executable
    assert Path(cmd[1]).resolve() == (FULL_CODE / "api" / "main.py").resolve()
    assert launcher.URL == "http://127.0.0.1:8600"


def test_site_answers_only_to_this_computer():
    main = (FULL_CODE / "api" / "main.py").read_text(encoding="utf-8")
    assert re.search(r'uvicorn\.run\(app, host="127\.0\.0\.1", port=8600', main)
    assert not (FULL_CODE / ".streamlit").exists() and not (FULL_CODE / "app.py").exists()


def test_the_built_pages_are_committed_and_complete():
    index = (WEB / "dist" / "index.html").read_text(encoding="utf-8")
    assets = re.findall(r'(?:src|href)="/(assets/[^"]+)"', index)
    assert any(a.endswith(".js") for a in assets) and any(a.endswith(".css") for a in assets)
    for a in assets:
        assert (WEB / "dist" / a).is_file(), a
    assert "<title>Zenvo" in index
    ignored = (WEB / ".gitignore").read_text(encoding="utf-8").split()
    assert "dist" not in ignored and "node_modules" in ignored


@pytest.mark.parametrize("route", ROUTES)
def test_every_page_address_opens_the_website(client, route):
    r = client.get(route, headers={"accept": "text/html"})
    assert r.status_code == 200 and '<div id="root">' in r.text


def test_api_and_old_json_are_kept_apart(client):
    assert "escalation_rule" in client.get("/").json()                 # scripts and the old API still get JSON
    assert client.get("/api/no-such-thing").status_code == 404
    css = next((WEB / "dist" / "assets").glob("*.css"))
    assert client.get(f"/assets/{css.name}").status_code == 200


def test_every_sidebar_page_has_a_route():
    layout = (WEB / "src" / "components" / "layout.tsx").read_text(encoding="utf-8")
    app_routes = (WEB / "src" / "App.tsx").read_text(encoding="utf-8")
    links = re.findall(r'\{ to: "([^"]+)", label:', layout)
    assert sorted(links) == sorted(ROUTES)
    for link in links:
        assert f'path="{link}"' in app_routes, link


def test_theme_motion_and_accessibility_rules():
    css = (WEB / "src" / "index.css").read_text(encoding="utf-8")
    assert ":root {" in css and ".dark {" in css                      # light and dark colours
    assert "--primary:" in css and "--urgent:" in css and "--soon:" in css
    assert "@media (prefers-reduced-motion: reduce)" in css            # calm motion can be switched off
    assert "tabular-nums" in css                                       # numbers do not jump while they count
    built = next((WEB / "dist" / "assets").glob("*.css")).read_text(encoding="utf-8")
    assert ":focus-visible" in built                                   # keyboard focus is always visible


def test_evaluation_page_reflects_eight_factor_priority_formula(client):
    m = client.get("/api/lab/method").json()
    body = m["priority_formula"] + " ".join(h["text"] for h in m["how"])
    assert "20 * actionable_frac" not in body
    assert "<95" in body
    for word in ("mean_severity_rank", "affected_stores", "emerging_alerts", "evidence_count"):
        assert word in body
    assert re.search(r"15 \* actionable_frac", body)


def test_pages_use_plain_words():
    """The pages avoid the old technical labels; the words a manager would use are there instead."""
    text = " ".join(p.read_text(encoding="utf-8") for p in (WEB / "src" / "pages").glob("*.tsx"))
    for word in ("What to fix", "Who fixes it", "What to do", "Fix today", "Needs a person to check"):
        assert word in text or word in (WEB / "src" / "components" / "shared.tsx").read_text(encoding="utf-8"), word
    for jargon in ("Emerging intelligence", "Department action centre", "workspace_page", "H_final ranking"):
        assert jargon not in text, jargon
