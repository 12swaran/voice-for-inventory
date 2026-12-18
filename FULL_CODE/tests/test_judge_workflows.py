"""Regressions for the weekly briefing, cross-week search and official command."""
from datetime import date
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from voice import lab
from api.dashboard import week_history

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


def search(client, **params):
    return client.get("/api/messages", params={"week": "2026-09-21", **params}).json()


def test_historical_feedback_can_be_found_filtered_and_reset(client):
    assert [i["id"] for i in search(client, q="fb-3vuo4det", when="all")["items"]] == ["FB-3VUO4DET"]
    assert search(client, q="fb-3vuo4det", when="week")["total"] == 0
    assert [i["id"] for i in search(client, q="fb-3vuo4det", when="range", start="2026-03-01", end="2026-09-30")["items"]] == ["FB-3VUO4DET"]
    assert search(client, q="fb-3vuo4det", when="range", start="2026-05-18", end="2026-05-24")["total"] == 0
    found = search(client, q="ST-D69EG", when="all")
    assert found["total"] and {i["store"] for i in found["items"]} == {"Saffron Market Kankarbagh"}


def test_regional_brief_and_linked_search_share_scope(client):
    data = pd.read_csv(ROOT / "artifacts/feedback_enriched.csv", usecols=["region", "week_start", "severity"])
    latest = data.week_start.max()
    east = data[data.region.eq("East") & data.week_start.eq(latest)]
    week = latest[:10]
    metrics = {m["label"]: m["value"] for m in client.get("/api/compare", params={"week": week, "region": "East"}).json()["metrics"]}
    assert metrics["Messages"] == len(east)
    # The report's "Read the urgent messages" link opens the search for the same week and region.
    urgent = client.get("/api/messages", params={"week": week, "region": "East", "when": "week", "severity": "critical", "page_size": 100}).json()
    assert urgent["total"] == east.severity.eq("critical").sum()
    assert {i["urgency"] for i in urgent["items"]} == {"Fix today"}


def test_history_distinguishes_missing_feedback_and_zero_mentions():
    days = pd.date_range("2026-05-04", periods=4, freq="7D")
    data = pd.DataFrame({"week_start": days[[0, 2, 3]], "issue_type_id": ["A", "B", "A"], "is_operational": True})
    assert [h["count"] for h in week_history(data, days[2], "A")][-3:] == [1, None, 0]


@pytest.mark.parametrize("output", [None, "", "wrong,header\n", ",".join(lab.FLAG_FIELDS) + "\n2026-05-04,S,I,0.8,A;B\n"])
def test_invalid_detector_file_is_not_a_quiet_week(tmp_path, monkeypatch, output):
    (tmp_path / "feedback.csv").touch()

    def fake_run(cmd, **kwargs):
        if output is not None:
            Path(cmd[-1]).write_text(output)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(lab.subprocess, "run", fake_run)
    run = lab.run_detector(tmp_path, "2026-05-13")
    assert not run["ok"] and not run["csv"] and "Could not read" in run["log"]


def test_run_only_belongs_to_selected_date(monkeypatch, client):
    from api import workspace
    calls = []
    monkeypatch.setattr(workspace, "run_detector", lambda src, day: calls.append(str(day)) or {
        "ok": True, "command": "demo", "flags": pd.DataFrame(columns=lab.FLAG_FIELDS),
        "seconds": 1, "csv": ",".join(lab.FLAG_FIELDS), "log": ""})
    run = client.post("/api/lab/detector", json={"day": "2026-05-13"}).json()
    assert calls == ["2026-05-13"] and run["ok"] and run["flags"] == [] and run["monday"] == "11 May"
    assert client.get("/api/lab/detector").json()["sample"] == "2026-05-11"
    assert client.post("/api/lab/detector", json={"day": "13 May"}).status_code == 422


def test_comparison_accepts_row_order_and_numeric_format_only():
    rows = [["2026-05-11", "X", "A", 1, "a;b"], ["2026-05-11", "Y", "B", 0, "c;d"]]
    saved = pd.DataFrame(rows, columns=lab.FLAG_FIELDS)
    live = saved.iloc[::-1].astype({"confidence": float})
    assert lab.same_flags(saved, live)
    live.loc[0, "evidence_feedback_ids"] = "e;f"
    assert not lab.same_flags(saved, live)
