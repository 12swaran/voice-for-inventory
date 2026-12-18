"""Exercise real detector results, bounded model choices, isolation and untrusted input."""
import json
import time
from pathlib import Path

import pandas as pd
import pytest

from voice import assistant, ghost, ghost_jobs
from voice.ghost_report import download_html

BASE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(BASE / "artifacts/feedback_enriched.csv", parse_dates=["created_at", "week_start"], low_memory=False)


@pytest.fixture(scope="module")
def alert():
    flags = pd.read_csv(BASE / "artifacts/alerts_detailed.csv")
    return flags[(flags.store_id == "ST-KXEU6") & (flags.as_of_week_start == "2026-07-06")].iloc[0]


def test_real_case_and_temporal_cutoff(data, alert):
    r = ghost.investigate(data, alert)
    assert (r["customers"], r["staff"], r["mentions"]) == (3, 1, 4)
    assert r["possible_incidents"] == 1 and r["repeated"] == 0
    assert r["history"][-1]["mentions"] == 2
    assert r["comparison"]["peer_total"] == 83 and r["comparison"]["peer_mentions"] == 3
    assert "FB-QCLDQEMR" in r["citations"]
    assert "compressor" not in r["hypothesis"] and "Store Ops" == r["owner"]
    past = data[data.week_start.le("2026-07-06")]
    earlier = ghost.investigate(past, alert)
    for k in set(r) - {"created"}:
        assert earlier[k] == r[k]
    with pytest.raises(ValueError):
        ghost.investigate(data, dict(alert, evidence_feedback_ids="FB-QCLDQEMR;FB-3VUO4DET"))


def test_key_isolation_and_private_model_context(data, alert, tmp_path, monkeypatch):
    monkeypatch.setattr(assistant, "SETTINGS_FILE", tmp_path/"empty")
    monkeypatch.setenv("GEMINI_API_KEY", "ask-only")
    monkeypatch.setenv("GOOGLE_API_KEY", "ask-only")
    monkeypatch.delenv("GHOST_MANAGER_API_KEY", raising=False)
    assert not ghost.configured_key()
    monkeypatch.setenv("GHOST_MANAGER_API_KEY", "investigate-only")
    calls = []

    def request(key, context, timeout):
        assert key == "investigate-only" and 0 < timeout <= 60
        outbound = json.dumps(context)
        assert all(word not in outbound for word in ("NIGHT SHIFT", "FB-", "RS Puram", "investigate-only"))
        calls.append(context)
        if len(calls) == 1:
            return {"tools":["staff", "evidence", "history"]}
        if len(calls) == 2:
            return {"tools":["owner", "peers"]}
        return {"tools":["plan"], "focus":"cooling", "citations":list(context["evidence"])}
    r = ghost.investigate(data, alert, key=ghost.configured_key(), request=request)
    assert len(calls) == 3 and r["mode"] == "Gemini"
    assert [s["tool"] for s in r["steps"]][:2] == ["staff", "evidence"]
    assert len(r["steps"]) == 8 and "investigate-only" not in json.dumps(r)
    assert "ask-only" not in download_html(r)


@pytest.mark.parametrize("problem", ["quota", "timeout", "invented", "unsupported", "duplicate", "outside"])
def test_untrusted_decisions_complete_locally(data, alert, problem):
    calls = []

    def request(key, context, timeout):
        calls.append(1)
        if problem == "quota":
            exc = RuntimeError("private-secret")
            exc.code = 429
            raise exc
        if problem == "timeout":
            raise TimeoutError
        if problem == "outside":
            return {"tools": ["send_email"]}
        if len(calls) == 1 or problem == "duplicate":
            return {"tools": ["history", "owner", "evidence"]}
        return {"tools":["plan"], "focus":"cooling" if problem == "invented" else "compressor failed",
                "citations":["E1", "nonexistent"] if problem == "invented" else ["E1","E2"]}
    r = ghost.investigate(data, alert, key="private-secret", request=request)
    assert r["mode"] == "Offline" and len(calls) <= 2
    assert len(set(x["tool"] for x in r["steps"])) == len(r["steps"]) == 8
    assert set(r["citations"]) <= set(alert.evidence_feedback_ids.split(";"))
    assert all(s not in json.dumps(r) for s in ("private-secret", "nonexistent", "compressor failed"))


def test_html_display_escapes_data_and_handles_missing_peers(data, alert):
    one = data[data.store_id_resolved.eq(alert.store_id) & data.week_start.eq("2026-07-06")].copy()
    one["text"] = "<script>alert('unsafe')</script>"
    one["channel"] = "in_app"
    r = ghost.investigate(one, alert)
    assert r["history"][-1]["mentions"] is None and r["comparison"]["stores"] == 0
    assert r["staff"] == 0 and r["repeated"] == 3
    assert "<script>" not in download_html(r) and "&lt;script&gt;" in download_html(r)


def test_jobs_persist_per_revision_and_store(data, alert, monkeypatch, tmp_path):
    monkeypatch.setattr(ghost_jobs, "configured_key", lambda: "")
    def finish(revision):
        job = ghost_jobs.schedule(data, alert, revision, tmp_path/"test.db")
        for _ in range(100):
            if job.report or job.error:
                break
            time.sleep(.02)
        assert job.saved and job.report
        return job.report
    r = finish("a")
    assert r == finish("a")
    assert r["created"] != finish("b")["created"]


def test_demo_uses_real_detector_and_never_writes_source(monkeypatch):
    monkeypatch.setattr(ghost_jobs, "configured_key", lambda: "")
    from voice.datasets import resolve_original_data_dir
    source = resolve_original_data_dir()
    before = {p: p.stat().st_mtime_ns for p in source.glob("*.csv")}
    job = ghost_jobs.Job("demo")
    report = ghost_jobs.simulate(job, source)
    assert job.detected and job.demo_count == 12 and report["simulated"]
    assert (report["staff"], report["customers"], report["issue_id"]) == (6, 6, "IT10")
    assert all(e["id"].startswith("DEMO-") for e in report["evidence"])
    assert before == {p: p.stat().st_mtime_ns for p in source.glob("*.csv")}


def test_real_gemini_sdk_transport_is_scoped(monkeypatch):
    from types import SimpleNamespace

    from google.genai import _api_client

    requests = []
    def send(self, request, options, stream=False):
        requests.append(request)
        decision = {"tools": ["history", "owner", "evidence"], "focus": "", "citations": []}
        return SimpleNamespace(headers={}, response_stream=[json.dumps({"candidates": [
            {"content": {"role": "model", "parts": [{"text": json.dumps(decision)}]}, "finishReason": "STOP"}]})])
    monkeypatch.setattr(_api_client.BaseApiClient, "_request", send)
    monkeypatch.setenv("GEMINI_API_KEY", "ask-only")
    decision = ghost._gemini("dedicated", {"mentions": 4}, 2.5)
    assert decision["tools"] == ["history", "owner", "evidence"]
    assert len(requests) == 1
    assert requests[0].headers["x-goog-api-key"] == "dedicated"
    assert "ask-only" not in json.dumps(requests[0].data)
    assert ghost.MODEL in requests[0].url


def test_model_cannot_reselect_completed_tools(monkeypatch):
    from types import SimpleNamespace

    from google.genai import _api_client
    schemas = []

    def send(self, request, options, stream=False):
        schemas.append(request.data["generationConfig"]["responseJsonSchema"]["properties"])
        decision = {"tools": ["owner"]} if len(schemas) == 1 else {"focus": "unknown", "citations": ["E1", "E2"]}
        body = {"candidates": [{"content": {"role": "model", "parts": [{"text": json.dumps(decision)}]},
                                "finishReason": "STOP"}]}
        return SimpleNamespace(headers={}, response_stream=[json.dumps(body)])

    monkeypatch.setattr(_api_client.BaseApiClient, "_request", send)
    ctx = {"remaining": {"owner": "", "plan": "", "staff": ""}, "findings": {"history": "done", "evidence": "done"},
           "focus": {"unknown": "Insufficient evidence"}, "evidence": {"E1": {}, "E2": {}}}
    assert ghost._gemini("dedicated", ctx, 2)["tools"] == ["owner"]
    assert schemas[0]["tools"]["items"]["enum"] == ["owner"]
    del ctx["remaining"]["owner"]
    assert ghost._gemini("dedicated", ctx, 2)["tools"] == ["plan"]
    assert set(schemas[1]) == {"focus", "citations"}
