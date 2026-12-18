"""Extended tests for Voice of Store dashboard, causal history, filters, and workflow persistence."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
FULL_CODE = ROOT / "FULL_CODE"
if str(FULL_CODE) not in sys.path:
    sys.path.insert(0, str(FULL_CODE))

from voice import dashboard_data as dashboard_app
from voice.backend import summary
from voice.workflow import (
    WORKFLOW_STATUSES,
    alert_item_key,
    attach_local_state,
    delete_human_correction,
    feedback_item_key,
    get_audit_log,
    get_human_corrections,
    get_workflow_status,
    get_workflow_statuses,
    init_db,
    upsert_human_correction,
    upsert_workflow_status,
    workflow_summary,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_master_and_alerts() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.read_csv(
        FULL_CODE / "artifacts" / "feedback_enriched.csv",
        parse_dates=["created_at", "week_start", "week_end"],
        low_memory=False,
    )
    alerts = pd.read_csv(FULL_CODE / "artifacts" / "alerts_detailed.csv")
    return m, alerts


# ==============================================================================
# Workflow & human correction persistence tests
# ==============================================================================
def test_workflow_status_crud_and_validation(tmp_path):
    db = tmp_path / "local_state" / "workflow.db"
    init_db(db)
    assert db.exists()

    fb_key = feedback_item_key("FB-TEST001")
    saved = upsert_workflow_status(
        fb_key,
        "in_progress",
        item_type="feedback",
        owner="Store Ops",
        notes="Inspecting chiller temperature logs",
        updated_by="Shift Manager",
        feedback_id="FB-TEST001",
        store_id="ST-KXEU6",
        issue_type_id="IT10",
        db_path=db,
    )
    assert saved["status"] == "in_progress"
    fetched = get_workflow_status(fb_key, db_path=db)
    assert fetched is not None
    assert fetched["owner"] == "Store Ops"
    assert fetched["notes"] == "Inspecting chiller temperature logs"

    al_key = alert_item_key("2026-05-11", "ST-D69EG", "IT17")
    upsert_workflow_status(
        al_key,
        "acknowledged",
        item_type="alert",
        owner="Merchandising",
        notes="Quarantining atta batch",
        updated_by="Regional Lead",
        as_of_week_start="2026-05-11",
        store_id="ST-D69EG",
        issue_type_id="IT17",
        db_path=db,
    )

    fb_rows = get_workflow_statuses("feedback", db_path=db)
    al_rows = get_workflow_statuses("alert", db_path=db)
    assert len(fb_rows) == 1
    assert len(al_rows) == 1
    assert set(WORKFLOW_STATUSES) >= {"open", "acknowledged", "in_progress", "resolved", "dismissed"}

    with pytest.raises(ValueError):
        upsert_workflow_status(fb_key, "invalid_state", db_path=db)
    with pytest.raises(ValueError):
        upsert_workflow_status(fb_key, "open", item_type="unknown", db_path=db)


def test_human_corrections_separate_and_immutable_official(tmp_path):
    db = tmp_path / "local_state" / "workflow.db"
    pred_path = ROOT / "submission" / "R5_predictions.csv"
    enr_path = FULL_CODE / "artifacts" / "feedback_enriched.csv"
    pred_hash_before = _sha256(pred_path)
    enr_hash_before = _sha256(enr_path)

    m, _ = _load_master_and_alerts()
    sample = m.head(5).copy()
    target = sample.iloc[0]

    upsert_human_correction(
        target["feedback_id"],
        official_issue_type_id=str(target["issue_type_id"]),
        official_severity=str(target["severity"]),
        official_actionable=int(target["actionable"]),
        corrected_issue_type_id="IT08",
        corrected_severity="critical",
        corrected_actionable=1,
        corrected_store_id="ST-01XF3",
        correction_reason="Tamil complaint indicates child slip hazard",
        reviewer="QA Analyst",
        db_path=db,
    )
    upsert_workflow_status(
        feedback_item_key(target["feedback_id"]),
        "resolved",
        item_type="feedback",
        owner="Safety Team",
        feedback_id=target["feedback_id"],
        db_path=db,
    )

    with pytest.raises(ValueError):
        upsert_human_correction(
            target["feedback_id"],
            official_issue_type_id=str(target["issue_type_id"]),
            official_severity=str(target["severity"]),
            official_actionable=int(target["actionable"]),
            corrected_issue_type_id="IT08",
            corrected_severity="extreme",
            corrected_actionable=1,
            db_path=db,
        )

    merged = attach_local_state(sample, db_path=db)
    row = merged[merged["feedback_id"].eq(target["feedback_id"])].iloc[0]

    # Official columns remain untouched
    assert row["issue_type_id"] == target["issue_type_id"]
    assert row["severity"] == target["severity"]
    assert int(row["actionable"]) == int(target["actionable"])
    assert row["store_id_resolved"] == target["store_id_resolved"]

    # Separate overlay columns reflect human annotation & workflow status
    assert bool(row["has_human_correction"]) is True
    assert row["human_issue_type_id"] == "IT08"
    assert row["human_severity"] == "critical"
    assert int(row["human_actionable"]) == 1
    assert row["human_store_id"] == "ST-01XF3"
    assert row["workflow_status"] == "resolved"
    assert row["workflow_owner"] == "Safety Team"

    # Untouched rows default cleanly
    other = merged[merged["feedback_id"].ne(target["feedback_id"])].iloc[0]
    assert bool(other["has_human_correction"]) is False
    assert other["workflow_status"] == "unassigned"

    # Audit log & summary
    audit = get_audit_log(db_path=db)
    assert len(audit) == 2
    ws = workflow_summary(db_path=db)
    assert ws["human_corrections"] == 1
    assert ws["status_counts"]["resolved"] == 1

    # Delete correction
    assert delete_human_correction(target["feedback_id"], reviewer="QA Lead", db_path=db) is True
    assert get_human_corrections(db_path=db).empty
    assert len(get_audit_log(db_path=db)) == 3

    # Official submissions & artifacts were never modified
    assert _sha256(pred_path) == pred_hash_before
    assert _sha256(enr_path) == enr_hash_before


# ==============================================================================
# Causal alert history, first detected week, severity, and filter tests
# ==============================================================================
def test_causal_alert_history_excludes_future_weeks():
    m, alerts = _load_master_and_alerts()

    # Selecting 2026-05-11 must NOT return 2026-05-18 or later alerts
    causal_may11 = dashboard_app.causal_alerts_up_to(alerts, "2026-05-11")
    assert not causal_may11.empty
    assert (pd.to_datetime(causal_may11["as_of_week_start"]) <= pd.Timestamp("2026-05-11")).all()
    assert "2026-05-18" not in set(causal_may11["as_of_week_start"])

    # Causal weekly series for ST-D69EG / IT17 as of 2026-05-11 must stop at 2026-05-11
    hist = dashboard_app.causal_alert_history(m, "ST-D69EG", "IT17", "2026-05-11")
    assert not hist.empty
    assert hist["week_start"].max() == pd.Timestamp("2026-05-11")
    assert (hist["week_start"] <= pd.Timestamp("2026-05-11")).all()
    # The 25-complaint week on 2026-05-18 must NOT appear in the 2026-05-11 causal series
    assert pd.Timestamp("2026-05-18") not in set(hist["week_start"])
    assert int(hist.loc[hist["week_start"] == pd.Timestamp("2026-05-11"), "complaints"].iloc[0]) == 5


def test_first_detected_week_and_severity_badges():
    _, alerts, _ = dashboard_app.load_artifacts()
    repeat_row = alerts[
        (alerts["store_id"] == "ST-D69EG")
        & (alerts["issue_type_id"] == "IT17")
        & (alerts["as_of_week_start"] == "2026-05-18")
    ].iloc[0]
    assert repeat_row["first_detected_week"] == "2026-05-11"
    assert int(repeat_row["weeks_since_first"]) == 1
    assert "+1w" in repeat_row["detection_stage"]

    assert [dashboard_app.urgency_words(s) for s in dashboard_app.SEVERITY_ORDER] == ["Fix today", "Fix within a day", "Fix this week", "Minor"]


def test_complete_filters_and_backend_summary_compatibility():
    m, _, _ = dashboard_app.load_artifacts()
    m_state = attach_local_state(m)
    week = pd.Timestamp("2026-05-18")

    # Backend summary compatibility check
    s_default = summary(m, week)
    s_by_dept = summary(m, week, group="owner_function")
    assert not s_default.empty and not s_by_dept.empty
    assert {"issue_type_id", "issue_type", "owner_function", "complaints", "rate_pct", "priority", "recommended_action"} <= set(s_default.columns)

    # Filter: serious multilingual
    sm = dashboard_app.apply_feedback_filters(
        m_state,
        review_filter="Serious multilingual (non-en high/critical)",
    )
    assert not sm.empty
    assert (sm["lang"] != "en").all()
    assert sm["severity"].isin(["high", "critical"]).all()

    # Filter: unresolved store + channel + language + actionability + date range
    unres = dashboard_app.apply_feedback_filters(
        m_state,
        start_date="2026-05-18",
        end_date="2026-05-24",
        store_filter="Unresolved / Unknown store",
        channel_filter=["in_app", "online_review"],
        lang_filter=["hi", "ta", "mr"],
        actionability_filter="Not actionable (0)",
    )
    assert not unres.empty
    assert unres["store_id_resolved"].isna().all()
    assert unres["channel"].isin(["in_app", "online_review"]).all()
    assert unres["lang"].isin(["hi", "ta", "mr"]).all()
    assert unres["actionable"].eq(0).all()
    assert (unres["created_at"].dt.date >= pd.Timestamp("2026-05-18").date()).all()
    assert (unres["created_at"].dt.date <= pd.Timestamp("2026-05-24").date()).all()


# ==============================================================================
# The website's API, end to end
# ==============================================================================
@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from api.main import app
    with TestClient(app) as c:
        yield c


def test_website_flows_and_persistence(tmp_path, monkeypatch, client):
    db_path = tmp_path / "local_state" / "workflow.db"
    monkeypatch.setenv("VOS_WORKFLOW_DB", str(db_path))
    pred_path = ROOT / "submission" / "R5_predictions.csv"
    pred_hash_before = _sha256(pred_path)

    # 1. Warnings on an alert-bearing week only show what was known by that Sunday
    w = client.get("/api/warnings", params={"week": "2026-05-11"}).json()
    assert w["week_label"] == "11 May 2026" and len(w["current"]) == 1
    assert all(h["week"] <= "2026-05-11" for h in w["history"])
    detail = client.get("/api/warnings/detail", params={"week": "2026-05-11", "key": w["current"][0]["key"]}).json()
    assert detail["known_on"] == "17 May 2026" and detail["evidence"]

    # 2. Weekly report for one region, 3. one store
    assert client.get("/api/reports", params={"week": "2026-05-11", "region": "South"}).status_code == 200
    store = client.get("/api/stores", params={"week": "2026-05-11"}).json()["stores"][0]["id"]
    assert client.get("/api/store", params={"id": store, "week": "2026-05-11"}).json()["id"] == store

    # 4. What to fix, for one team
    fix = client.get("/api/fix", params={"week": "2026-05-11", "team": "Store Ops"}).json()
    assert fix["items"] and {i["team"] for i in fix["items"]} == {"Store Ops"}

    # 5. Needs checking: serious messages not in English, then a correction saved on this computer
    review = client.get("/api/messages", params={"week": "2026-05-11", "preset": "review", "review": "serious_not_english"}).json()
    assert review["total"] and all(i["language"] != "English" for i in review["items"])
    target = review["items"][0]
    saved = client.post("/api/corrections", json={"feedback_id": target["id"], "problem_id": "IT08", "severity": "critical",
                                                  "actionable": 1, "reason": "Verified Tamil safety hazard", "reviewer": "QA"})
    assert saved.status_code == 200
    hc = get_human_corrections(db_path=db_path)
    assert len(hc) == 1 and hc.iloc[0]["correction_reason"] == "Verified Tamil safety hazard"

    # 6. Search: a date range plus language and urgency filters
    found = client.get("/api/messages", params={"week": "2026-05-11", "when": "range", "start": "2026-05-01", "end": "2026-05-17",
                                                "lang": "ta", "severity": "critical"}).json()
    assert found["total"] and all(i["severity"] == "critical" and i["language"] == "Tamil" for i in found["items"])
    assert all("2026-05-01" <= i["when"][:10] <= "2026-05-17" for i in found["items"])

    # 7. The judges' records count the saved correction, and it can be removed again
    assert client.get("/api/lab/method").json()["corrections"] == 1
    assert client.request("DELETE", f"/api/corrections/{target['id']}", params={"reviewer": "QA"}).status_code == 200
    assert get_human_corrections(db_path=db_path).empty

    # Official submission file untouched
    assert _sha256(pred_path) == pred_hash_before


def test_responsibility_view_matches_the_evidence_files(client):
    """Fault F7: precision statements and the per-language table come from the committed JSON files."""
    import json

    from voice.escalation import escalation_rule, load_evidence, precision_statement
    s = client.get("/api/lab/scores").json()
    val = load_evidence("validation")
    ins = json.loads((ROOT / "FULL_CODE" / "artifacts" / "score.json").read_text(encoding="utf-8"))
    assert s["precision_statement"] == precision_statement() and s["escalation_rule"] == escalation_rule()
    assert s["methods"][0]["marked"] == val["precision_statement"]["escalated_records"]
    assert s["methods"][0]["truly"] == round(100 * val["precision_statement"]["escalated_truly_actionable"], 1)
    assert s["methods"][-1]["test"] == "In-sample (not a generalisation estimate)"
    assert s["methods"][-1]["marked"] == ins["precision_statement"]["escalated_records"]
    assert [x["language"] for x in s["languages"]] == [v["name"] for v in val["language"].values()] and len(s["languages"]) == 4
    assert [x["score"] for x in s["languages"]] == [round(v["classification_score"], 3) for v in val["language"].values()]
    assert s["primary_oof"] == round(load_evidence("score_oof")["primary_score"], 3)


def test_chain_wide_scope_and_appendix_downloads(client):
    r = client.get("/api/reports", params={"week": "2026-05-18", "region": "Chain-wide (no store)"}).json()
    kinds = {f["kind"] for f in r["files"] if f["available"]}
    assert {"brief_pdf", "brief_html", "appendix_pdf", "appendix_html"} <= kinds
    for kind in kinds:
        f = client.get("/api/reports/file", params={"week": "2026-05-18", "region": "Chain-wide (no store)", "scope": r["scope"], "kind": kind})
        assert f.status_code == 200 and len(f.content) > 500, kind


def test_unsure_cutoff_shown_is_the_models_own():
    import json
    card = json.loads((FULL_CODE / "trained_models" / "model_card.json").read_text(encoding="utf-8"))
    assert dashboard_app.review_margin() == card["review_margin"]
    assert not list((FULL_CODE / "web" / "src").rglob("*0.54*"))
    assert "0.54" not in "".join(p.read_text(encoding="utf-8") for p in (FULL_CODE / "web" / "src").rglob("*.tsx"))
