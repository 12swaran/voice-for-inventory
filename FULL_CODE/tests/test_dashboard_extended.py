"""Extended tests for Voice of Store dashboard, causal history, filters, and workflow persistence."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
FULL_CODE = ROOT / "FULL_CODE"
if str(FULL_CODE) not in sys.path:
    sys.path.insert(0, str(FULL_CODE))

import app as dashboard_app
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


def go(at, page: str, view: str | None = None) -> None:
    """Open a workspace and, when it has several views, one of them."""
    at.radio(key="workspace_page").set_value(page).run(timeout=30)
    if view:
        [r for r in at.main.radio if r.label == "View"][0].set_value(view).run(timeout=30)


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

    for sev in dashboard_app.SEVERITY_ORDER:
        badge = dashboard_app.severity_badge_html(sev)
        assert dashboard_app.SEVERITY_COLORS[sev] in badge
        assert dashboard_app.SEVERITY_LABELS[sev] in badge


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
# Streamlit AppTest interactive end-to-end tests
# ==============================================================================
def test_apptest_interactive_flows_and_persistence(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "local_state" / "workflow.db"
    monkeypatch.setenv("VOS_WORKFLOW_DB", str(db_path))

    pred_path = ROOT / "submission" / "R5_predictions.csv"
    pred_hash_before = _sha256(pred_path)

    at = AppTest.from_file(str(FULL_CODE / "app.py")).run(timeout=30)
    assert not at.exception

    # 1. Emerging intelligence on an alert-bearing week (2026-05-11)
    go(at, "Emerging issues")
    assert not at.exception
    at.selectbox(key="report_week").set_value(pd.Timestamp("2026-05-11")).run(timeout=30)
    assert not at.exception
    assert any("17 May 2026" in c.value for c in at.caption)
    # Tracking forms were removed: the warnings page only shows the warning and its messages
    assert not [b for b in at.button if b.label == "Save alert status"]

    # 2. Regional intelligence with a specific region selected
    go(at, "Weekly reports")
    at.selectbox(key="region_filter").set_value("South").run(timeout=30)
    assert not at.exception

    # 3. Store intelligence
    go(at, "Explore", "One store")
    assert not at.exception

    # 4. Department action centre: filter department and save feedback workflow status
    go(at, "Action centre", "All complaints")
    assert not at.exception
    dept_sb = [s for s in at.selectbox if s.label == "Team"][0]
    dept_sb.set_value("Store Ops").run(timeout=30)
    assert not at.exception
    assert not [b for b in at.button if b.label == "Save workflow status"]

    # 5. Needs Review: filter to Serious multilingual and save an optional human correction
    at.selectbox(key="region_filter").set_value("All regions").run(timeout=30)
    go(at, "Action centre", "Needs review")
    assert not at.exception
    rev_sb = [s for s in at.selectbox if s.label == "Why it needs checking"][0]
    rev_sb.set_value("Serious multilingual (non-en high/critical)").run(timeout=30)
    assert not at.exception
    assert any("not in English" in w.value for w in at.warning)

    corr_reason_inputs = [t for t in at.text_input if t.label == "Correction reason"]
    assert len(corr_reason_inputs) == 1
    corr_reason_inputs[0].set_value("Verified Tamil safety hazard")
    save_hc_btns = [b for b in at.button if b.label == "Save human correction"]
    assert len(save_hc_btns) == 1
    save_hc_btns[0].click().run(timeout=30)
    assert not at.exception
    hc = get_human_corrections(db_path=db_path)
    assert len(hc) == 1
    assert hc.iloc[0]["correction_reason"] == "Verified Tamil safety hazard"

    # 6. Feedback explorer: custom date range + language/severity filters
    go(at, "Explore", "Search feedback")
    assert not at.exception
    scope_radio = [r for r in at.radio if r.label == "Date scope"][0]
    scope_radio.set_value("Custom date range").run(timeout=30)
    assert not at.exception
    lang_ms = [ms for ms in at.multiselect if ms.label == "Language"][0]
    lang_ms.set_value(["ta"]).run(timeout=30)
    sev_ms = [ms for ms in at.multiselect if ms.label == "How urgent"][0]
    sev_ms.set_value(["critical"]).run(timeout=30)
    assert not at.exception

    # 7. Evaluation & transparency reflects persisted local counts
    go(at, "Evaluation lab", "Method and records")
    assert not at.exception
    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map.get("Separate human annotations") == "1"

    # Official submission file untouched
    assert _sha256(pred_path) == pred_hash_before


def test_responsibility_view_matches_the_evidence_files():
    """Fault F7: precision statements and the per-language table come from the committed JSON files."""
    import json
    from streamlit.testing.v1 import AppTest
    from voice.escalation import escalation_rule, load_evidence, precision_statement
    at = AppTest.from_file(str(ROOT / "FULL_CODE" / "app.py"), default_timeout=60).run()
    at.radio(key="workspace_page").set_value("Evaluation lab").run()
    at.radio(key="lab_view").set_value("Scores and precision").run()
    assert not at.exception
    val = load_evidence("validation")
    ins = json.loads((ROOT / "FULL_CODE" / "artifacts" / "score.json").read_text(encoding="utf-8"))
    assert at.info[0].value == precision_statement()
    tables = [d.value for d in at.dataframe]
    precision = next(t for t in tables if "Marked actionable" in t)
    assert precision["Marked actionable"].tolist()[0] == val["precision_statement"]["escalated_records"]
    assert precision["Truly actionable"].tolist()[0] == f"{100 * val['precision_statement']['escalated_truly_actionable']:.1f}%"
    assert precision["Test"].tolist()[-1] == "In-sample, not a generalisation estimate"
    assert precision["Marked actionable"].tolist()[-1] == ins["precision_statement"]["escalated_records"]
    languages = next(t for t in tables if "Language" in t)
    assert languages["Language"].tolist() == [v["name"] for v in val["language"].values()] and len(languages) == 4
    assert languages["Classification score"].tolist() == [f"{v['classification_score']:.3f}" for v in val["language"].values()]
    text = " ".join(x.value for x in [*at.markdown, *at.warning])
    assert escalation_rule() in text and "Tamil and Marathi are weaker" in text
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Primary score, out-of-fold"] == f"{load_evidence('score_oof')['primary_score']:.3f}"


def test_chain_wide_scope_and_appendix_downloads():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "FULL_CODE" / "app.py"), default_timeout=60).run()
    at.selectbox(key="region_filter").set_value("Chain-wide (no store)").run()
    at.radio(key="workspace_page").set_value("Weekly reports").run()
    labels = [b.label for b in at.get("download_button")]
    assert not at.exception and {"Brief (PDF)", "Brief (HTML)", "Appendix (PDF)", "Appendix (HTML)"} <= set(labels)


def test_unsure_cutoff_shown_is_the_models_own():
    import json
    from pathlib import Path
    import app
    card = json.loads((Path(app.__file__).parent / "trained_models" / "model_card.json").read_text(encoding="utf-8"))
    assert app._review_margin() == card["review_margin"]
    assert "below 0.54" not in Path(app.__file__).read_text(encoding="utf-8")
