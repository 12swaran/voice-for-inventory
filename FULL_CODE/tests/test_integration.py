import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emerging.data import load_refs
from voice.backend import summary, validate
from vos_classifier.stores import StoreResolver

ROOT = Path(__file__).resolve().parents[2]


def test_schema_and_duplicates():
    fb = pd.read_csv(ROOT / "data/feedback.csv")
    refs = load_refs(ROOT / "data")
    assert validate(fb, refs)["rows"] == 39769
    with pytest.raises(ValueError):
        validate(pd.concat([fb, fb.head(1)]), refs)
    with pytest.raises(ValueError):
        validate(fb.drop(columns="text"), refs)


def test_store_evidence():
    refs = load_refs(ROOT / "data")
    res = StoreResolver(refs["store_master"])
    r = refs["store_master"].iloc[0]
    assert res.resolve_one(r.store_id, "").evidence_ok
    assert res.resolve_one(None, r.locality).evidence_ok
    assert not res.resolve_one(None, "unknown place").evidence_ok


def test_outputs_and_aggregation():
    m = pd.read_csv(ROOT / "FULL_CODE/artifacts/feedback_enriched.csv", parse_dates=["week_start"])
    p = pd.read_csv(ROOT / "submission/R5_predictions.csv")
    f = pd.read_csv(ROOT / "submission/R5_emerging_flags.csv")
    assert len(p) == len(m) == 39769 and not p.feedback_id.duplicated().any()
    assert p.severity.isin(["low", "medium", "high", "critical"]).all()
    assert p.actionable.isin([0, 1]).all()
    assert m.owner_function.notna().all()
    assert not f.duplicated(["as_of_week_start", "store_id", "issue_type_id"]).any()
    assert f.groupby("as_of_week_start").size().max() <= 3
    week = m.week_start.max()
    s = summary(m, week)
    assert s.complaints.sum() == m[m.week_start.eq(week)].is_operational.sum()
    assert len(list((ROOT / "FULL_CODE/artifacts/reports").glob("*.html"))) == 156


def test_dashboard_pages():
    """Every page's data answers for the first, a warning and the last week, in every region."""
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        meta = c.get("/api/meta").json()
        weeks = [meta["weeks"][-1]["value"], "2026-05-18", meta["weeks"][0]["value"]]
        for week in weeks:
            for region in [r["value"] for r in meta["regions"]]:
                q = {"week": week, "region": region}
                for path in (
                    "/api/home",
                    "/api/fix",
                    "/api/warnings",
                    "/api/stores",
                    "/api/reports",
                    "/api/compare",
                    "/api/replay.html",
                ):
                    assert c.get(path, params=q).status_code == 200, (path, week, region)
                for preset in ("all", "complaints", "review"):
                    assert c.get("/api/messages", params={**q, "preset": preset}).status_code == 200, (
                        preset,
                        week,
                        region,
                    )


def test_policy_floors_and_missing_history():
    m = pd.read_csv(ROOT / "FULL_CODE/artifacts/feedback_enriched.csv", parse_dates=["week_start"])
    rank = {"low": 1, "medium": 2, "high": 3, "critical": 4}
    assert (m.severity.map(rank) >= m.policy_floor.map(rank)).all()
    first = summary(m, m.week_start.min())
    assert first.trend_pp.isna().all()


def test_all_weeks_pass_official_evidence_rules():
    """Check every citation, including the half outside the public scoring period."""
    from evaluate import Evidence, check_evidence, load_flags, load_predictions

    data = ROOT / "data"
    evidence = Evidence(data / "feedback.csv", data / "store_master.csv")
    calendar = pd.read_csv(data / "week_calendar.csv")
    week_ids = dict(zip(calendar.week_start, calendar.week_index))
    predictions = load_predictions(ROOT / "submission/R5_predictions.csv")
    assert set(predictions.feedback_id) == set(evidence.week)
    issues = dict(zip(predictions.feedback_id, predictions.issue_type_id))
    flags = load_flags(ROOT / "submission/R5_emerging_flags.csv")
    assert set(flags.store_id) <= evidence.store_ids
    valid, reasons = check_evidence(flags, issues, evidence, week_ids)
    assert valid.all() and not any(reasons.values()), reasons
