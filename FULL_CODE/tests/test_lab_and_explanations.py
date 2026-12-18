"""Detector explanations, live classification, official detector runner and grouped problems."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
FULL_CODE = ROOT / "FULL_CODE"
sys.path.insert(0, str(FULL_CODE))

from sklearn.svm import LinearSVC

from emerging.config import FINAL_CONFIG
from emerging.cube import build_cube
from emerging.data import load_refs
from emerging.registry import run_config
from voice.backend import problem_groups
from voice.explain import detector_trace
from voice.lab import classify_one, classify_table, read_feedback_csv, run_detector

DATA = ROOT / "data"
ART = FULL_CODE / "artifacts"
KEYS = ["week_start", "store_id", "issue_type_id"]


def _master() -> pd.DataFrame:
    return pd.read_csv(ART / "feedback_enriched.csv", parse_dates=["created_at", "week_start"], low_memory=False)


def test_trace_matches_flags_and_explains_every_alarm():
    trace = pd.read_csv(ART / "detector_trace.csv")
    alerts = pd.read_csv(ART / "alerts_detailed.csv").rename(columns={"as_of_week_start": "week_start"})
    flagged = trace[trace["decision"].eq("flagged")]
    both = flagged.merge(alerts, on=KEYS, suffixes=("", "_official"))
    assert len(flagged) == len(alerts) == len(both)
    assert (both["score"] - both["ranking_score"]).abs().max() < 1e-3
    assert (both["expected"] - both["expected_official"]).abs().max() < 1e-3
    assert both["observed"].eq(both["observed_official"]).all()
    # The score is the strongest signal relative to its threshold, and no cell on or above the line is left unexplained.
    parts = pd.concat([flagged[s] / flagged[f"{s}_threshold"] for s in ("ewma", "cusum", "spike")], axis=1).max(axis=1)
    assert (parts - flagged["score"]).abs().max() < 1e-2
    assert not trace[trace["decision"].eq("below_alarm_line") & trace["score"].ge(1) & trace["observed"].ge(2)].size


def test_trace_is_causal():
    """Values for past weeks must not change when later weeks are added."""
    m, refs = _master(), load_refs(DATA)
    short, full = (detector_trace(build_cube(m, refs, n), FINAL_CONFIG, watch=0.0) for n in (12, 26))
    merged = short.merge(full, on=KEYS, suffixes=("", "_full"))
    assert len(merged) == len(short)
    for col in ("expected", "ewma", "cusum", "spike", "score"):
        assert (merged[col].fillna(-1) - merged[f"{col}_full"].fillna(-1)).abs().max() < 1e-9
    assert merged["decision"].eq(merged["decision_full"]).all()


def test_over_weekly_limit_reason():
    cube = build_cube(_master(), load_refs(DATA), 26)
    cfg = {**FINAL_CONFIG, "select": {**FINAL_CONFIG["select"], "k": 1}}
    trace = detector_trace(cube, cfg)
    assert trace["decision"].eq("flagged").sum() == len(run_config(cube, cfg)[0])
    over = trace[trace["decision"].eq("over_weekly_limit")]
    assert len(over) and over["decision_reason"].str.contains("1 stronger alerts").all()


def test_live_classification_uses_saved_model_and_supplied_taxonomy(tmp_path, monkeypatch):
    def no_fit(*a, **k):
        raise AssertionError("inference must not train")
    monkeypatch.setattr(LinearSVC, "fit", no_fit)
    r = classify_one("my child slipped on the wet floor at Kothrud and had to go to hospital", DATA, channel="in_app")
    assert (r["issue_type_id"], r["severity"], int(r["actionable"])) == ("IT08", "critical", 1)
    assert r["store_name"] == "Saffron Hyper Kothrud" and r["owner_function"] == "Store Ops"
    assert "hospital" in r["explanation"]["severity_reason"]
    assert r["explanation"]["candidates"][0]["issue_type_id"] == "IT08"

    queue = "very long queue at billing counter 4, waited 40 minutes today at Kothrud"
    assert classify_one(queue, DATA)["severity"] != "critical"
    for name in ("store_master.csv", "week_calendar.csv"):
        shutil.copy(DATA / name, tmp_path / name)
    tax = pd.read_csv(DATA / "issue_taxonomy.csv")
    tax.loc[tax["issue_type_id"].eq("IT01"), ["policy_severity_floor", "owner_function"]] = ["critical", "Digital"]
    tax.to_csv(tmp_path / "issue_taxonomy.csv", index=False)
    changed = classify_one(queue, tmp_path)
    assert (changed["issue_type_id"], changed["severity"], changed["owner_function"]) == ("IT01", "critical", "Digital")


@pytest.mark.parametrize("raw, message", [
    (b"", "empty"), (b"a,b\n1,2\n", "named 'text'"), (b"text\n", "no feedback rows"), (b"text,rating\n,3\n", "no feedback text"),
    (b"feedback_id,text\nA,x\nA,y\n", "unique"), (b"text,created_at\nhello,notadate\n", "valid dates"), (b"\xff\xfe\x00bad", "UTF-8"),
])
def test_bad_uploads_get_clear_messages(raw, message):
    with pytest.raises(ValueError, match=message):
        classify_table(read_feedback_csv(raw), DATA)


def test_batch_classification_keeps_order_and_missing_fields():
    sample = pd.read_csv(DATA / "feedback.csv", dtype={"store_id": str}).sample(40, random_state=1)
    official = pd.read_csv(ROOT / "submission/R5_predictions.csv").set_index("feedback_id").loc[sample["feedback_id"]]
    res = classify_table(sample, DATA)
    assert res["feedback_id"].tolist() == sample["feedback_id"].tolist()
    for c in ("issue_type_id", "severity", "actionable"):
        assert res[c].tolist() == official[c].tolist()
    assert len(classify_table(pd.DataFrame({"text": ["freezer not working at Kothrud"]}), DATA)) == 1


def test_runner_matches_submission_and_reports_failures(tmp_path):
    run = run_detector(DATA, "2026-05-13")
    flags = pd.read_csv(ROOT / "submission/R5_emerging_flags.csv")
    expected = flags[flags["as_of_week_start"].eq("2026-05-11")].reset_index(drop=True)
    assert run["ok"] and run["seconds"] < 600
    pd.testing.assert_frame_equal(run["flags"], expected)
    with pytest.raises(FileNotFoundError):
        run_detector(tmp_path, "2026-05-13")
    (tmp_path / "feedback.csv").write_text("feedback_id\n")
    bad = run_detector(tmp_path, "2026-05-13")
    assert not bad["ok"] and "store_master.csv" in bad["log"]


def test_problem_groups_keep_every_serious_complaint():
    m = _master()
    cur = m[m["week_start"].eq("2026-05-18")]
    flags = pd.read_csv(ART / "alerts_detailed.csv").query("as_of_week_start == '2026-05-18'")
    g = problem_groups(cur, flags)
    need = cur[cur["is_operational"] & (cur["actionable"].eq(1) | cur["severity"].isin(["high", "critical"]))]
    assert sorted(i for ids in g["feedback_ids"] for i in ids.split(";")) == sorted(need["feedback_id"])
    assert g["incident_id"].is_unique and len(g) < len(need)
    assert g["severity"].map({"critical": 4, "high": 3, "medium": 2, "low": 1}).is_monotonic_decreasing
    assert set(map(tuple, g.loc[g["emerging"], ["store_id", "issue_type_id"]].to_numpy())) == set(map(tuple, flags[["store_id", "issue_type_id"]].to_numpy()))


def test_first_run_screen_without_artifacts(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from api.main import app
    from voice import dashboard_data as dd

    monkeypatch.setattr(dd, "STATE_FILE", tmp_path / "active_dataset.json")
    monkeypatch.setattr(dd, "ART", tmp_path / "none")
    monkeypatch.setattr(dd, "original_artifacts_dir", lambda: tmp_path / "none")
    with TestClient(app) as c:
        meta = c.get("/api/meta").json()
        assert meta["ready"] is False and meta["first_run"]["original"] is True
        assert c.get("/api/home").status_code == 409


def test_lab_and_workspace_in_the_website():
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        r = c.post("/api/try/classify", json={"text": "freezer band hai, ice cream melt ho gaya RS Puram store"}).json()
        assert r["store"] == "Saffron Market RS Puram" and r["team"] == "Store Ops"
        run = c.post("/api/lab/detector", json={"day": "2026-05-11"}).json()
        assert run["ok"] and len(run["flags"]) == 1 and run["matches"] is True
        assert run["file_name"] == "flags_2026-05-11.csv" and run["csv"].startswith("as_of_week_start")
