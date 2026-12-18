"""Regression coverage for installation and judging without public incident answers."""
from __future__ import annotations

import sys

import pandas as pd
import pytest

import prepare
from dataset_contract import INCIDENTS, REQUIRED_FILES, is_public_pack, missing_inputs


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    for name in REQUIRED_FILES:
        (data / name).write_text("fixture\n")
    monkeypatch.setattr(prepare, "DATA", data)
    monkeypatch.setattr(prepare, "CODE", tmp_path / "FULL_CODE")
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    monkeypatch.setattr(prepare, "evaluate_submission", lambda: pytest.fail("Ran fixed scorer on other data"))
    return data


@pytest.mark.parametrize("sixth_file", [False, True])
def test_existing_inputs_take_precedence_over_download(inputs, monkeypatch, sixth_file):
    import requests

    from voice import dashboard_data

    if sixth_file:
        (inputs / INCIDENTS).write_text("unrelated answers\n")
    assert not missing_inputs(inputs) and not is_public_pack(inputs)
    stale = prepare.CODE / "artifacts" / "score.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")
    monkeypatch.setattr(requests, "get", lambda *a, **kw: pytest.fail("Downloaded over supplied inputs"))
    monkeypatch.setattr(sys, "argv", ["prepare.py", "--download", "--no-web"])
    calls = []
    monkeypatch.setattr(prepare.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    monkeypatch.setattr(dashboard_data, "set_active_dataset", lambda meta: calls.append(meta))
    prepare.main()
    assert calls == [[sys.executable, "FULL_CODE/build.py", "--data", str(inputs.resolve()), "--no-submission"], None]
    assert not stale.exists()


def test_external_folder_uses_isolated_build(inputs, monkeypatch):
    from voice import dashboard_data, datasets

    monkeypatch.setattr(prepare, "DATA", inputs.parent / "unused")
    monkeypatch.setattr(sys, "argv", ["prepare.py", "--data", str(inputs), "--no-web"])
    active = []
    monkeypatch.setattr(dashboard_data, "set_active_dataset", active.append)
    monkeypatch.setattr(datasets, "process_dataset", lambda folder, dataset_name: (folder, dataset_name))
    prepare.main()
    assert active == [(inputs.resolve(), inputs.name)]
    assert not prepare.DATA.exists()


def test_missing_file_names_the_required_input(inputs, monkeypatch, capsys):
    (inputs / "week_calendar.csv").unlink()
    monkeypatch.setattr(sys, "argv", ["prepare.py", "--no-web"])
    with pytest.raises(SystemExit, match="2"):
        prepare.main()
    error = capsys.readouterr().err
    assert "week_calendar.csv" in error and INCIDENTS not in error


def test_active_dataset_matches_website_and_api(monkeypatch, tmp_path):
    """Works with the original, a disguised pack or a folder passed via --data."""
    from fastapi.testclient import TestClient

    from api.main import app
    from voice import dashboard_data as dd

    src = dd.active_source_dir()
    art = dd.active_artifacts_dir()
    if missing_inputs(src) or not (art / "feedback_enriched.csv").is_file():
        pytest.skip("Run prepare.py with the five input files to exercise the live dataset")
    monkeypatch.setenv("VOS_WORKFLOW_DB", str(tmp_path / "workflow.db"))
    feedback = pd.read_csv(src / "feedback.csv", dtype={"store_id": str})
    stores = pd.read_csv(src / "store_master.csv", dtype={"store_id": str})
    dates = pd.read_csv(src / "week_calendar.csv").week_start
    with TestClient(app) as client:
        meta = client.get("/api/meta").json()
        assert meta["ready"]
        assert client.get("/api/lab/method").json()["dataset"]["rows"] == len(feedback)
        weeks = client.get("/weeks").json()["weeks"]
        assert weeks == sorted(w["value"] for w in meta["weeks"])
        assert set(weeks).issubset(set(dates))
        commands = client.get("/api/lab/commands").json()
        assert max(dates) in commands["one_week"]
        assert client.get("/api/ghost/demo").json()["dataset"] == meta["dataset"]["name"]
        if not is_public_pack(src):
            assert commands["evaluator"] is None
            assert client.get("/api/lab/scores").json()["primary_in_sample"] is None
        ids = set(feedback.feedback_id)
        flags = client.get("/flags").json()
        assert len(flags) == sum(w["warnings"] for w in meta["weeks"])
        assert all(set(f["evidence_feedback_ids"].split(";")) <= ids for f in flags)
        store = stores.iloc[0]
        result = client.post("/classify", json={"text": "The checkout queue is long", "store_id": store.store_id})
        assert result.json()["store_id_inferred"] == store.store_id
        assert result.json()["store_name"] == store.store_name
        assert client.get("/api/reports", params={"week": weeks[-1]}).status_code == 200
