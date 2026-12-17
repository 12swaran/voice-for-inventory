"""Tests for dynamic taxonomy validation/policy (Fix 2) and dataset/workflow backend support (Fix 1)."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
FULL_CODE = HERE.parent
ROOT = FULL_CODE.parent
if str(FULL_CODE) not in sys.path:
    sys.path.insert(0, str(FULL_CODE))

from vos_classifier import classify_feedback, load_engine
from vos_classifier.model import VoSClassifier
from vos_classifier.policy import validate_taxonomy
from voice.backend import build
from voice.datasets import (
    REQUIRED_FILES,
    datasets_root,
    extract_dataset_zip,
    original_artifacts_dir,
    process_dataset,
    resolve_original_data_dir,
    validate_dataset_dir,
)
from voice.workflow import dataset_db_path, resolve_db_path


def _load_official_taxonomy() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "issue_taxonomy.csv")


def _make_mini_dataset(dest: Path, *, taxonomy_df: pd.DataFrame | None = None, n_weeks: int = 2) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    sm = pd.read_csv(ROOT / "data" / "store_master.csv", dtype={"store_id": str}).head(3).copy()
    cal = pd.read_csv(ROOT / "data" / "week_calendar.csv").head(n_weeks).copy()
    tax = _load_official_taxonomy() if taxonomy_df is None else taxonomy_df.copy()

    sm.to_csv(dest / "store_master.csv", index=False)
    cal.to_csv(dest / "week_calendar.csv", index=False)
    tax.to_csv(dest / "issue_taxonomy.csv", index=False)

    w1 = pd.Timestamp(cal.iloc[0]["week_start"]).strftime("%Y-%m-%d")
    w2 = pd.Timestamp(cal.iloc[-1]["week_start"]).strftime("%Y-%m-%d")
    sids = sm["store_id"].tolist()
    fb_rows = [
        {"feedback_id": "M-001", "created_at": f"{w1}T10:00:00", "store_id": sids[0],
         "text": "Billing queue was 40 minutes, only 2 counters open", "channel": "in_app", "rating": 2},
        {"feedback_id": "M-002", "created_at": f"{w1}T12:00:00", "store_id": sids[1],
         "text": "Great store, fresh veggies today, thank you!", "channel": "online_review", "rating": 5},
        {"feedback_id": "M-003", "created_at": f"{w2}T14:00:00", "store_id": sids[0],
         "text": "Waited at billing queue and had to visit hospital after falling near counter", "channel": "in_app", "rating": 1},
        {"feedback_id": "M-004", "created_at": f"{w2}T16:00:00", "store_id": None,
         "text": "Money debited from UPI but order failed", "channel": "in_app", "rating": 1},
    ]
    fb = pd.DataFrame(fb_rows)
    fb.to_csv(dest / "feedback.csv", index=False)

    labels = pd.DataFrame([
        {"feedback_id": "M-001", "issue_type_id": "IT01", "severity": "low", "actionable": 1},
        {"feedback_id": "M-002", "issue_type_id": "NI01", "severity": "low", "actionable": 0},
    ])
    labels.to_csv(dest / "feedback_labels_train.csv", index=False)
    return dest


def _zip_from_entries(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


# --------------------------------------------------------------------------- 1. validate_taxonomy
def test_validate_taxonomy_strict_rejections_and_acceptance():
    tax = _load_official_taxonomy()
    ok = validate_taxonomy(tax, expected_issue_ids=tax["issue_type_id"].tolist(), require_routing_cols=True)
    assert len(ok) == 33

    for bad in [None, "not_df", {}, pd.DataFrame()]:
        with pytest.raises(ValueError):
            validate_taxonomy(bad)

    with pytest.raises(ValueError, match="owner_function"):
        validate_taxonomy(tax.drop(columns=["owner_function"]), require_routing_cols=True)

    with pytest.raises(ValueError, match="policy_severity_floor"):
        validate_taxonomy(tax.drop(columns=["policy_severity_floor"]))

    bad_null = tax.copy()
    bad_null.loc[0, "issue_type_id"] = None
    with pytest.raises(ValueError, match="null"):
        validate_taxonomy(bad_null)

    bad_blank = tax.copy()
    bad_blank.loc[0, "issue_type_id"] = "   "
    with pytest.raises(ValueError, match="blank"):
        validate_taxonomy(bad_blank)

    bad_dup = tax.copy()
    bad_dup.loc[1, "issue_type_id"] = bad_dup.loc[0, "issue_type_id"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_taxonomy(bad_dup)

    bad_floor = tax.copy()
    bad_floor.loc[0, "policy_severity_floor"] = "extreme"
    with pytest.raises(ValueError, match="policy_severity_floor"):
        validate_taxonomy(bad_floor)

    bad_act_num = tax.copy()
    bad_act_num.loc[0, "is_actionable_category"] = 2
    with pytest.raises(ValueError, match="is_actionable_category"):
        validate_taxonomy(bad_act_num)

    bad_act_bool = tax.copy()
    bad_act_bool["is_actionable_category"] = bad_act_bool["is_actionable_category"].astype(bool)
    with pytest.raises(ValueError, match="is_actionable_category"):
        validate_taxonomy(bad_act_bool)

    with pytest.raises(ValueError, match="IT01"):
        validate_taxonomy(tax[tax["issue_type_id"] != "IT01"], expected_issue_ids=tax["issue_type_id"].tolist())


# --------------------------------------------------------------------------- 2. Dynamic predict & classify
def test_dynamic_taxonomy_in_predict_and_classify(tmp_path):
    eng = load_engine()
    tax_base = _load_official_taxonomy()

    # Check learned artifacts remain untouched after dynamic classification
    fb_df = pd.DataFrame([
        {
            "feedback_id": "T-01",
            "created_at": "2026-04-06T10:00:00",
            "store_id": "ST-01XF3",
            "text": "Billing queue was 40 minutes at Kothrud, only 2 counters open",
            "channel": "in_app",
            "rating": 2,
        },
        {
            "feedback_id": "T-02",
            "created_at": "2026-04-06T11:00:00",
            "store_id": "ST-01XF3",
            "text": "Billing queue was long and customer went to hospital after fainting in queue",
            "channel": "in_app",
            "rating": 1,
        },
    ])

    base_out = eng.classify(fb_df)
    assert base_out.loc[0, "issue_type_id"] == "IT01"
    assert base_out.loc[0, "owner_function"] == "Store Ops"

    # Mutate taxonomy dynamically: raise IT01 floor to high, rename owner_function & issue_type
    tax_mod = tax_base.copy()
    tax_mod.loc[tax_mod["issue_type_id"] == "IT01", "policy_severity_floor"] = "high"
    tax_mod.loc[tax_mod["issue_type_id"] == "IT01", "owner_function"] = "Queue Taskforce"
    tax_mod.loc[tax_mod["issue_type_id"] == "IT01", "issue_type"] = "Checkout Wait Custom"

    mod_out = eng.classify(fb_df, taxonomy=tax_mod)
    assert mod_out.loc[0, "issue_type_id"] == "IT01"
    assert mod_out.loc[0, "severity"] in ("high", "critical")
    assert mod_out.loc[0, "owner_function"] == "Queue Taskforce"
    assert mod_out.loc[0, "issue_type_name"] == "Checkout Wait Custom"
    # T-02 has harm cue ("hospital") and IT01 is now high-floor -> critical_harm raises to critical
    if mod_out.loc[1, "issue_type_id"] == "IT01":
        assert mod_out.loc[1, "severity"] == "critical"

    # Flip IT01 to non-actionable (0) dynamically -> non_issue rule forces low + actionable=0
    tax_ni = tax_base.copy()
    tax_ni.loc[tax_ni["issue_type_id"] == "IT01", "is_actionable_category"] = 0
    ni_out = classify_feedback(fb_df, taxonomy=tax_ni)
    assert ni_out.loc[0, "severity"] == "low"
    assert int(ni_out.loc[0, "actionable"]) == 0

    # VoSClassifier.predict(..., taxonomy=...) works directly with 2-col taxonomy and rejects bad taxonomy
    prep = eng._prepare(eng._coerce_input(fb_df), eng.assets)
    pred_min = eng.clf.predict(prep, taxonomy=tax_mod[["issue_type_id", "policy_severity_floor"]])
    assert pred_min.loc[0, "severity"] in ("high", "critical")

    with pytest.raises(ValueError, match="IT01"):
        eng.clf.predict(prep, taxonomy=tax_base[tax_base["issue_type_id"] != "IT01"])

    clf_no_tax = VoSClassifier()
    clf_no_tax.fb = eng.clf.fb
    clf_no_tax.m_issue = eng.clf.m_issue
    clf_no_tax.m_sev = eng.clf.m_sev
    clf_no_tax.m_act = eng.clf.m_act
    clf_no_tax.config = eng.clf.config
    clf_no_tax.taxonomy = None
    with pytest.raises(ValueError):
        clf_no_tax.predict(prep)

    # classify() must NEVER fall back to self.assets when taxonomy or data_dir is invalid/missing
    with pytest.raises(ValueError, match="owner_function"):
        eng.classify(fb_df, taxonomy=tax_base[["issue_type_id", "policy_severity_floor"]])

    bad_dir = tmp_path / "bad_data"
    _make_mini_dataset(bad_dir)
    (bad_dir / "issue_taxonomy.csv").unlink()
    with pytest.raises(FileNotFoundError):
        eng.classify(fb_df, data_dir=bad_dir)

    bad_tax_dir = tmp_path / "bad_tax_data"
    _make_mini_dataset(bad_tax_dir, taxonomy_df=tax_base[tax_base["issue_type_id"] != "IT30"])
    with pytest.raises(ValueError, match="IT30"):
        eng.classify(fb_df, data_dir=bad_tax_dir)


# --------------------------------------------------------------------------- 3. Self-contained taxonomy & --no-submission
def test_build_writes_taxonomy_and_no_submission_flag(tmp_path):
    data_dir = _make_mini_dataset(tmp_path / "mini_data")
    out_dir = tmp_path / "mini_out"

    sub_files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "submission").iterdir() if p.is_file()}

    audit = build(data_dir, out_dir, write_submission=False, write_html=False, write_pdf=False)
    assert audit["rows"] == 4
    assert (out_dir / "taxonomy.csv").is_file()
    saved_tax = pd.read_csv(out_dir / "taxonomy.csv")
    assert len(saved_tax) == 33
    assert {"issue_type_id", "description", "policy_severity_floor", "owner_function"} <= set(saved_tax.columns)
    # Empty alerts still preserve expected columns
    alerts_df = pd.read_csv(out_dir / "alerts_detailed.csv")
    assert {"as_of_week_start", "ranking_score", "expected", "observed", "signals", "store_name"} <= set(alerts_df.columns)

    cli_out = tmp_path / "cli_out"
    proc = subprocess.run(
        [sys.executable, str(FULL_CODE / "build.py"), "--data", str(data_dir), "--out", str(cli_out), "--no-submission"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert (cli_out / "taxonomy.csv").is_file()
    assert "rows" in proc.stdout

    sub_after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "submission").iterdir() if p.is_file()}
    assert sub_after == sub_files


# --------------------------------------------------------------------------- 4. Scoped workflow DB
def test_dataset_db_path_scoping(monkeypatch):
    monkeypatch.delenv("VOS_WORKFLOW_DB", raising=False)
    assert dataset_db_path(None) is None
    assert dataset_db_path("") is None
    assert dataset_db_path("original") is None

    scoped = dataset_db_path("retail_abc123")
    assert scoped == FULL_CODE / "local_state" / "datasets" / "retail_abc123" / "workflow.db"

    with pytest.raises(ValueError):
        dataset_db_path("../escape")

    monkeypatch.setenv("VOS_WORKFLOW_DB", "/tmp/override_wf.db")
    assert dataset_db_path("retail_abc123") is None
    assert resolve_db_path(None) == Path("/tmp/override_wf.db")


# --------------------------------------------------------------------------- 5. Dataset Manager backend
def test_datasets_backend_validation_zip_and_process(tmp_path, monkeypatch):
    monkeypatch.setenv("VOS_DATASETS_DIR", str(tmp_path / "datasets_store"))

    orig_dir = resolve_original_data_dir()
    assert orig_dir.is_dir()
    assert original_artifacts_dir() == FULL_CODE / "artifacts"
    assert datasets_root() == tmp_path / "datasets_store"

    orig_val = validate_dataset_dir(orig_dir)
    assert orig_val["ok"] is True
    assert len(orig_val["dataset_hash"]) == 12
    assert orig_val["summary"]["rows"] == 39769
    assert len(orig_val["preview"]) == 5
    assert len(orig_val["files"]) == len(REQUIRED_FILES)

    # Missing folder / missing file / bad taxonomy never fall back to original
    assert validate_dataset_dir(tmp_path / "does_not_exist")["ok"] is False

    ds_dir = _make_mini_dataset(tmp_path / "src_ds")
    assert validate_dataset_dir(ds_dir)["ok"] is True

    missing_dir = tmp_path / "missing_file_ds"
    _make_mini_dataset(missing_dir)
    (missing_dir / "week_calendar.csv").unlink()
    m_res = validate_dataset_dir(missing_dir)
    assert m_res["ok"] is False
    assert any("week_calendar.csv" in e for e in m_res["errors"])

    # ZIP extraction: root and single-subfolder + __MACOSX ignored
    root_entries = [(name, (ds_dir / name).read_bytes()) for name in REQUIRED_FILES]
    root_entries.append(("__MACOSX/._feedback.csv", b"junk"))
    root_entries.append((".DS_Store", b"junk"))
    extracted_root = extract_dataset_zip(_zip_from_entries(root_entries), "Root Dataset.zip")
    assert all((extracted_root / name).is_file() for name in REQUIRED_FILES)
    assert not (extracted_root / ".DS_Store").exists()

    sub_entries = [(f"my_pack/{name}", (ds_dir / name).read_bytes()) for name in REQUIRED_FILES]
    sub_entries.append(("__MACOSX/my_pack/._feedback.csv", b"junk"))
    extracted_sub = extract_dataset_zip(_zip_from_entries(sub_entries), "Sub Pack.zip")
    assert all((extracted_sub / name).is_file() for name in REQUIRED_FILES)

    # ZIP security: reject .. traversal and absolute paths
    with pytest.raises(ValueError, match="traversal"):
        extract_dataset_zip(_zip_from_entries([("../evil.csv", b"x")]), "evil.zip")
    with pytest.raises(ValueError, match="absolute"):
        extract_dataset_zip(_zip_from_entries([("/etc/passwd", b"x")]), "abs.zip")

    # ZIP missing required files names them
    incomplete_entries = [(name, (ds_dir / name).read_bytes()) for name in REQUIRED_FILES[:3]]
    with pytest.raises(ValueError, match="issue_taxonomy.csv"):
        extract_dataset_zip(_zip_from_entries(incomplete_entries), "incomplete.zip")

    # process_dataset builds isolated artifacts + dataset_meta.json + taxonomy.csv without touching submission
    stages: list[tuple[float, str]] = []
    sub_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "submission").iterdir() if p.is_file()}
    res = process_dataset(
        extracted_sub,
        dataset_name="Custom Retail Q2",
        is_original=False,
        progress_cb=lambda pct, msg: stages.append((pct, msg)),
    )
    art_dir = Path(res["artifacts_dir"])
    assert art_dir.is_dir()
    assert (tmp_path / "datasets_store") in art_dir.parents
    assert (art_dir / "dataset_meta.json").is_file()
    assert (art_dir / "taxonomy.csv").is_file()
    assert (art_dir / "feedback_enriched.csv").is_file()
    assert (art_dir / "reports").is_dir()
    meta = json.loads((art_dir / "dataset_meta.json").read_text())
    assert meta["dataset_key"] == res["dataset_key"]
    assert meta["dataset_name"] == "Custom Retail Q2"
    assert meta["is_original"] is False
    assert stages and stages[-1][0] == 1.0

    sub_after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "submission").iterdir() if p.is_file()}
    assert sub_after == sub_before

    with pytest.raises(ValueError, match="week_calendar.csv"):
        process_dataset(missing_dir, dataset_name="Broken")
