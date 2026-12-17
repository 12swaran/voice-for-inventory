"""Comprehensive end-to-end verification tests covering Fixes 1-5."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid
import zipfile

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
FULL_CODE = HERE.parent
ROOT = FULL_CODE.parent
if str(FULL_CODE) not in sys.path:
    sys.path.insert(0, str(FULL_CODE))

import app as dashboard_app
from voice import workflow as voice_workflow
from voice.datasets import (
    REQUIRED_FILES,
    extract_dataset_zip,
    process_dataset,
)
from voice.workflow import (
    dataset_db_path,
    get_human_corrections,
    get_workflow_statuses,
    workflow_summary,
)
from vos_classifier import classify_feedback


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_protected_hashes() -> dict[str, str]:
    targets: list[Path] = [
        FULL_CODE / "trained_models" / "vos_tfidf_v1.joblib",
        FULL_CODE / "detect.py",
        FULL_CODE / "evaluate.py",
        FULL_CODE / "artifacts" / "feedback_enriched.csv",
    ]
    for folder in (ROOT / "submission", ROOT / "original", FULL_CODE / "emerging"):
        for p in sorted(folder.iterdir()):
            if p.is_file():
                targets.append(p)
    return {str(p.relative_to(ROOT)): _sha256(p) for p in targets}


def _zip_dir(src_dir: Path, *, subfolder: str | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in REQUIRED_FILES:
            arcname = f"{subfolder}/{name}" if subfolder else name
            zf.write(src_dir / name, arcname=arcname)
        if subfolder:
            zf.writestr(f"__MACOSX/{subfolder}/._feedback.csv", b"junk")
    return buf.getvalue()


def _make_regional_subset_dataset(
    dest: Path,
    *,
    regions: list[str],
    n_weeks: int = 6,
    spike_issue: str | None = "IT10",
    spike_count: int = 12,
    id_prefix: str = "ALT",
) -> tuple[Path, pd.DataFrame]:
    dest.mkdir(parents=True, exist_ok=True)
    sm_all = pd.read_csv(ROOT / "original" / "store_master.csv", dtype={"store_id": str})
    sm = sm_all[sm_all["region"].isin(regions)].copy().reset_index(drop=True)
    cal = pd.read_csv(ROOT / "original" / "week_calendar.csv").head(n_weeks).copy()
    tax = pd.read_csv(ROOT / "original" / "issue_taxonomy.csv")

    fb_all = pd.read_csv(ROOT / "original" / "feedback.csv", dtype={"store_id": str})
    end_cutoff = pd.to_datetime(cal["week_end"]).max() + pd.Timedelta(days=1)
    start_cutoff = pd.to_datetime(cal["week_start"]).min()
    created = pd.to_datetime(fb_all["created_at"])
    keep_sids = set(sm["store_id"])

    fb = fb_all[
        (created >= start_cutoff)
        & (created < end_cutoff)
        & (fb_all["store_id"].isin(keep_sids) | fb_all["store_id"].isna())
    ].copy()
    # Keep a representative bounded slice across all n_weeks so builds stay fast in tests.
    fb["_wk"] = pd.to_datetime(fb["created_at"]).dt.to_period("W-SUN")
    fb = (
        fb.groupby("_wk", group_keys=False)
        .head(40)
        .drop(columns=["_wk"])
        .reset_index(drop=True)
    )

    spike_sid = str(sm.iloc[0]["store_id"])
    last_ws = pd.Timestamp(cal.iloc[-1]["week_start"])
    extra_rows: list[dict] = []
    if spike_issue is not None and spike_count > 0:
        for idx in range(spike_count):
            day_off = idx % 3
            chan = "in_app" if idx % 2 == 0 else "online_review"
            ts = (last_ws + pd.Timedelta(days=day_off, hours=10 + (idx % 6))).strftime("%Y-%m-%dT%H:%M:%S")
            extra_rows.append(
                {
                    "feedback_id": f"{id_prefix}-SPK-{idx:03d}",
                    "created_at": ts,
                    "store_id": spike_sid,
                    "text": "Freezer is broken and ice cream melted completely near dairy aisle",
                    "channel": chan,
                    "rating": 1,
                }
            )
    # Include a Tamil high/critical complaint so Needs Review serious multilingual flows are covered.
    extra_rows.append(
        {
            "feedback_id": f"{id_prefix}-TAM-001",
            "created_at": (last_ws + pd.Timedelta(days=1, hours=11)).strftime("%Y-%m-%dT%H:%M:%S"),
            "store_id": spike_sid,
            "text": "En kuzhandhaikku allergy vandhuduchu, label la podala hospital ponom",
            "channel": "call_centre_ticket",
            "rating": 1,
        }
    )
    fb = pd.concat([fb, pd.DataFrame(extra_rows)], ignore_index=True)

    lab_all = pd.read_csv(ROOT / "original" / "feedback_labels_train.csv")
    lab = lab_all[lab_all["feedback_id"].isin(set(fb["feedback_id"]))].copy()
    if lab.empty:
        lab = pd.DataFrame(
            [
                {
                    "feedback_id": str(fb.iloc[0]["feedback_id"]),
                    "issue_type_id": "IT01",
                    "severity": "low",
                    "actionable": 1,
                }
            ]
        )

    sm.to_csv(dest / "store_master.csv", index=False)
    cal.to_csv(dest / "week_calendar.csv", index=False)
    tax.to_csv(dest / "issue_taxonomy.csv", index=False)
    fb.to_csv(dest / "feedback.csv", index=False)
    lab.to_csv(dest / "feedback_labels_train.csv", index=False)
    return dest, fb


# ==============================================================================
# Fix 1: AppTest Dataset Manager (local dir, ZIP upload, cache & DB isolation, reset)
# ==============================================================================
def test_fix1_apptest_local_dir_zip_isolation_and_reset(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("VOS_DATASETS_DIR", str(tmp_path / "datasets_store"))
    monkeypatch.delenv("VOS_WORKFLOW_DB", raising=False)
    orig_db_tmp = tmp_path / "orig_workflow.db"
    monkeypatch.setattr(voice_workflow, "DEFAULT_DB_PATH", orig_db_tmp)

    hashes_before = _snapshot_protected_hashes()

    uid = uuid.uuid4().hex[:6]
    ds_a_name = f"NorthEast-{uid}"
    ds_b_name = f"SouthZip-{uid}"
    ds_a_dir, fb_a = _make_regional_subset_dataset(
        tmp_path / "src_a", regions=["North", "East"], n_weeks=6, id_prefix="DSA"
    )
    ds_b_dir, fb_b = _make_regional_subset_dataset(
        tmp_path / "src_b", regions=["South"], n_weeks=4, spike_count=8, id_prefix="DSB"
    )

    created_db_dirs: list[Path] = []
    try:
        at = AppTest.from_file(str(FULL_CODE / "app.py")).run(timeout=30)
        assert not at.exception
        assert at.session_state["vos_dataset_key"] == "original"

        # Invalid local directory must disable Process Dataset and preserve active state.
        src_sb = [s for s in at.selectbox if s.label == "Dataset source"][0]
        src_sb.set_value("Alternative local directory").run(timeout=30)
        assert not at.exception
        path_in = [t for t in at.text_input if t.label == "Local dataset directory path"][0]
        path_in.set_value(str(tmp_path / "non_existent_dir")).run(timeout=30)
        assert not at.exception
        [b for b in at.button if b.label == "Preview & validate dataset"][0].click().run(timeout=30)
        assert not at.exception
        proc_btn = [b for b in at.button if b.label == "Process Dataset"][0]
        assert proc_btn.disabled is True
        assert any("does not exist" in e.value for e in at.error)
        assert at.session_state["vos_dataset_key"] == "original"

        # Load Dataset A via Alternative local directory.
        [t for t in at.text_input if t.label == "Local dataset directory path"][0].set_value(str(ds_a_dir)).run(timeout=30)
        [t for t in at.text_input if t.label == "Dataset name (optional)"][0].set_value(ds_a_name).run(timeout=30)
        [b for b in at.button if b.label == "Preview & validate dataset"][0].click().run(timeout=30)
        assert not at.exception
        assert any("Validation passed" in s.value for s in at.success)
        prev_metrics = {m.label: m.value for m in at.metric}
        assert prev_metrics["Preview rows"] == f"{len(fb_a):,}"

        proc_btn = [b for b in at.button if b.label == "Process Dataset"][0]
        assert proc_btn.disabled is False
        proc_btn.click().run(timeout=60)
        assert not at.exception

        key_a = at.session_state["vos_dataset_key"]
        art_a = Path(at.session_state["vos_artifacts_dir"])
        db_a = dataset_db_path(key_a)
        assert db_a is not None
        created_db_dirs.append(db_a.parent)

        assert key_a != "original"
        assert (tmp_path / "datasets_store") in art_a.parents
        assert (art_a / "taxonomy.csv").is_file()
        assert (art_a / "dataset_meta.json").is_file()
        assert any(ds_a_name in c.value for c in at.caption)
        assert any(ds_a_name in c.value for c in at.sidebar.caption)
        assert any("Build time:" in c.value for c in at.sidebar.caption)

        # Metrics reflect Dataset A's latest week (NOT original 39,769 dataset).
        last_week_start = pd.to_datetime(fb_a["created_at"]).max().to_period("W-SUN").start_time
        expected_wk_rows = int((pd.to_datetime(fb_a["created_at"]) >= last_week_start).sum())
        exec_metrics = {m.label: m.value for m in at.metric}
        assert exec_metrics["Feedback"] == f"{expected_wk_rows:,}"

        # Region selector only reflects Dataset A's regions (North, East).
        reg_options = list(at.sidebar.selectbox[1].options)
        assert set(reg_options) == {"All regions", "East", "North"}

        # Regional intelligence renders HTML/PDF download buttons from art_a/reports.
        at.sidebar.radio[0].set_value("Regional intelligence").run(timeout=30)
        assert not at.exception
        dl_labels = [b.label for b in at.get("download_button")]
        assert any("Download HTML brief" in lbl for lbl in dl_labels)
        assert any("Download PDF brief" in lbl for lbl in dl_labels)
        assert len(list((art_a / "reports").glob("*.html"))) == 12
        assert len(list((art_a / "reports").glob("*.pdf"))) == 12

        # Verify remaining pages (Emerging, Store, Feedback explorer) also render cleanly on Dataset A.
        for extra_page in ("Emerging intelligence", "Store intelligence", "Feedback explorer"):
            at.sidebar.radio[0].set_value(extra_page).run(timeout=30)
            assert not at.exception, f"Exception on {extra_page}: {at.exception}"

        # Evaluation & transparency reflects Dataset A metadata and 0 workflow items.
        at.sidebar.radio[0].set_value("Evaluation & transparency").run(timeout=30)
        assert not at.exception
        eval_metrics = {m.label: m.value for m in at.metric}
        assert eval_metrics["Active dataset"] == ds_a_name
        assert eval_metrics["Dataset rows"] == f"{len(fb_a):,}"
        assert eval_metrics["Dataset hash"] == at.session_state["vos_dataset_hash"]
        assert eval_metrics["Workflow items tracked"] == "0"
        assert eval_metrics["Separate human annotations"] == "0"

        # Save workflow status + human correction on Dataset A -> scoped strictly to db_a.
        at.sidebar.radio[0].set_value("Department action centre").run(timeout=30)
        assert not at.exception
        [b for b in at.button if b.label == "Save workflow status"][0].click().run(timeout=30)
        assert not at.exception

        at.sidebar.radio[0].set_value("Needs Review").run(timeout=30)
        assert not at.exception
        [s for s in at.selectbox if s.label == "Review / Uncertainty"][0].set_value("All").run(timeout=30)
        [t for t in at.text_input if t.label == "Correction reason"][0].set_value("Dataset A isolated note")
        [b for b in at.button if b.label == "Save human correction"][0].click().run(timeout=30)
        assert not at.exception
        assert len(get_workflow_statuses("feedback", db_path=db_a)) == 1
        assert len(get_human_corrections(db_path=db_a)) == 1
        assert not orig_db_tmp.exists() or workflow_summary(db_path=orig_db_tmp)["total_workflow_items"] == 0

        # Also test extract_dataset_zip + process_dataset directly AND AppTest file_uploader for Dataset B.
        zip_bytes = _zip_dir(ds_b_dir, subfolder="south_bundle")
        extracted_direct = extract_dataset_zip(zip_bytes, "direct_south.zip")
        assert all((extracted_direct / f).is_file() for f in REQUIRED_FILES)

        at.sidebar.radio[0].set_value("Executive overview").run(timeout=30)
        [s for s in at.selectbox if s.label == "Dataset source"][0].set_value("Upload dataset ZIP").run(timeout=30)
        assert not at.exception
        at.file_uploader[0].set_value((f"{ds_b_name}.zip", zip_bytes, "application/zip")).run(timeout=30)
        assert not at.exception
        [t for t in at.text_input if t.label == "Dataset name (optional)"][0].set_value(ds_b_name).run(timeout=30)
        [b for b in at.button if b.label == "Preview & validate dataset"][0].click().run(timeout=30)
        assert not at.exception
        [b for b in at.button if b.label == "Process Dataset"][0].click().run(timeout=60)
        assert not at.exception

        key_b = at.session_state["vos_dataset_key"]
        art_b = Path(at.session_state["vos_artifacts_dir"])
        db_b = dataset_db_path(key_b)
        assert db_b is not None
        created_db_dirs.append(db_b.parent)

        assert key_b != key_a
        assert art_b.resolve() != art_a.resolve()
        assert db_b.resolve() != db_a.resolve()
        assert list(at.sidebar.selectbox[1].options) == ["All regions", "South"]

        # Cache isolation & missing taxonomy strictness for alternative artifacts dir:
        tax_b_path = art_b / "taxonomy.csv"
        tax_backup = tax_b_path.read_bytes()
        tax_b_path.unlink()
        try:
            with pytest.raises(FileNotFoundError):
                dashboard_app._load_taxonomy_df(art_b)
        finally:
            tax_b_path.write_bytes(tax_backup)

        # Dataset B must NOT see Dataset A's workflow status or human correction!
        at.sidebar.radio[0].set_value("Evaluation & transparency").run(timeout=30)
        assert not at.exception
        eval_b = {m.label: m.value for m in at.metric}
        assert eval_b["Active dataset"] == ds_b_name
        assert eval_b["Dataset rows"] == f"{len(fb_b):,}"
        assert eval_b["Workflow items tracked"] == "0"
        assert eval_b["Separate human annotations"] == "0"

        # Save workflow status on Dataset B; confirm db_a and orig_db_tmp remain isolated.
        at.sidebar.radio[0].set_value("Department action centre").run(timeout=30)
        [b for b in at.button if b.label == "Save workflow status"][0].click().run(timeout=30)
        assert not at.exception
        assert len(get_workflow_statuses("feedback", db_path=db_b)) == 1
        assert len(get_workflow_statuses("feedback", db_path=db_a)) == 1
        assert len(get_human_corrections(db_path=db_b)) == 0
        assert len(get_human_corrections(db_path=db_a)) == 1

        # Reset to original dataset via sidebar button -> restores 39,769 & FULL_CODE/artifacts.
        [b for b in at.sidebar.button if b.label == "Reset to original dataset"][0].click().run(timeout=30)
        assert not at.exception
        assert at.session_state["vos_dataset_key"] == "original"
        assert Path(at.session_state["vos_artifacts_dir"]).resolve() == (FULL_CODE / "artifacts").resolve()
        assert len(at.sidebar.selectbox[0].options) == 26

        at.sidebar.radio[0].set_value("Evaluation & transparency").run(timeout=30)
        assert not at.exception
        eval_orig = {m.label: m.value for m in at.metric}
        assert eval_orig["Active dataset"] == "Original competition dataset"
        assert eval_orig["Dataset rows"] == "39,769"
        assert eval_orig["Workflow items tracked"] == "0"
        assert eval_orig["Separate human annotations"] == "0"

        # Protected files untouched
        assert _snapshot_protected_hashes() == hashes_before
    finally:
        for d in created_db_dirs:
            shutil.rmtree(d, ignore_errors=True)


# ==============================================================================
# Fix 2: Controlled synthetic taxonomy floor (IT01 low -> high) end-to-end
# ==============================================================================
def test_fix2_synthetic_taxonomy_floor_cli_backend_and_ui(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("VOS_DATASETS_DIR", str(tmp_path / "datasets_store"))
    monkeypatch.setenv("VOS_WORKFLOW_DB", str(tmp_path / "wf.db"))

    model_path = FULL_CODE / "trained_models" / "vos_tfidf_v1.joblib"
    model_hash_before = _sha256(model_path)

    syn_dir = tmp_path / "syn_tax_it01"
    syn_dir.mkdir(parents=True)
    sm = pd.read_csv(ROOT / "original" / "store_master.csv", dtype={"store_id": str}).head(10).copy()
    cal = pd.read_csv(ROOT / "original" / "week_calendar.csv").head(6).copy()
    tax = pd.read_csv(ROOT / "original" / "issue_taxonomy.csv")
    tax_mod = tax.copy()
    tax_mod.loc[tax_mod["issue_type_id"] == "IT01", "policy_severity_floor"] = "high"

    fb_orig = pd.read_csv(ROOT / "original" / "feedback.csv", dtype={"store_id": str})
    end_cutoff = pd.to_datetime(cal["week_end"]).max() + pd.Timedelta(days=1)
    sids = sm["store_id"].tolist()
    fb_base = fb_orig[
        (pd.to_datetime(fb_orig["created_at"]) < end_cutoff)
        & fb_orig["store_id"].isin(set(sids))
    ].head(120).copy()

    # Inject clean non-harm IT01 billing-queue complaints in week 6 (also triggers emerging IT01 spike).
    w6 = pd.Timestamp(cal.iloc[-1]["week_start"])
    it01_rows = []
    for k in range(10):
        it01_rows.append(
            {
                "feedback_id": f"TAX01-Q-{k:03d}",
                "created_at": (w6 + pd.Timedelta(days=k % 3, hours=9 + k % 4)).strftime("%Y-%m-%dT%H:%M:%S"),
                "store_id": sids[0],
                "text": "Billing queue was 40 minutes long, only two billing counters open",
                "channel": "in_app" if k % 2 == 0 else "online_review",
                "rating": 2,
            }
        )
    fb_syn = pd.concat([fb_base, pd.DataFrame(it01_rows)], ignore_index=True)

    lab_orig = pd.read_csv(ROOT / "original" / "feedback_labels_train.csv")
    lab_syn = lab_orig[lab_orig["feedback_id"].isin(set(fb_syn["feedback_id"]))].copy()
    if lab_syn.empty:
        lab_syn = pd.DataFrame(
            [{"feedback_id": str(fb_syn.iloc[0]["feedback_id"]), "issue_type_id": "IT01", "severity": "low", "actionable": 1}]
        )

    sm.to_csv(syn_dir / "store_master.csv", index=False)
    cal.to_csv(syn_dir / "week_calendar.csv", index=False)
    tax_mod.to_csv(syn_dir / "issue_taxonomy.csv", index=False)
    fb_syn.to_csv(syn_dir / "feedback.csv", index=False)
    lab_syn.to_csv(syn_dir / "feedback_labels_train.csv", index=False)

    # 1. Verify classifier predictions respect modified IT01 floor vs baseline low floor.
    probe = pd.DataFrame([it01_rows[0]])
    pred_orig = classify_feedback(probe, data_dir=ROOT / "original")
    pred_mod = classify_feedback(probe, data_dir=syn_dir)
    assert pred_orig.loc[0, "issue_type_id"] == "IT01"
    assert pred_orig.loc[0, "severity"] in {"low", "medium"}
    assert pred_mod.loc[0, "issue_type_id"] == "IT01"
    assert pred_mod.loc[0, "severity"] in {"high", "critical"}

    # 2. Run official FULL_CODE/detect.py CLI in fresh subprocess on syn_dir.
    cli_flags_out = tmp_path / "cli_it01_flags.csv"
    proc = subprocess.run(
        [
            sys.executable,
            str(FULL_CODE / "detect.py"),
            "--feedback",
            str(syn_dir / "feedback.csv"),
            "--as-of",
            w6.strftime("%Y-%m-%d"),
            "--out",
            str(cli_flags_out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "flag(s)" in proc.stdout
    cli_flags = pd.read_csv(cli_flags_out)
    assert "IT01" in set(cli_flags["issue_type_id"])

    # 3. Process dataset via website backend and check feedback_enriched.csv.
    proc_res = process_dataset(syn_dir, dataset_name="TaxFloorIT01")
    enr = pd.read_csv(Path(proc_res["artifacts_dir"]) / "feedback_enriched.csv")
    it01_enr = enr[enr["issue_type_id"] == "IT01"]
    assert not it01_enr.empty
    assert (it01_enr["policy_floor"] == "high").all()
    assert it01_enr["severity"].isin(["high", "critical"]).all()

    # 4. Load via AppTest Dataset Manager & verify IT01 floor & HIGH severity render in UI.
    at = AppTest.from_file(str(FULL_CODE / "app.py")).run(timeout=30)
    [s for s in at.selectbox if s.label == "Dataset source"][0].set_value("Alternative local directory").run(timeout=30)
    [t for t in at.text_input if t.label == "Local dataset directory path"][0].set_value(str(syn_dir)).run(timeout=30)
    [b for b in at.button if b.label == "Process Dataset"][0].click().run(timeout=60)
    assert not at.exception

    at.sidebar.radio[0].set_value("Feedback explorer").run(timeout=30)
    assert not at.exception
    [r for r in at.radio if r.label == "Date scope"][0].set_value("Custom date range").run(timeout=30)
    [ms for ms in at.multiselect if ms.label == "Issue type"][0].set_value(["Checkout & Billing Queue"]).run(timeout=30)
    assert not at.exception
    md_text = "\n".join(str(m.value) for m in at.markdown)
    assert "policy floor: `high`" in md_text
    assert ("`HIGH`" in md_text) or ("`CRITICAL`" in md_text)

    assert _sha256(model_path) == model_hash_before


# ==============================================================================
# Fix 3 & Fix 4: Disguised + shifted + synthetic incident CLI vs Website parity
# ==============================================================================
def test_fix3_fix4_disguised_shifted_synthetic_cli_vs_website_parity(tmp_path, monkeypatch):
    monkeypatch.setenv("VOS_DATASETS_DIR", str(tmp_path / "datasets_store"))

    dis_dir = tmp_path / "disguised_shifted"
    dis_dir.mkdir(parents=True)

    sm = pd.read_csv(ROOT / "original" / "store_master.csv", dtype={"store_id": str}).copy()
    cal = pd.read_csv(ROOT / "original" / "week_calendar.csv").head(10).copy()
    tax = pd.read_csv(ROOT / "original" / "issue_taxonomy.csv").copy()
    fb_orig = pd.read_csv(ROOT / "original" / "feedback.csv", dtype={"store_id": str})
    lab_orig = pd.read_csv(ROOT / "original" / "feedback_labels_train.csv")

    # Slice first 10 weeks (contains real May 11 & May 25 emerging flags + quiet week 10).
    end_cutoff = pd.to_datetime(cal["week_end"]).max() + pd.Timedelta(days=1)
    fb = fb_orig[pd.to_datetime(fb_orig["created_at"]) < end_cutoff].copy().reset_index(drop=True)
    lab = lab_orig[lab_orig["feedback_id"].isin(set(fb["feedback_id"]))].copy()

    # Replace all store_ids with XST-0001..XST-0060 (keep store_name intact for locality matching).
    sid_map = {old: f"XST-{i + 1:04d}" for i, old in enumerate(sm["store_id"].tolist())}
    sm["store_id"] = sm["store_id"].map(sid_map)
    if "opened_date" in sm.columns:
        sm["opened_date"] = (pd.to_datetime(sm["opened_date"]) + pd.Timedelta(weeks=37)).dt.strftime("%Y-%m-%d")
    fb["store_id"] = fb["store_id"].map(lambda s: sid_map.get(s, s) if pd.notna(s) else s)

    # Shift all dates by +37 weeks.
    shift = pd.Timedelta(weeks=37)
    cal["week_start"] = (pd.to_datetime(cal["week_start"]) + shift).dt.strftime("%Y-%m-%d")
    cal["week_end"] = (pd.to_datetime(cal["week_end"]) + shift).dt.strftime("%Y-%m-%d")
    fb["created_at"] = (pd.to_datetime(fb["created_at"]) + shift).dt.strftime("%Y-%m-%dT%H:%M:%S")

    # Replace all feedback_ids with RND-* in both feedback.csv and feedback_labels_train.csv.
    fid_map = {old: f"RND-{i + 1:06d}" for i, old in enumerate(fb["feedback_id"].tolist())}
    fb["feedback_id"] = fb["feedback_id"].map(fid_map)
    lab["feedback_id"] = lab["feedback_id"].map(fid_map)

    # Inject synthetic IT10 emerging incident in shifted week 10 at first XST store.
    target_sid = sm.iloc[0]["store_id"]
    w10_start = pd.Timestamp(cal.iloc[-1]["week_start"])
    synth_rows = [
        {
            "feedback_id": f"RND-SYN-{k:03d}",
            "created_at": (w10_start + pd.Timedelta(days=k % 4, hours=10 + k % 5)).strftime("%Y-%m-%dT%H:%M:%S"),
            "store_id": target_sid,
            "text": "Freezer is broken and ice cream completely melted in dairy chiller",
            "channel": "in_app" if k % 2 == 0 else "online_review",
            "rating": 1,
        }
        for k in range(14)
    ]
    fb = pd.concat([fb, pd.DataFrame(synth_rows)], ignore_index=True)

    sm.to_csv(dis_dir / "store_master.csv", index=False)
    cal.to_csv(dis_dir / "week_calendar.csv", index=False)
    tax.to_csv(dis_dir / "issue_taxonomy.csv", index=False)
    fb.to_csv(dis_dir / "feedback.csv", index=False)
    lab.to_csv(dis_dir / "feedback_labels_train.csv", index=False)

    # Process via website backend (process_dataset).
    res = process_dataset(dis_dir, dataset_name="DisguisedShiftedParity")
    web_alerts = pd.read_csv(Path(res["artifacts_dir"]) / "alerts_detailed.csv")
    assert not web_alerts.empty
    assert (web_alerts["store_id"].str.startswith("XST-")).all()
    assert web_alerts["evidence_feedback_ids"].str.contains("RND-").all()

    # Check shifted synthetic incident week (week 10) and historical alert weeks (weeks 7 & 9).
    test_weeks = [
        pd.Timestamp(cal.iloc[6]["week_start"]).strftime("%Y-%m-%d"),  # shifted 2026-05-11
        pd.Timestamp(cal.iloc[8]["week_start"]).strftime("%Y-%m-%d"),  # shifted 2026-05-25
        w10_start.strftime("%Y-%m-%d"),                                 # shifted synthetic IT10 week
    ]
    synth_week_flags = web_alerts[web_alerts["as_of_week_start"] == w10_start.strftime("%Y-%m-%d")]
    assert ((synth_week_flags["store_id"] == target_sid) & (synth_week_flags["issue_type_id"] == "IT10")).any()

    flag_cols = ["as_of_week_start", "store_id", "issue_type_id", "confidence", "evidence_feedback_ids"]
    for wk in test_weeks:
        cli_out = tmp_path / f"cli_{wk}.csv"
        subprocess.run(
            [
                sys.executable,
                str(FULL_CODE / "detect.py"),
                "--feedback",
                str(dis_dir / "feedback.csv"),
                "--as-of",
                wk,
                "--out",
                str(cli_out),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        cli_df = pd.read_csv(cli_out)
        web_df = web_alerts[web_alerts["as_of_week_start"] == wk][flag_cols].reset_index(drop=True)
        assert len(cli_df) == len(web_df)
        assert list(cli_df.columns) == flag_cols
        assert cli_df["as_of_week_start"].tolist() == web_df["as_of_week_start"].tolist()
        assert cli_df["store_id"].tolist() == web_df["store_id"].tolist()
        assert cli_df["issue_type_id"].tolist() == web_df["issue_type_id"].tolist()
        assert np.allclose(cli_df["confidence"], web_df["confidence"], atol=1e-6)
        assert cli_df["evidence_feedback_ids"].tolist() == web_df["evidence_feedback_ids"].tolist()


# ==============================================================================
# Fix 5: Offline socket-blocked & no-fit guard on detect.py + protected SHA-256
# ==============================================================================
def test_fix5_detect_offline_no_fit_and_protected_hashes(tmp_path):
    hashes_before = _snapshot_protected_hashes()
    out_csv = tmp_path / "offline_detect.csv"

    script = f"""
import os, socket, sys
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
def _blocked(*a, **k):
    raise OSError("network disabled")
socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked

sys.path.insert(0, {str(FULL_CODE)!r})
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from vos_classifier.model import FeatureBuilder, VoSClassifier
from vos_classifier.pipeline import ClassifierPipeline

def _no_fit(*a, **k):
    raise AssertionError("Training/fitting must not run during inference")

TfidfVectorizer.fit = _no_fit
TfidfVectorizer.fit_transform = _no_fit
LinearSVC.fit = _no_fit
FeatureBuilder.fit = _no_fit
VoSClassifier.fit = _no_fit
ClassifierPipeline.train = classmethod(lambda cls, *a, **k: _no_fit())

import detect
sys.argv = ["detect.py", "--feedback", {str(ROOT / "original" / "feedback.csv")!r}, "--as-of", "2026-05-25", "--out", {str(out_csv)!r}]
detect.main()

heavy = [m for m in sys.modules if m.split(".")[0] in {{"onnxruntime", "tokenizers", "huggingface_hub", "transformers", "torch"}}]
assert not heavy, f"Unexpected heavy imports: {{heavy}}"
print("NO_FIT_OFFLINE_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "NO_FIT_OFFLINE_OK" in proc.stdout

    cli_df = pd.read_csv(out_csv)
    sub_flags = pd.read_csv(ROOT / "submission" / "R5_emerging_flags.csv")
    sub_may25 = sub_flags[sub_flags["as_of_week_start"] == "2026-05-25"].reset_index(drop=True)
    pd.testing.assert_frame_equal(cli_df, sub_may25)

    assert _snapshot_protected_hashes() == hashes_before
