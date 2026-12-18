"""Integrity and official-submission checks independent of dashboard implementation."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freeze_hashes import differences
from package import package

ROOT = Path(__file__).resolve().parents[2]


def test_frozen_files_match_the_committed_manifest():
    """detect.py, emerging/*.py, the model and the official evaluate.py only change together with docs/FROZEN_HASHES.json."""
    assert differences() == []


def test_submission_contract():
    f = pd.read_csv(ROOT / "submission/R5_emerging_flags.csv")
    p = pd.read_csv(ROOT / "submission/R5_predictions.csv")
    assert list(p) == ["feedback_id", "issue_type_id", "severity", "actionable"]
    assert list(f) == ["as_of_week_start", "store_id", "issue_type_id", "confidence", "evidence_feedback_ids"]
    assert f.confidence.between(0, 1).all()
    assert (pd.to_datetime(f.as_of_week_start).dt.day_of_week == 0).all()
    assert f.evidence_feedback_ids.str.split(";").map(lambda ids: len(set(ids)) >= 2).all()
    assert (
        ROOT / "submission/detector_cmd.txt"
    ).read_text().strip() == "python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}"


def test_package_determinism_and_exclusions(tmp_path):
    # Build a small fixture; do not race with agents editing real source files.
    from package import REQUIRED

    for name in REQUIRED | {
        ".gitignore",
        "FULL_CODE/local_state/reviews.json",
        "FULL_CODE/artifacts/feedback_enriched.csv",
    }:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("fixture")
    out = package("test", tmp_path)
    first = out.read_bytes()
    assert package("test", tmp_path).read_bytes() == first
    with zipfile.ZipFile(out) as z:
        assert not any("local_state" in n or n.endswith("feedback_enriched.csv") for n in z.namelist())
        manifest = json.loads(z.read("FULL_CODE/docs/PACKAGE_MANIFEST.json"))
        assert all(hashlib.sha256(z.read(n)).hexdigest() == h for n, h in manifest.items())
