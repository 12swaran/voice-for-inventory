"""Repository layout, and documentation that can be checked from inside the repository (faults F2, F5, F12, F13)."""

import json
import re
import subprocess

import pandas as pd
import pytest
from conftest import FULL_CODE, ROOT, missing_data

from voice.escalation import EVIDENCE, escalation_rule, precision_statement
from voice.reports import trend_rule

DOCS = [
    ROOT / "README.md",
    *sorted((FULL_CODE / "docs").glob("*.md")),
    FULL_CODE / "experiments" / "README.md",
]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_top_level_holds_only_the_allowed_entries():
    if (ROOT / ".git").exists():
        r = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True
        )
        r.check_returncode()
        top = {
            line.strip('"').split("/")[0]
            for line in r.stdout.splitlines()
            if (ROOT / line.strip('"')).exists()
        }
    else:
        # In an extracted ZIP, inspect its digest inventory rather than the enclosing Git checkout.
        manifest = json.loads((FULL_CODE / "docs" / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
        top = {name.split("/")[0] for name in manifest}
    assert (
        {"README.md", ".gitignore", "submission", "FULL_CODE"}
        <= top
        <= {"README.md", ".gitignore", "submission", "FULL_CODE", "LICENSE"}
    )


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_cited_files_exist(doc):
    text = doc.read_text(encoding="utf-8")
    made_later = {
        "FULL_CODE/docs/PACKAGE_MANIFEST.json",
        "FULL_CODE/local_state",
        "FULL_CODE/.env",
        "FULL_CODE/trained_models/components",
    }
    # Generated files are checked after setup and never committed with the source.
    if not (FULL_CODE / "artifacts" / "feedback_enriched.csv").exists():
        made_later.add("FULL_CODE/artifacts")
    if not (FULL_CODE / "web" / "dist" / "index.html").exists():
        made_later.add("FULL_CODE/web/dist")
    missing = []
    for target in re.findall(r"\]\((?!https?:|#)([^)#\s]+)", text):
        if not (doc.parent / target).exists():
            missing.append(target)
    for path in re.findall(r"(?:FULL_CODE|submission)/[\w./-]*[\w]", text):
        if not (ROOT / path).exists() and not any(path.startswith(x) for x in made_later):
            missing.append(path)
    assert not missing


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_no_references_to_folders_that_are_not_shipped(doc):
    for line in doc.read_text(encoding="utf-8").splitlines():
        if re.search(r"(?<![\w/.-])(?:research|original|work|pack)/", line):
            assert re.search(
                r"external|not shipped|not in the repository|excluded|never packaged", line, re.IGNORECASE
            ), f"{doc.name}: {line[:160]}"


def test_readme_states_the_rules_and_both_scores():
    for text in (escalation_rule(), trend_rule(), precision_statement()):
        assert text in README
    oof = json.loads((EVIDENCE / "score_oof.json").read_text(encoding="utf-8"))
    assert oof["n_scored"] == 3000 and f"{oof['primary_score']:.3f}" in README
    assert "in-sample" in README and "out-of-fold" in README
    if missing_data():
        assert "0.800" in README
    else:
        ins = json.loads((FULL_CODE / "artifacts" / "score.json").read_text(encoding="utf-8"))
        assert f"{ins['primary_score']:.3f}" in README and oof["formula"] == ins["formula"]


def test_evidence_has_no_feedback_dumps():
    for p in (EVIDENCE).rglob("*"):
        if p.is_file():
            assert p.stat().st_size < 150_000 and "Customer:" not in p.read_text(encoding="utf-8"), p.name


def test_safety_audit_and_channel_boost_decisions_are_recorded():
    audit = json.loads((EVIDENCE / "safety_word_audit.json").read_text(encoding="utf-8"))
    boost = json.loads((EVIDENCE / "channel_boost.json").read_text(encoding="utf-8"))
    assert audit["firewall_raise_to_high"]["gate"]["passed"] is False and audit["decision"].startswith(
        "not adopted"
    )
    assert (
        not all(boost["checks"].values())
        and json.loads((FULL_CODE / "configs" / "detector.json").read_text())["corroboration"] is None
    )


def test_safety_words_go_to_review_without_changing_labels():
    from vos_classifier import load_engine

    e = load_engine()
    p = e.classify(
        pd.DataFrame({"text": ["Do you stock peanut free cookies?", "The queue at billing was slow"]})
    )
    assert (
        p.safety_word.tolist() == ["allergen", ""]
        and p.needs_review[0] == 1
        and p.severity[0] in ("low", "medium")
    )
