"""Shared test setup.

* Every test reads the official CSVs from ROOT/data, the folder the README asks you to fill (`DATA` below).
* If data/ is incomplete, tests that need it are skipped with a message that says what to do.
* If `FULL_CODE/artifacts/feedback_enriched.csv` is missing (a fresh clone), the analytical build runs once before the
  first test. It never writes submission/ files.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
FULL_CODE = TESTS.parent
ROOT = FULL_CODE.parent
DATA = ROOT / "data"
sys.path.insert(0, str(FULL_CODE))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

DATA_FILES = ("feedback.csv", "feedback_labels_train.csv", "store_master.csv", "issue_taxonomy.csv", "week_calendar.csv",
              "emerging_incidents_train.csv")
NEEDS_NO_DATA = {"test_package_extended.py", "test_compliance.py", "test_repository.py", "test_config.py"}


def missing_data() -> list[str]:
    return [n for n in DATA_FILES if not (DATA / n).is_file()]


def pytest_collection_modifyitems(config, items):
    gone = missing_data()
    if not gone:
        return
    skip = pytest.mark.skip(reason=f"put the six official CSV files in {DATA} first; missing: {', '.join(gone)}")
    for item in items:
        if Path(str(item.fspath)).name not in NEEDS_NO_DATA:
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def built_artifacts():
    """Build dashboard artifacts once if this clone has none yet (about a minute on a laptop)."""
    if not missing_data() and not (FULL_CODE / "artifacts" / "feedback_enriched.csv").is_file():
        r = subprocess.run([sys.executable, str(FULL_CODE / "build.py"), "--data", str(DATA), "--out",
                            str(FULL_CODE / "artifacts"), "--no-submission"], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode:
            pytest.exit(f"build.py failed, so the tests cannot run:\n{(r.stdout + r.stderr)[-3000:]}", returncode=1)
    if not missing_data() and not (FULL_CODE / "artifacts" / "score.json").is_file():
        from prepare import evaluate_submission
        evaluate_submission()
    return FULL_CODE / "artifacts"
