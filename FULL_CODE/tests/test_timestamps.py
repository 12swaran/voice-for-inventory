"""Timestamps with a time zone give the same result as the official format (fault F15)."""
import subprocess
import sys

import pandas as pd

from conftest import DATA, FULL_CODE, ROOT
from timestamps import local_time


def test_offsets_are_converted_to_indian_time():
    s = pd.Series(["2026-05-10T23:30:00", "2026-05-10T23:30:00+05:30", "2026-05-10T18:00:00Z"])
    assert local_time(s).nunique() == 1 and local_time(s[1:]).dt.tz is None
    assert local_time(pd.Series(["2026-05-10", "not a date"]), errors="coerce").isna().tolist() == [False, True]


def test_detector_accepts_offsets_and_gives_the_submitted_flags(tmp_path):
    for n in ("store_master.csv", "issue_taxonomy.csv", "week_calendar.csv", "feedback_labels_train.csv"):
        (tmp_path / n).write_bytes((DATA / n).read_bytes())
    fb = pd.read_csv(DATA / "feedback.csv", dtype=str, keep_default_na=False)
    fb["created_at"] += "+05:30"
    fb.to_csv(tmp_path / "feedback.csv", index=False)
    r = subprocess.run([sys.executable, str(FULL_CODE / "detect.py"), "--feedback", str(tmp_path / "feedback.csv"), "--as-of", "2026-05-24", "--out", str(tmp_path / "f.csv")],
                       cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    want = pd.read_csv(ROOT / "submission" / "R5_emerging_flags.csv", dtype=str)
    assert pd.read_csv(tmp_path / "f.csv", dtype=str).equals(want[want.as_of_week_start.eq("2026-05-18")].reset_index(drop=True))
