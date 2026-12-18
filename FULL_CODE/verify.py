"""Reproducibility checks, with sockets blocked during inference."""

import json
import socket
import tempfile
from pathlib import Path

import pandas as pd

from emerging.engine import run_week
from freeze_hashes import differences

ROOT = Path(__file__).resolve().parent.parent
fb = pd.read_csv(ROOT / "data/feedback.csv")
f = pd.read_csv(ROOT / "submission/R5_emerging_flags.csv")
result = {"frozen_files": differences() or "unchanged"}
# Use an alert-bearing week; compare actual CLI engine result to the integrated run.
week = f.as_of_week_start.iloc[0]
original_socket = socket.socket


class OfflineSocket:
    def __init__(self, *a, **k):
        raise RuntimeError("Network disabled for offline verification")


socket.socket = OfflineSocket
try:
    base, info = run_week(ROOT / "data/feedback.csv", week)
    expected = f[f.as_of_week_start.eq(week)].reset_index(drop=True)
    pd.testing.assert_frame_equal(base, expected)
    result["weekly_output_matches_submission"] = True
    result["offline_run"] = info
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        shift = pd.Timedelta(weeks=37)
        sid = {s: f"SHOP-{i:03d}" for i, s in enumerate(pd.read_csv(ROOT / "data/store_master.csv").store_id)}
        fid = {s: f"ROW-{i:06d}" for i, s in enumerate(fb.feedback_id)}
        for name in [
            "feedback.csv",
            "store_master.csv",
            "week_calendar.csv",
            "issue_taxonomy.csv",
            "feedback_labels_train.csv",
        ]:
            d = pd.read_csv(ROOT / "data" / name)
            if "feedback_id" in d:
                d["feedback_id"] = d.feedback_id.map(fid)
            if "store_id" in d:
                d["store_id"] = d.store_id.map(sid)
            for col in ["created_at", "week_start", "week_end"]:
                if col in d:
                    d[col] = pd.to_datetime(d[col]) + shift
            d.sample(frac=1, random_state=42).to_csv(td / name, index=False)
        disguised, _ = run_week(td / "feedback.csv", str(pd.Timestamp(week) + shift))
        disguised.store_id = disguised.store_id.map({v: k for k, v in sid.items()})
        disguised.as_of_week_start = (pd.to_datetime(disguised.as_of_week_start) - shift).dt.strftime(
            "%Y-%m-%d"
        )
        reverse = {v: k for k, v in fid.items()}
        disguised.evidence_feedback_ids = disguised.evidence_feedback_ids.map(
            lambda s: ";".join(reverse[x] for x in s.split(";"))
        )
        pd.testing.assert_frame_equal(disguised.reset_index(drop=True), base.reset_index(drop=True))
        result["changed_ids_shifted_dates_shuffled_rows"] = True
finally:
    socket.socket = original_socket
(ROOT / "FULL_CODE/artifacts").mkdir(exist_ok=True)
(ROOT / "FULL_CODE/artifacts/verification.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
