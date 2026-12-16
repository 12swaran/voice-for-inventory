"""Minimal integration example: classify new feedback with the committed engine (no retraining, no network).

    python FULL_CODE/examples/classify_new_feedback.py                       # built-in demo texts
    python FULL_CODE/examples/classify_new_feedback.py --csv new.csv --out preds.csv

`new.csv` needs a `text` column. These columns are optional: feedback_id, channel, created_at, store_id, rating.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # FULL_CODE/
from vos_classifier import classify_feedback  # noqa: E402

DEMO = pd.DataFrame({
    "feedback_id": ["N1", "N2", "N3", "N4", "N5"],
    "channel": ["online_review", "call_centre_ticket", "in_app", "staff_shift_note", "online_review"],
    "store_id": [None, None, None, None, None],
    "rating": [1, None, 2, None, 5],
    "text": [
        "Waited 35 minutes at billing in the Kothrud store, only two counters open.",
        "Customer: cookies mein peanut tha par label pe nahi likha, mere bachche ko allergy hai, reaction hua",
        "app la payment fail aachu, kaasu cut aayiduchu aana order varala",
        "frzr temp high since morning, ice cream soft, AMC called",
        "Staff were very helpful today, thanks!",
    ],
})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--out")
    a = ap.parse_args()
    df = pd.read_csv(a.csv, dtype={"store_id": str}) if a.csv else DEMO
    out = classify_feedback(df)          # optional: classify_feedback(df, data_dir="data") to use a fresh store master/taxonomy
    cols = ["feedback_id", "issue_type_id", "issue_type_name", "severity", "actionable", "owner_function", "needs_review", "lang",
            "store_id_inferred"]
    if a.out:
        out.to_csv(a.out, index=False)
        print(f"wrote {len(out)} rows -> {a.out}")
    else:
        pd.set_option("display.width", 200)
        print(out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
