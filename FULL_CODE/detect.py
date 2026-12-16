#!/usr/bin/env python3
"""R5 weekly emerging-issue detector (competition command).

    python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}

Writes the flags for the Monday-Sunday week that contains --as-of, using ONLY rows with created_at <= that Sunday
23:59:59. Every data file is read from the folder that contains --feedback. Offline, CPU only, deterministic.
No dates, week numbers, store ids or feedback ids are hard-coded; disguised copies of the data work unchanged.

Pipeline: TF-IDF classifier (FULL_CODE/trained_models/vos_tfidf_v1.joblib, trained only on the official labels)
-> store resolution (store_id, else exact locality in the text) -> weekly store x issue counts -> statistical
emerging-issue score (FULL_CODE/emerging, configuration in emerging/config.py) -> at most 3 flags per week, each citing
>= 2 same-store, same-week records of the flagged issue. Method and evidence: DETECTOR_RECOMMENDATION.md.
The previous reference detector is archived in work/archive/detect_v1_reference.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from emerging.config import FINAL_CONFIG  # noqa: E402
from emerging.engine import run_week  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="R5 emerging-issue detector: one week's flags")
    ap.add_argument("--feedback", required=True, help="path to feedback.csv (reference files are read from the same folder)")
    ap.add_argument("--as-of", dest="as_of", required=True, help="YYYY-MM-DD; any day of the week to flag")
    ap.add_argument("--out", required=True, help="output CSV (as_of_week_start,store_id,issue_type_id,confidence,evidence_feedback_ids)")
    a = ap.parse_args()
    flags, info = run_week(a.feedback, a.as_of, FINAL_CONFIG)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    flags.to_csv(out, index=False)
    mem = ""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        mem = f", peak RAM {getattr(mi, 'peak_wset', mi.rss) / 2**20:.0f} MB"
    except Exception:  # psutil is optional
        pass
    print(f"as-of {info['monday']}: {len(flags)} flag(s) from {info['rows_used']} rows in {info['total_s']:.1f}s "
          f"(classify {info['classify_s']:.1f}s){mem} -> {out}")


if __name__ == "__main__":
    main()
