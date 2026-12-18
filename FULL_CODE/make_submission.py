"""Write submission/R5_predictions.csv (all 39,769 rows, committed TF-IDF model) and submission/R5_emerging_flags.csv
(the detector command run week by week, exactly as detector_cmd.txt specifies) + submission/detector_cmd.txt.

Run: python FULL_CODE/make_submission.py --data data [--flags-only] [--workers 3]

--flags-only keeps the existing R5_predictions.csv and only verifies that it equals what the committed classifier
produces now (so the local evidence check (d) is consistent with the flags). Each week's flags come from a separate
process running the exact detector command on the full feedback file; the command itself discards rows after that
week's Sunday, so the submitted file is exactly what `detector_cmd.txt` reproduces week by week.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from vos_classifier.pipeline import ClassifierPipeline  # noqa: E402

CMD = "python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--weeks", default="all", help="'all' (1-26) or 'test' (14-26)")
    ap.add_argument("--flags-only", action="store_true", help="keep R5_predictions.csv (verified, not rewritten)")
    ap.add_argument("--workers", type=int, default=1, help="weeks run in parallel processes (results are identical)")
    a = ap.parse_args()
    data = Path(a.data).resolve()
    sub = ROOT / "submission"
    sub.mkdir(exist_ok=True)
    fb = pd.read_csv(data / "feedback.csv", dtype={"store_id": str})
    model = HERE / "trained_models" / "vos_tfidf_v1.joblib"
    pipe = ClassifierPipeline.load(model) if model.exists() else ClassifierPipeline.train(data)
    t = time.perf_counter()
    pred = pipe.classify(fb, data)[["feedback_id", "issue_type_id", "severity", "actionable"]]
    if a.flags_only:
        old = pd.read_csv(sub / "R5_predictions.csv", dtype=str)
        new = pred.astype(str)
        same = old.sort_values("feedback_id").reset_index(drop=True).equals(new.sort_values("feedback_id").reset_index(drop=True))
        if not same:
            raise SystemExit("submission/R5_predictions.csv differs from the committed classifier's output; rerun without --flags-only")
        print(f"R5_predictions.csv verified unchanged ({len(old)} rows) in {time.perf_counter() - t:.1f}s")
    else:
        pred.to_csv(sub / "R5_predictions.csv", index=False)
        print(f"R5_predictions.csv: {len(pred)} rows in {time.perf_counter() - t:.1f}s")

    cal = pd.read_csv(data / "week_calendar.csv")
    weeks = cal if a.weeks == "all" else cal[cal.labelled_period == "test"]
    tmp = Path(tempfile.mkdtemp(prefix="vos_weekly_flags_"))

    def run(w):
        out = tmp / f"flags_{w.week_start}.csv"
        # split first, then fill in: a folder name may contain spaces
        cmd = [part.format(feedback=str(data / "feedback.csv"), asof=w.week_end, out=str(out)) for part in CMD.split()]
        cmd[0] = sys.executable
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True)
        return time.perf_counter() - t0, pd.read_csv(out, dtype=str)

    with ThreadPoolExecutor(max(1, a.workers)) as ex:
        res = list(ex.map(run, weeks.itertuples()))
    times = [r[0] for r in res]
    flags = pd.concat([r[1] for r in res], ignore_index=True)
    flags.to_csv(sub / "R5_emerging_flags.csv", index=False)
    (sub / "detector_cmd.txt").write_text(CMD + "\n")
    print(f"R5_emerging_flags.csv: {len(flags)} flags over {len(res)} weeks; per-week detector time max {max(times):.1f}s, "
          f"mean {sum(times) / len(times):.1f}s (workers={a.workers})")


if __name__ == "__main__":
    main()
