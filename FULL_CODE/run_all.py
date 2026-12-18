"""One command for everything: submission files, briefs, checks and scores.

    python FULL_CODE/run_all.py --data data [--workers 3]

Steps, in order: 1 predictions and weekly flags (the exact detector command, one process per week), 2 artifacts and briefs,
3 reproducibility checks, 4 official evaluator (in-sample), 5 official evaluator (out-of-fold). It stops at the first failure.
The log is FULL_CODE/artifacts/run_all.log. Nothing is retrained.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

FULL_CODE = Path(__file__).resolve().parent
ROOT = FULL_CODE.parent
OUTPUTS = [ROOT / "submission" / n for n in ("R5_predictions.csv", "R5_emerging_flags.csv", "detector_cmd.txt")]


def hashes() -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing" for p in OUTPUTS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--workers", type=int, default=1, help="weeks detected in parallel; the result is identical")
    a = ap.parse_args()
    data = Path(a.data).resolve()
    if data != (ROOT / "data").resolve():
        ap.error("The checks compare against the project's own data/ folder. Use the website's Data workspace for another dataset.")
    steps = [
        ("submission files, week by week", ["make_submission.py", "--data", str(data), "--workers", str(a.workers)]),
        ("artifacts and briefs", ["build.py", "--data", str(data), "--no-submission"]),
        ("reproducibility checks", ["verify.py"]),
        ("official evaluator, in-sample", ["evaluate.py", "--submission", str(OUTPUTS[0]), "--truth", str(data / "feedback_labels_train.csv"), "--flags", str(OUTPUTS[1]),
                                           "--feedback", str(data / "feedback.csv"), "--stores", str(data / "store_master.csv"),
                                           "--incidents", str(data / "emerging_incidents_train.csv"), "--out", str(FULL_CODE / "artifacts" / "score.json")]),
        ("official evaluator, out-of-fold", ["experiments/24_out_of_fold_score.py"]),
    ]
    before = hashes()
    (FULL_CODE / "artifacts").mkdir(exist_ok=True)
    start = time.perf_counter()
    with open(FULL_CODE / "artifacts" / "run_all.log", "w", encoding="utf-8") as log:
        def say(text: str) -> None:
            print(text, flush=True)
            log.write(text + "\n")

        for n, (name, cmd) in enumerate(steps, 1):
            t = time.perf_counter()
            r = subprocess.run([sys.executable, str(FULL_CODE / cmd[0]), *cmd[1:]], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            log.write(r.stdout)
            say(f"[{n}/{len(steps)}] {name}: {'ok' if r.returncode == 0 else 'FAILED'} in {time.perf_counter() - t:.0f} s")
            if r.returncode:
                print(r.stdout[-4000:])
                return r.returncode
        after = hashes()
        for name in after:
            say(f"{name}: {'unchanged' if after[name] == before[name] else 'changed'}  sha256 {after[name][:16]}")
        say(f"Finished in {time.perf_counter() - start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
