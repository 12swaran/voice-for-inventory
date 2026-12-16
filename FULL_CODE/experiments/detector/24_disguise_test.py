"""Phase 14: disguised-data reproducibility, through the real CLI (python FULL_CODE/detect.py ...).

Builds work/detector/disguised_<tag>/ with: fresh random feedback_ids and store_ids (consistent across every file), all
dates and the calendar shifted by a whole number of weeks, rows shuffled. Runs the detector command for each requested
week (in parallel worker processes), maps flags back to the original ids/dates and compares with the flags of the
original data. With --unseen it also plants a fresh synthetic incident (new texts, new ids) and checks it is flagged.

Usage: python 24_disguise_test.py --weeks all|test|N,M --shift 37 --workers 3 [--unseen]
Outputs: results/detector/disguise_test_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import random
import string
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from _common import DATA, RESULTS, ROOT, WORK

ap = argparse.ArgumentParser()
ap.add_argument("--weeks", default="all")
ap.add_argument("--shift", type=int, default=37)
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--seed", type=int, default=20260627)
ap.add_argument("--unseen", action="store_true")
ap.add_argument("--orig-flags", default=str(ROOT / "work" / "weekly_flags"))  # written by make_submission.py
a = ap.parse_args()
tag = f"shift{a.shift}" + ("_unseen" if a.unseen else "")
rng = random.Random(a.seed)


def rid(prefix, n):
    return prefix + "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(n))


out_dir = WORK / f"disguised_{tag}"
out_dir.mkdir(parents=True, exist_ok=True)
fb = pd.read_csv(DATA / "feedback.csv", dtype={"store_id": str})
lab = pd.read_csv(DATA / "feedback_labels_train.csv")
sm = pd.read_csv(DATA / "store_master.csv")
tax = pd.read_csv(DATA / "issue_taxonomy.csv")
cal = pd.read_csv(DATA / "week_calendar.csv")
shift = pd.Timedelta(weeks=a.shift)

fid_map, sid_map = {}, {}
for f in fb["feedback_id"]:
    fid_map[f] = rid("FB-", 8)
for s in sm["store_id"]:
    sid_map[s] = rid("ST-", 5)
assert len(set(fid_map.values())) == len(fid_map) and len(set(sid_map.values())) == len(sid_map)

planted = None
if a.unseen:
    # a fresh emerging incident the detector has never seen: an IT10 (refrigeration) ramp at a Market store, built from
    # labelled IT10 texts that name no locality; ids are new random ids. Onset = week 17, ramp 2, 4, 7, then 20.
    texts = fb.merge(lab, on="feedback_id")
    texts = texts[(texts["issue_type_id"] == "IT10") & texts["store_id"].notna()]["text"].tolist()
    loc_words = [n.split(" ", 2)[2].lower() for n in sm["store_name"]]
    texts = [t for t in texts if not any(l in t.lower() for l in loc_words)]
    store = sm[sm["format"] == "Saffron Market"].sort_values("store_name").iloc[7]
    start = pd.Timestamp(cal["week_start"].min())
    rows, counts = [], [2, 4, 7, 20]
    onset_w = 16
    for k, n in enumerate(counts):
        for j in range(n):
            day = start + pd.Timedelta(weeks=onset_w + k, days=rng.randint(0, 6), hours=rng.randint(8, 21), minutes=rng.randint(0, 59))
            rows.append({"feedback_id": f"PLANT-{k}-{j}", "channel": "staff_shift_note", "created_at": day.strftime("%Y-%m-%dT%H:%M:%S"),
                         "store_id": store["store_id"], "rating": np.nan, "text": texts[(k * 7 + j) % len(texts)]})
    plant = pd.DataFrame(rows)
    for f in plant["feedback_id"]:
        fid_map[f] = rid("FB-", 8)
    fb = pd.concat([fb, plant], ignore_index=True)
    planted = {"store_original": store["store_id"], "store_name": store["store_name"], "issue": "IT10", "onset_week_index": onset_w + 1,
               "weekly_counts": counts}

d = fb.copy()
d["feedback_id"] = d["feedback_id"].map(fid_map)
d["store_id"] = d["store_id"].map(sid_map)
d["created_at"] = (pd.to_datetime(d["created_at"]) + shift).dt.strftime("%Y-%m-%dT%H:%M:%S")
d = d.sample(frac=1.0, random_state=a.seed).reset_index(drop=True)
d.to_csv(out_dir / "feedback.csv", index=False)
l2 = lab.copy()
l2["feedback_id"] = l2["feedback_id"].map(fid_map)
l2.sample(frac=1.0, random_state=a.seed).to_csv(out_dir / "feedback_labels_train.csv", index=False)
s2 = sm.copy()
s2["store_id"] = s2["store_id"].map(sid_map)
s2.sample(frac=1.0, random_state=a.seed).to_csv(out_dir / "store_master.csv", index=False)
tax.to_csv(out_dir / "issue_taxonomy.csv", index=False)
c2 = cal.copy()
for c in ("week_start", "week_end"):
    c2[c] = (pd.to_datetime(c2[c]) + shift).dt.strftime("%Y-%m-%d")
c2.to_csv(out_dir / "week_calendar.csv", index=False)

if a.weeks == "all":
    weeks = list(range(1, 27))
elif a.weeks == "test":
    weeks = list(range(14, 27))
else:
    weeks = [int(x) for x in a.weeks.split(",")]
cmd_t = (ROOT / "submission" / "detector_cmd.txt").read_text().strip()


def run(feedback, asof, out):
    cmd = cmd_t.format(feedback=str(feedback), asof=asof, out=str(out)).split()
    cmd[0] = sys.executable
    t = time.perf_counter()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    return time.perf_counter() - t, p.stdout.strip()


jobs = []
dflags_dir = out_dir / "flags"
dflags_dir.mkdir(exist_ok=True)
orig_dir = Path(a.orig_flags)
orig_dir.mkdir(parents=True, exist_ok=True)
for w in weeks:
    sunday = pd.Timestamp(cal["week_end"][w - 1])
    jobs.append(("disguised", w, out_dir / "feedback.csv", (sunday + shift).strftime("%Y-%m-%d"), dflags_dir / f"w{w:02d}.csv"))
    if not a.unseen and not (orig_dir / f"flags_{cal['week_start'][w - 1]}.csv").exists():
        jobs.append(("original", w, DATA / "feedback.csv", sunday.strftime("%Y-%m-%d"), orig_dir / f"flags_{cal['week_start'][w - 1]}.csv"))
t0 = time.perf_counter()
with ThreadPoolExecutor(a.workers) as ex:
    res = list(ex.map(lambda j: (j[0], j[1], *run(j[2], j[3], j[4])), jobs))
wall = time.perf_counter() - t0

inv_f = {v: k for k, v in fid_map.items()}
inv_s = {v: k for k, v in sid_map.items()}
mismatch, n_orig, n_disg, planted_hits = [], 0, 0, []
for w in weeks:
    dfl = pd.read_csv(dflags_dir / f"w{w:02d}.csv", dtype=str)
    dfl["store_id"] = dfl["store_id"].map(inv_s)
    dfl["as_of_week_start"] = (pd.to_datetime(dfl["as_of_week_start"]) - shift).dt.strftime("%Y-%m-%d")
    dfl["evidence_feedback_ids"] = dfl["evidence_feedback_ids"].map(lambda x: ";".join(inv_f[i] for i in str(x).split(";")) if isinstance(x, str) else x)
    n_disg += len(dfl)
    if planted:
        hit = dfl[(dfl["store_id"] == planted["store_original"]) & (dfl["issue_type_id"] == planted["issue"])]
        if len(hit):
            planted_hits.append({"week_index": w, "evidence": hit["evidence_feedback_ids"].iloc[0]})
        continue
    ofl = pd.read_csv(orig_dir / f"flags_{cal['week_start'][w - 1]}.csv", dtype=str)
    n_orig += len(ofl)
    key = ["as_of_week_start", "store_id", "issue_type_id", "confidence"]
    a_ = ofl[key + ["evidence_feedback_ids"]].reset_index(drop=True)
    b_ = dfl[key + ["evidence_feedback_ids"]].reset_index(drop=True)
    same_flags = a_[key].equals(b_[key])
    same_ev = [set(x.split(";")) == set(y.split(";")) for x, y in zip(a_["evidence_feedback_ids"], b_["evidence_feedback_ids"])] if same_flags else [False]
    if not (same_flags and all(same_ev)):
        mismatch.append({"week": w, "original": a_.to_dict(orient="records"), "disguised_mapped_back": b_.to_dict(orient="records")})

times = [r[2] for r in res if r[0] == "disguised"]
report = {"tag": tag, "shift_weeks": a.shift, "weeks": weeks, "flags_original": n_orig, "flags_disguised": n_disg,
          "weeks_mismatched": len(mismatch), "mismatches": mismatch[:5], "identical": (len(mismatch) == 0) if not planted else None,
          "planted_incident": planted, "planted_flagged_weeks": planted_hits,
          "planted_first_flag_week": min([h["week_index"] for h in planted_hits]) if planted_hits else None,
          "per_week_runtime_s": {"max": round(max(times), 1), "mean": round(float(np.mean(times)), 1)}, "wall_s": round(wall, 1),
          "workers": a.workers, "stdout_samples": [r[3] for r in res[:3]]}
(RESULTS / f"disguise_test_{tag}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k not in ("mismatches",)}, indent=2, default=str))
