"""Experiments A-H on the real data, scored with the UNMODIFIED official evaluate.py against the public worked example.

* A1: the organisers' baseline.py run as shipped (its own keyword classifier + its detector)
* A2: baseline detection logic (baseline.emerging_flags, unchanged) fed with OUR classifier's labels
* every stage-1 configuration in _configs.py

Outputs: results/detector/public_incident_results.json, detector_experiment_results_stage1.csv,
         work/detector/public_flags/<config>.csv
"""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from _common import DATA, PACK, RESULTS, ROOT, WORK, dump, master_and_cube, sha
from _configs import STAGE1
from emerging.cube import build_cube
from emerging.registry import LamCache, run_config
from emerging.select import cite_evidence

RAW = ROOT.parent / "raw" / "R5_Voice_of_Store_Engine" / "R5_Voice_of_Store_Engine"
assert sha(PACK / "evaluate.py") == sha(RAW / "evaluate.py"), "pack/evaluate.py differs from the official file"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV = load_module(PACK / "evaluate.py", "official_evaluate")
BL = load_module(RAW / "baseline" / "baseline.py", "official_baseline")

refs, fb, pred, m, cube = master_and_cube()
truth = EV.load_truth(DATA / "feedback_labels_train.csv")
incidents = pd.read_csv(DATA / "emerging_incidents_train.csv", dtype=str)
evidence = EV.Evidence(DATA / "feedback.csv", DATA / "store_master.csv")
ours_pred = pred[["feedback_id", "issue_type_id", "severity", "actionable"]].copy()
ours_pred["actionable"] = ours_pred["actionable"].astype(int)
OUTF = WORK / "public_flags"
OUTF.mkdir(exist_ok=True)


def official(pred_df, flags_df):
    fl = flags_df.copy()
    tmp = OUTF / "_tmp.csv"
    fl.to_csv(tmp, index=False)
    fl = EV.load_flags(tmp)
    return EV.score(pred_df, truth, fl, incidents, evidence)


def summarise(name, r, flags, runtime, extra=None):
    inc = r["incidents"][0]
    hidden_half = flags[pd.to_datetime(flags["as_of_week_start"]) >= cube.week_starts[13]] if len(flags) else flags
    out = {"method": name, "public_first_valid_flag": inc["your_first_matching_flag"], "public_lead_weeks": inc["lead_weeks"],
           "public_incident_score": inc["incident_score"], "flags_weeks_1_13": r["n_flags"], "avg_flags_per_week_1_13": r["avg_flags_per_week"],
           "flood_factor_1_13": r["flood_factor"], "lead_score_1_13": r["lead_score"], "valid_flags_1_13": r["n_flags_valid"],
           "rejected_flags_1_13": r["n_flags_rejected"], "avg_flags_per_week_14_26": round(len(hidden_half) / 13, 3),
           "classification_score_train": r["classification_score"], "primary_score_train": r["primary_score"],
           "detector_runtime_s": round(runtime, 3)}
    out.update(extra or {})
    return out


rows, details = [], {}

# ---------------------------------------------------------------- A1: original baseline, as shipped
bdir = WORK / "baseline_run"
if bdir.exists():
    shutil.rmtree(bdir)
(bdir / "baseline").mkdir(parents=True)
shutil.copy(RAW / "baseline" / "baseline.py", bdir / "baseline" / "baseline.py")
shutil.copytree(DATA, bdir / "data")
t = time.perf_counter()
subprocess.run([sys.executable, str(bdir / "baseline" / "baseline.py")], check=True, cwd=bdir, capture_output=True)
rt = time.perf_counter() - t
bpred = EV.load_predictions(bdir / "submission" / "R5_predictions.csv")
bflags = pd.read_csv(bdir / "submission" / "R5_emerging_flags.csv", dtype=str)
r = official(bpred, bflags)
rows.append(summarise("A1_original_baseline (keyword classifier + baseline detector)", r, bflags, rt, {"normalisation": "raw count"}))
details["A1"] = r

# ---------------------------------------------------------------- A2 (exact baseline code, our labels)
lab = fb.merge(ours_pred, on="feedback_id")
weeks = refs["calendar"]["week_start"].dt.strftime("%Y-%m-%d").tolist()
names = dict(zip(refs["store_master"]["store_id"], refs["store_master"]["store_name"]))
t = time.perf_counter()
a2 = BL.emerging_flags(lab, weeks, emit=weeks, names=names)
rt = time.perf_counter() - t
r = official(ours_pred, a2)
a2.to_csv(OUTF / "A2_exact_baseline_code_our_labels.csv", index=False)
rows.append(summarise("A2_exact_baseline_code_our_classifier", r, a2, rt, {"normalisation": "raw count"}))
details["A2_exact"] = r

# ---------------------------------------------------------------- stage-1 configurations
cubes = {"all": cube, "store_id_only": build_cube(m, refs, cube.W, count_mode="store_id_only"),
         "actionable": build_cube(m, refs, cube.W, count_mode="actionable")}
caches = {k: LamCache(v) for k, v in cubes.items()}
s_inc = cube.stores.index(incidents.store_ids[0].upper())
i_inc = cube.issues.index(incidents.issue_type_id[0])
w_on = (pd.Timestamp(incidents.onset_week_start[0]) - cube.week_starts[0]).days // 7
cfgs = list(STAGE1) + [{**STAGE1[[c["name"] for c in STAGE1].index("F_poisson_expected")], "name": "F_poisson_expected_ACTIONABLE_ONLY",
                        "cube": "actionable"}]
for cfg in cfgs:
    cb = cubes[cfg.get("cube", "all")]
    t = time.perf_counter()
    sel, score = run_config(cb, cfg, caches[cfg.get("cube", "all")])
    flags = cite_evidence(cb, sel)
    rt = time.perf_counter() - t
    flags.to_csv(OUTF / f"{cfg['name']}.csv", index=False)
    r = official(ours_pred, flags)
    # diagnostics: the incident cell's score and rank among that week's candidates, onset..onset+3
    diag = {}
    for w in range(w_on, w_on + 4):
        cnt = cb.C[s_inc, i_inc, w]
        sc = score[s_inc, i_inc, w]
        elig = (cb.C[:, :, w] >= 2)
        rank = int((score[:, :, w][elig] > sc).sum()) + 1 if cnt >= 2 else None
        diag[f"wk{w + 1}"] = {"count": int(cnt), "score": round(float(sc), 2), "rank_among_cells_with_2plus": rank}
    rows.append(summarise(cfg["name"], r, flags, rt, {"normalisation": cfg.get("norm", "-"), "incident_cell": diag}))
    details[cfg["name"]] = {k: r[k] for k in ("incidents", "n_flags", "n_flags_valid", "rejection_reasons", "avg_flags_per_week", "lead_score")}

tab = pd.DataFrame(rows)
tab.drop(columns=["incident_cell"]).to_csv(RESULTS / "detector_experiment_results_stage1.csv", index=False)
dump({"rows": rows, "details": details, "incident": incidents.to_dict(orient="records")}, "public_incident_results.json")
pd.set_option("display.width", 250)
print(tab[["method", "public_first_valid_flag", "public_lead_weeks", "lead_score_1_13", "avg_flags_per_week_1_13",
           "avg_flags_per_week_14_26", "rejected_flags_1_13", "detector_runtime_s"]].to_string())
for r_ in rows:
    if "incident_cell" in r_:
        print(r_["method"], r_["incident_cell"])
