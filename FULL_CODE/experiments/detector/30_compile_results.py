"""Compile the final comparison table results/detector/detector_experiment_results.csv from measured result files.
Nothing here is estimated: every number is read from a results file produced by scripts 21-29, except the per-method
detection-stage runtime / peak RAM, which this script measures (tracemalloc) on the real 26-week cube."""
from __future__ import annotations

import json
import time
import tracemalloc

import numpy as np
import pandas as pd

from _common import RESULTS, master_and_cube
from _finalists import FINALISTS
from emerging.registry import run_config

NORM = {"A1": "raw count (original keyword classifier)", "A2": "raw count, store_id rows only", "A3": "raw count",
        "B": "expected (shrunk store share x week volume) + chain factor", "C": "feedback-rate x footfall (z-score)",
        "D": "expected (shrunk store share x week volume) + chain factor", "E": "expected + chain factor",
        "F": "expected", "G": "expected + chain factor", "H": "expected + chain factor"}

pub = {r["method"]: r for r in json.loads((RESULTS / "final_public_results.json").read_text())["rows"]}
stage1 = pd.read_csv(RESULTS / "detector_experiment_results_stage1.csv")
ho = pd.read_csv(RESULTS / "heldout_simulation_results.csv").set_index("config")
hr = pd.read_csv(RESULTS / "heldout_real_background_results.csv").set_index("config")
e2e = pd.read_csv(RESULTS / "e2e_heldout_summary.csv").set_index("config")
cpu = json.loads((RESULTS / "detector_cpu_benchmark.json").read_text()) if (RESULTS / "detector_cpu_benchmark.json").exists() else {}

refs, fb, pred, master, cube = master_and_cube()
rows = []
a1 = stage1[stage1["method"].str.startswith("A1")].iloc[0]
rows.append({"method": a1["method"], "family": "A1", "normalisation": NORM["A1"], "public_first_valid_flag": a1["public_first_valid_flag"],
             "public_lead_weeks": a1["public_lead_weeks"], "public_lead_score": a1["lead_score_1_13"],
             "avg_flags_per_week_weeks_1_13": a1["avg_flags_per_week_1_13"], "flood_factor_weeks_1_13": a1["flood_factor_1_13"],
             "avg_flags_per_week_weeks_14_26": a1["avg_flags_per_week_14_26"], "evidence_valid_flags_1_13": f"{a1['valid_flags_1_13']}/{a1['flags_weeks_1_13']}",
             "notes": "original pack baseline.py end to end (keyword classifier); not simulated (different classifier)"})
for cfg in FINALISTS:
    name, fam = cfg["name"], cfg["name"][:1]
    tracemalloc.start()
    t = time.perf_counter()
    run_config(cube, cfg)                       # all 26 weeks at once (one weekly run only needs its own week)
    dt = time.perf_counter() - t
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    p = pub.get(name, {})
    r = {"method": name, "family": fam, "normalisation": NORM.get(fam, ""), "public_first_valid_flag": p.get("public_first_valid_flag"),
         "public_lead_weeks": p.get("public_lead_weeks"), "public_lead_score": p.get("lead_score_1_13"),
         "avg_flags_per_week_weeks_1_13": p.get("avg_flags_per_week_1_13"), "flood_factor_weeks_1_13": p.get("flood_factor_1_13"),
         "avg_flags_per_week_weeks_14_26": p.get("avg_flags_per_week_14_26"),
         "evidence_valid_flags_1_13": f"{p.get('valid_flags_1_13')}/{(p.get('valid_flags_1_13') or 0) + (p.get('rejected_flags_1_13') or 0)}" if p else None,
         "detect_stage_runtime_s_26_weeks": round(dt, 3), "detect_stage_peak_python_mb": round(peak, 1)}
    if name in ho.index:
        h = ho.loc[name]
        r.update(heldout_lead_score=round(h["mean_lead_score"], 4), heldout_detection_rate=round(h["detection_rate"], 4),
                 heldout_median_delay_weeks=h["median_delay_from_onset"], heldout_flags_per_week=round(h["avg_flags_per_week"], 3),
                 heldout_flood_factor=round(h["mean_flood_factor"], 4),
                 synthetic_false_alerts_per_week=round(h["synthetic_false_alerts_per_week"], 3),
                 null_world_false_alerts_per_week=round(h["null_world_false_alerts_per_week"], 3),
                 synthetic_alert_precision=round(h["synthetic_alert_precision"], 3),
                 heldout_evidence_rejection_rate=round(h["evidence_rejection_rate"], 5))
    if name in hr.index:
        r["heldout_real_background_lead_score"] = round(hr.loc[name, "mean_lead_score"], 4)
    if name in e2e.index:
        e = e2e.loc[name]
        r.update(e2e_heldout_lead_score_official=round(e["lead_score_organiser"], 4), e2e_heldout_rejected_flags=int(e["rejected_organiser"]),
                 e2e_heldout_detection_rate=round(e["detection_rate"], 4))
    if "H_final" in name and cpu:
        r["whole_command_runtime_s_max"] = cpu.get("max_wall_s")
        r["whole_command_peak_ram_mb_max"] = max(max(x["peak_rss_mb_sampled"], x.get("peak_ram_mb_self_reported") or 0) for x in cpu["runs"])
    rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(RESULTS / "detector_experiment_results.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)
print(out[["method", "public_lead_weeks", "heldout_lead_score", "heldout_real_background_lead_score", "heldout_detection_rate",
           "null_world_false_alerts_per_week", "avg_flags_per_week_weeks_1_13", "e2e_heldout_lead_score_official",
           "detect_stage_runtime_s_26_weeks", "detect_stage_peak_python_mb"]].to_string(index=False))
