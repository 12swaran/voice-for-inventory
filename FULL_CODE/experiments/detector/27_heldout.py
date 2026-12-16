"""Phase 11: HELD-OUT evaluation of the frozen finalists (run once, after _finalists.py was frozen).

Held-out worlds use different seeds AND a different synthetic generator (store sizes jittered, stronger store effects,
more overdispersion) plus the REAL full 26-week background with incidents planted in weeks 14-26.
Also re-scores every finalist on the real data with the official evaluate.py (public incident, weeks 1-13).

Outputs: results/detector/heldout_simulation_results.csv, heldout_simulation_incidents.csv, heldout_by_kind.csv,
         final_public_results.json
"""
from __future__ import annotations

import importlib.util
import json
import time

import pandas as pd

from _common import DATA, PACK, RESULTS, WORK, dump, master_and_cube
from _finalists import FINALISTS
from _simrun import aggregate, by_kind, make_worlds, run
from emerging.cube import build_cube
from emerging.registry import LamCache, run_config
from emerging.select import cite_evidence

refs, fb, pred, m, cube = master_and_cube()
inc = pd.read_csv(DATA / "emerging_incidents_train.csv", dtype=str)
avoid = {(cube.stores.index(inc.store_ids[0].upper()), cube.issues.index(inc.issue_type_id[0]))}
sim_cfgs = [c for c in FINALISTS if c.get("count_mode", "all") == "all"]

worlds = make_worlds(cube, "heldout", 10, 5, avoid=avoid)
print(f"held-out: {len(worlds)} worlds x {len(sim_cfgs)} frozen configs", flush=True)
summ, per = run(worlds, sim_cfgs, log_every=60)
summ.to_pickle(WORK / "sim_heldout_summary.pkl")
per.to_pickle(WORK / "sim_heldout_incidents.pkl")
agg = aggregate(summ, per)
agg.to_csv(RESULTS / "heldout_simulation_results.csv", index=False)
per.to_csv(RESULTS / "heldout_simulation_incidents.csv", index=False)
by_kind(per).to_csv(RESULTS / "heldout_by_kind.csv")
by_kind(per[per["detected"]], "delay_from_onset").to_csv(RESULTS / "heldout_delay_by_kind.csv")
# real-background held-out only (incidents planted into the real weeks 14-26 stream)
real = per[per["bg"] == "real_full"]
real_s = summ[summ["bg"] == "real_full"]
agg_real = aggregate(real_s, real)
agg_real.to_csv(RESULTS / "heldout_real_background_results.csv", index=False)

# ---------------------------------------------------------------- finalists on the real data, official scorer
spec = importlib.util.spec_from_file_location("official_evaluate", PACK / "evaluate.py")
EV = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EV)
truth = EV.load_truth(DATA / "feedback_labels_train.csv")
evidence = EV.Evidence(DATA / "feedback.csv", DATA / "store_master.csv")
ours = pred[["feedback_id", "issue_type_id", "severity", "actionable"]].copy()
ours["actionable"] = ours["actionable"].astype(int)
rows = []
cubes = {"all": cube}
for cfg in FINALISTS:
    mode = cfg.get("count_mode", "all")
    if mode not in cubes:
        cubes[mode] = build_cube(m, refs, cube.W, count_mode=mode)
    cb = cubes[mode]
    t = time.perf_counter()
    sel, _ = run_config(cb, cfg, LamCache(cb))
    flags = cite_evidence(cb, sel)
    rt = time.perf_counter() - t
    tmp = WORK / "public_flags" / f"final_{cfg['name']}.csv"
    flags.to_csv(tmp, index=False)
    r = EV.score(ours, truth, EV.load_flags(tmp), inc, evidence)
    p = r["incidents"][0]
    rows.append({"method": cfg["name"], "public_first_valid_flag": p["your_first_matching_flag"], "public_lead_weeks": p["lead_weeks"],
                 "public_incident_score": p["incident_score"], "lead_score_1_13": r["lead_score"], "avg_flags_per_week_1_13": r["avg_flags_per_week"],
                 "flood_factor_1_13": r["flood_factor"], "valid_flags_1_13": r["n_flags_valid"], "rejected_flags_1_13": r["n_flags_rejected"],
                 "avg_flags_per_week_14_26": round(int((sel["w"] >= 13).sum()) / 13, 3), "primary_score_train": r["primary_score"],
                 "classification_score_train": r["classification_score"], "detect_runtime_s": round(rt, 3)})
dump({"rows": rows}, "final_public_results.json")
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
print(pd.DataFrame(rows).to_string(index=False))
cols = ["config", "mean_lead_score", "mean_incident_score", "incident_score_naive_fired", "detection_rate", "mean_lead_weeks_naive_fired",
        "mean_delay_from_onset", "avg_flags_per_week", "synthetic_false_alerts_per_week", "null_world_false_alerts_per_week",
        "nuisance_flags_per_null_world", "synthetic_alert_precision", "evidence_rejection_rate", "runtime_ms_per_world"]
print(agg[cols].round(3).to_string(index=False))
print("REAL-background held-out:")
print(agg_real[["config", "mean_lead_score", "mean_incident_score", "detection_rate", "mean_lead_weeks_naive_fired", "avg_flags_per_week"]].round(3).to_string(index=False))
print(by_kind(per).round(2).to_string())
