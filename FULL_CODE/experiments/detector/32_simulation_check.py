"""Held-out simulation numbers of H_final with the committed classifier, on six times more worlds than the first study.

    python FULL_CODE/experiments/detector/32_simulation_check.py [--previous-model old.joblib]
                                                              ->  FULL_CODE/docs/evidence/detector_simulation.json

Nothing is tuned here. With --previous-model the same seeds are scored for an earlier classifier, to check that a retrained
classifier did not make the detector worse. The public incident's cell is excluded.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from _common import DATA, FULL_CODE
from _simrun import aggregate, make_worlds, run

from emerging.config import FINAL_CONFIG
from emerging.cube import build_cube
from emerging.data import enrich, load_refs
from vos_classifier.pipeline import ClassifierPipeline

ap = argparse.ArgumentParser()
ap.add_argument("--previous-model")
a = ap.parse_args()
refs = load_refs(DATA)
fb = pd.read_csv(DATA / "feedback.csv", dtype={"store_id": str})
inc = pd.read_csv(DATA / "emerging_incidents_train.csv", dtype=str)


def measure(model, n_syn: int, n_real: int) -> dict:
    m = enrich(fb, ClassifierPipeline.load(model).classify(fb, DATA), refs)
    cube = build_cube(m, refs, int(m["week_index"].max()))
    avoid = {(cube.stores.index(inc.store_ids[0].upper()), cube.issues.index(inc.issue_type_id[0]))}
    worlds = make_worlds(cube, "heldout", n_syn, n_real, avoid=avoid)
    summ, per = run(worlds, [FINAL_CONFIG], log_every=0)
    real = summ["bg"].eq("real_full"), per["bg"].eq("real_full")
    g, r = aggregate(summ, per).iloc[0], aggregate(summ[real[0]], per[real[1]]).iloc[0]
    by_world = per.groupby("seed")["incident_score"].mean()
    out = {"worlds": len(worlds), "incidents": len(per), "lead_score": g.mean_lead_score, "lead_score_standard_error": by_world.std() / np.sqrt(len(by_world)),
           "detection_coverage": g.detection_rate, "false_alerts_per_week_without_incidents": g.null_world_false_alerts_per_week,
           "flags_per_week": g.avg_flags_per_week, "real_background_lead_score": r.mean_lead_score, "real_background_coverage": r.detection_rate,
           "coverage_by_store_format": per.groupby("store_format")["detected"].mean().round(4).to_dict()}
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


new = FULL_CODE / "trained_models" / "vos_tfidf_v1.joblib"
res = {"what": "Planted incidents in simulated weeks 14-26; seeds and background generator differ from the ones used for tuning",
       "current_classifier": {"first_240_worlds": measure(new, 10, 5), "all_1440_worlds": measure(new, 60, 30)}}
if a.previous_model:
    res["previous_classifier"] = {"first_240_worlds": measure(a.previous_model, 10, 5), "all_1440_worlds": measure(a.previous_model, 60, 30)}
(FULL_CODE / "docs" / "evidence" / "detector_simulation.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
print(json.dumps(res, indent=1))
