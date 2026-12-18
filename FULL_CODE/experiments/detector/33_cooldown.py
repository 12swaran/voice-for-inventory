"""Repeat rule: the plan's 3 weeks against the configured 4 weeks, on DEVELOPMENT worlds only.

    python FULL_CODE/experiments/detector/33_cooldown.py     ->  FULL_CODE/docs/evidence/cooldown.csv
"""
from __future__ import annotations

import copy

import pandas as pd

from _common import DATA, FULL_CODE, master_and_cube
from _simrun import aggregate, make_worlds, run
from emerging.config import FINAL_CONFIG

refs, fb, pred, m, cube = master_and_cube()
inc = pd.read_csv(DATA / "emerging_incidents_train.csv", dtype=str)
avoid = {(cube.stores.index(inc.store_ids[0].upper()), cube.issues.index(inc.issue_type_id[0]))}
cfgs = []
for weeks in (4, 3):
    c = copy.deepcopy(FINAL_CONFIG)
    c["name"], c["select"]["suppress_weeks"] = f"do not repeat for {weeks} weeks", weeks
    cfgs.append(c)
t = aggregate(*run(make_worlds(cube, "dev", 20, 10, avoid=avoid), cfgs, log_every=0))
cols = ["config", "mean_lead_score", "detection_rate", "null_world_false_alerts_per_week", "avg_flags_per_week"]
t[cols].round(4).to_csv(FULL_CODE / "docs" / "evidence" / "cooldown.csv", index=False)
print(t[cols].round(4).to_string(index=False))
