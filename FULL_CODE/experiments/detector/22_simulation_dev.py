"""Stage 1 on DEVELOPMENT simulations: compare every method family with one sensible setting.

Outputs: results/detector/synthetic_evaluation_results_stage1.csv (one row per config),
         synthetic_stage1_by_kind.csv (mean incident score per scenario kind), work/detector/sim_dev_stage1_*.pkl
"""
from __future__ import annotations

import sys

import pandas as pd

from _common import DATA, RESULTS, WORK, master_and_cube
from _configs import STAGE1
from _simrun import aggregate, by_kind, make_worlds, run

n_syn = int(sys.argv[1]) if len(sys.argv) > 1 else 8
n_real = int(sys.argv[2]) if len(sys.argv) > 2 else 4
refs, fb, pred, m, cube = master_and_cube()
inc = pd.read_csv(DATA / "emerging_incidents_train.csv", dtype=str)
avoid = {(cube.stores.index(inc.store_ids[0].upper()), cube.issues.index(inc.issue_type_id[0]))}   # the known public incident

cfgs = [c for c in STAGE1 if c.get("cube", "all") == "all"]
worlds = make_worlds(cube, "dev", n_syn, n_real, avoid=avoid)
print(f"{len(worlds)} dev worlds x {len(cfgs)} configs")
summ, per = run(worlds, cfgs)
summ.to_pickle(WORK / "sim_dev_stage1_summary.pkl")
per.to_pickle(WORK / "sim_dev_stage1_incidents.pkl")
agg = aggregate(summ, per).sort_values("mean_incident_score", ascending=False)
agg.to_csv(RESULTS / "synthetic_evaluation_results_stage1.csv", index=False)
bk = by_kind(per)
bk.to_csv(RESULTS / "synthetic_stage1_by_kind.csv")
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
print(agg.round(3).to_string(index=False))
print(bk.round(2).to_string())
