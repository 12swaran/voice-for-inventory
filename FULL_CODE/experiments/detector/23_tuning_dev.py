"""Stage 2 (DEVELOPMENT worlds only): threshold sweeps per promising family, so methods are compared at matched alert
volume (a Pareto front of lead score vs false alerts), then window / smoothing / selection-policy variants.

Usage: python 23_tuning_dev.py [stage]   stage = 2a (thresholds) | 2b (model settings) | 2c (selection policy)
Outputs: results/detector/tuning_<stage>.csv, tuning_<stage>_by_kind.csv
"""
from __future__ import annotations

import sys

import pandas as pd

from _common import DATA, RESULTS, WORK, master_and_cube
from _simrun import aggregate, by_kind, make_worlds, run

stage = sys.argv[1] if len(sys.argv) > 1 else "2a"
n_syn = int(sys.argv[2]) if len(sys.argv) > 2 else 10
n_real = int(sys.argv[3]) if len(sys.argv) > 3 else 5
refs, fb, pred, m, cube = master_and_cube()
inc = pd.read_csv(DATA / "emerging_incidents_train.csv", dtype=str)
avoid = {(cube.stores.index(inc.store_ids[0].upper()), cube.issues.index(inc.issue_type_id[0]))}

LAM = {"norm": "expected", "window": 8, "guard": 0, "prior_m": 100.0}
SEL = {"k": 3, "min_evidence": 2}


def cfg(name, **kw):
    return {"min_week": 4, "select": dict(SEL), **kw, "name": name}


cfgs = []
if stage == "2a":
    for L in (2.5, 3.0, 3.5, 4.0, 5.0, 6.0):
        for ch in (None, "both"):
            cfgs.append(cfg(f"ewma_a0.3_L{L}_ch{ch}", det="ewma", **LAM, chain=ch, alpha=0.3, L=L))
    for h in (2.0, 3.0, 4.0, 5.0, 6.0, 8.0):
        cfgs.append(cfg(f"cusum_rho3_h{h}", det="cusum", **LAM, chain="both", rho=3.0, h=h))
    for t in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0):
        cfgs.append(cfg(f"poisson_thr{t}", det="count", dist="poisson", **LAM, chain="both", thr=t))
    for r in (3.0, 4.0, 5.0, 6.0):
        cfgs.append(cfg(f"growth_x{r}", det="growth", **LAM, chain="both", ratio=r))
    for z in (3.0, 4.0, 5.0, 6.0):
        cfgs.append(cfg(f"baseline_rule_z{z}", det="baseline", window=8, zthr=z, min_count=3))
    for t in (1.0, 1.25, 1.5, 2.0):
        cfgs.append(cfg(f"hybrid_ewma+week_t{t}", det="hybrid", parts=[
            {"det": "ewma", **LAM, "chain": "both", "alpha": 0.3, "L": 3.0 * t, "min_week": 4},
            {"det": "count", "dist": "poisson", **LAM, "chain": "both", "thr": 3.0 * t, "min_week": 4}]))
        cfgs.append(cfg(f"hybrid_week+2wk+cusum_t{t}", det="hybrid", parts=[
            {"det": "count", "dist": "poisson", **LAM, "chain": "both", "thr": 3.0 * t, "min_week": 4},
            {"det": "multiweek", "span": 2, **LAM, "chain": "both", "thr": 4.0 * t, "min_week": 4},
            {"det": "cusum", **LAM, "chain": "both", "rho": 3.0, "h": 4.0 * t, "min_week": 4}]))
elif stage == "2b":
    # model settings at a MODERATE operating point (~1 false alert / week), where differences are not hidden by the cap
    E = {"det": "ewma", **LAM, "chain": "both", "alpha": 0.3, "L": 5.5}
    CU = {"det": "cusum", **LAM, "chain": "both", "rho": 3.0, "h": 6.0}
    for a_ in (0.2, 0.3, 0.4, 0.5):
        cfgs.append(cfg(f"ewma_a{a_}_L5.5", **{**E, "alpha": a_}))
    for win in (4, 6, 12):
        cfgs.append(cfg(f"ewma_L5.5_w{win}", **{**E, "window": win}))
    for pm in (30.0, 300.0):
        cfgs.append(cfg(f"ewma_L5.5_prior{pm}", **{**E, "prior_m": pm}))
    for norm in ("raw", "frate", "footfall", "smoothed"):
        cfgs.append(cfg(f"ewma_L5.5_norm_{norm}", **{**E, "norm": norm}))
    cfgs.append(cfg("ewma_L5.5_guard1", **{**E, "guard": 1}))
    for ch in (None, "chain", "region"):
        cfgs.append(cfg(f"ewma_L5.5_chain_{ch}", **{**E, "chain": ch}))
    cfgs.append(cfg("ewma_a0.3_L5.5", **E))
    for rho in (2.0, 3.0, 4.0):
        for h in (5.0, 6.0, 7.0):
            cfgs.append(cfg(f"cusum_rho{rho}_h{h}", **{**CU, "rho": rho, "h": h}))
    cfgs.append(cfg("cusum_rho3_h6_noreset", **{**CU, "reset": False}))
    for win in (4, 12):
        cfgs.append(cfg(f"cusum_rho3_h6_w{win}", **{**CU, "window": win}))
    cfgs.append(cfg("cusum_rho3_h6_guard1", **{**CU, "guard": 1}))
    cfgs.append(cfg("cusum_rho3_h6_chain_None", **{**CU, "chain": None}))
    for t in (1.6, 1.8, 2.0):
        cfgs.append(cfg(f"hybrid_ewma+cusum+week_t{t}", det="hybrid", parts=[
            {"det": "ewma", **LAM, "chain": "both", "alpha": 0.3, "L": 3.0 * t, "min_week": 4},
            {"det": "cusum", **LAM, "chain": "both", "rho": 3.0, "h": 3.5 * t, "min_week": 4},
            {"det": "count", "dist": "poisson", **LAM, "chain": "both", "thr": 3.0 * t, "min_week": 4}]))
        cfgs.append(cfg(f"hybrid_ewma+cusum_t{t}", det="hybrid", parts=[
            {"det": "ewma", **LAM, "chain": "both", "alpha": 0.3, "L": 3.0 * t, "min_week": 4},
            {"det": "cusum", **LAM, "chain": "both", "rho": 3.0, "h": 3.5 * t, "min_week": 4}]))
elif stage == "2c":
    def hyb(t, win=12, chain="both", week=True):
        L = {**LAM, "window": win, "chain": chain}
        parts = [{"det": "ewma", **L, "alpha": 0.3, "L": 3.0 * t, "min_week": 4},
                 {"det": "cusum", **L, "rho": 3.0, "h": 3.5 * t, "min_week": 4}]
        if week:
            parts.append({"det": "count", "dist": "poisson", **L, "thr": 3.0 * t, "min_week": 4})
        return {"det": "hybrid", "parts": parts}
    for t in (1.8, 2.0, 2.2, 2.5):
        cfgs.append(cfg(f"H_w12_t{t}_top3", **hyb(t)))
    cfgs.append(cfg("H_w8_t2.0_top3", **hyb(2.0, win=8)))
    cfgs.append(cfg("H_w12_t2.0_noweek_top3", **hyb(2.0, week=False)))
    for k in (1, 2):
        cfgs.append(cfg(f"H_w12_t2.0_top{k}", **hyb(2.0), select={**SEL, "k": k}))
    for sw in (2, 4, 8):
        cfgs.append(cfg(f"H_w12_t2.0_top3_suppress{sw}", **hyb(2.0), select={**SEL, "k": 3, "suppress_weeks": sw, "worsen": 2.0}))
    cfgs.append(cfg("H_w12_t2.0_rolling_max5", **hyb(2.0), select={**SEL, "k": 3, "budget": "rolling", "kmax": 5, "extra_thr": 1.5, "suppress_weeks": 4}))
    cfgs.append(cfg("H_w12_t1.6_rolling_max5", **hyb(1.6), select={**SEL, "k": 3, "budget": "rolling", "kmax": 5, "extra_thr": 1.6, "suppress_weeks": 4}))
else:
    raise SystemExit(stage)

worlds = make_worlds(cube, "dev", n_syn, n_real, avoid=avoid)
print(f"stage {stage}: {len(worlds)} dev worlds x {len(cfgs)} configs", flush=True)
summ, per = run(worlds, cfgs, log_every=60)
summ.to_pickle(WORK / f"sim_dev_{stage}_summary.pkl")
per.to_pickle(WORK / f"sim_dev_{stage}_incidents.pkl")
agg = aggregate(summ, per)
agg.to_csv(RESULTS / f"tuning_{stage}.csv", index=False)
by_kind(per).to_csv(RESULTS / f"tuning_{stage}_by_kind.csv")
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
cols = ["config", "mean_lead_score", "mean_incident_score", "incident_score_naive_fired", "detection_rate", "mean_lead_weeks_naive_fired",
        "mean_delay_from_onset", "avg_flags_per_week", "synthetic_false_alerts_per_week", "null_world_false_alerts_per_week",
        "synthetic_alert_precision", "evidence_rejection_rate"]
print(agg[cols].round(3).to_string(index=False))
