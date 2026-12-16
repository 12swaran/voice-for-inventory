"""Phase 10 end-to-end simulations: synthetic incidents made of REAL labelled feedback texts with new ids, real dates,
real stores (store_id or locality named in the text), classified by the real classifier, detected by the real engine
code and scored by the UNMODIFIED official evaluate.py (lead score + evidence rule, organiser view = true incident types).

Usage: python 25_e2e_simulation.py --split dev|heldout --worlds N
  dev:     incidents in weeks 5-13 (public half), scored weeks 1-13
  heldout: incidents in weeks 14-26, scored weeks 14-26 (run ONCE, after the configuration was frozen)
Outputs: results/detector/e2e_<split>_results.csv, e2e_<split>_incidents.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import random
import string
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from _common import DATA, PACK, RESULTS, WORK, classify_cached
from _finalists import FINALISTS
from emerging.cube import build_cube
from emerging.data import enrich, load_refs
from emerging.engine import load_classifier
from emerging.registry import run_config
from emerging.scoring import naive_week
from emerging.select import cite_evidence

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--worlds", type=int, default=6)
a = ap.parse_args()

spec = importlib.util.spec_from_file_location("official_evaluate", PACK / "evaluate.py")
EV = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EV)

refs = load_refs(DATA)
fb, pred = classify_cached(DATA)
lab = pd.read_csv(DATA / "feedback_labels_train.csv")
sm = refs["store_master"]
pipe, _ = load_classifier(DATA)
locs = [l.lower() for l in sm["locality"]]
src = fb.merge(lab, on="feedback_id")
src = src[~src["text"].str.lower().apply(lambda t: any(l in t for l in locs))]
start = refs["calendar"]["week_start"].min()
truth = EV.load_truth(DATA / "feedback_labels_train.csv")

TYPES = ["IT10", "IT17", "IT06", "IT18", "IT16", "IT08", "IT09", "IT11", "IT14", "IT15", "IT01", "IT04", "IT30", "IT19", "IT07"]
base_seed = 4_000 if a.split == "dev" else 8_000
onsets = (4, 8) if a.split == "dev" else (13, 20)
scored = (0, 12) if a.split == "dev" else (13, 25)
bg_pred = pred.copy()
chain_pred = (pd.to_datetime(fb["created_at"]).dt.normalize() - start).dt.days // 7


def rid(r, n=8):
    return "FB-" + "".join(r.choice(string.ascii_uppercase + string.digits) for _ in range(n))


def ramp(rng):
    L = int(rng.integers(1, 5))
    a0, g = rng.uniform(0.8, 2.0), rng.uniform(1.4, 2.2)
    peak = rng.uniform(12, 30)
    return [a0 * g ** k for k in range(L)] + [peak] + [x * peak for x in (0.45, 0.22, 0.12)]


res_rows, inc_rows = [], []
for wi in range(a.worlds):
    seed = base_seed + wi
    rng = np.random.default_rng(seed)
    pr = random.Random(seed)
    used, new_rows, incidents = set(), [], []
    for k in range(3):
        while True:
            store = sm.iloc[int(rng.integers(0, len(sm)))]
            it = TYPES[int(rng.integers(0, len(TYPES)))]
            if (store.store_id, it) not in used:
                break
        used.add((store.store_id, it))
        on = int(rng.integers(onsets[0], onsets[1] + 1))
        pat = ramp(rng)
        pool = src[src["issue_type_id"] == it]
        weekly, last = [], on
        for j, mu in enumerate(pat):
            n = max(int(rng.poisson(mu)), 1 if j == 0 else 0)
            weekly.append(n)
            if n:
                last = on + j
            for _ in range(n):
                row = pool.iloc[int(rng.integers(0, len(pool)))]
                day = start + pd.Timedelta(weeks=on + j, days=int(rng.integers(0, 7)), hours=int(rng.integers(7, 22)), minutes=int(rng.integers(0, 60)))
                u = rng.random()
                text, sid = row["text"], np.nan
                if u < 0.70:
                    sid = store.store_id
                elif u < 0.88:
                    text = f"{text} ({store.locality} store)" if rng.random() < 0.5 else f"{store.locality} - {text}"
                new_rows.append({"feedback_id": rid(pr), "channel": row["channel"], "created_at": day.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "store_id": sid, "rating": row["rating"], "text": text, "_true": it})
        incidents.append({"store": store.store_id, "issue": it, "onset": on, "last": min(last, 25), "weekly_true": weekly})
    inj = pd.DataFrame(new_rows)
    inj = inj[pd.to_datetime(inj["created_at"]) < start + pd.Timedelta(weeks=26)]
    p_inj = pipe.classify(inj.drop(columns="_true"), DATA)
    fb2 = pd.concat([fb, inj.drop(columns="_true")], ignore_index=True)
    pred2 = pd.concat([bg_pred, p_inj], ignore_index=True)
    true_type = dict(zip(pred2["feedback_id"], pred2["issue_type_id"]))   # background: predicted type as proxy for truth
    true_type.update(dict(zip(inj["feedback_id"], inj["_true"])))
    # naive rule on the TRUE chain-wide weekly count (background proxy + every injected record)
    wk_all = np.concatenate([chain_pred.to_numpy(), ((pd.to_datetime(inj["created_at"]).dt.normalize() - start).dt.days // 7).to_numpy()])
    types_all = np.concatenate([pred["issue_type_id"].to_numpy(), inj["_true"].to_numpy()])
    key = []
    for n_, inc in enumerate(incidents):
        series = np.bincount(wk_all[types_all == inc["issue"]], minlength=26)[:26].astype(float)
        nv = naive_week(series, inc["onset"])
        inc["naive"] = nv
        wk = lambda w: (start + pd.Timedelta(weeks=w)).strftime("%Y-%m-%d")  # noqa: E731
        key.append({"incident_id": f"SIM-{seed}-{n_}", "store_ids": inc["store"], "store_first_week_starts": wk(inc["onset"]),
                    "issue_type_id": inc["issue"], "onset_week_start": wk(inc["onset"]),
                    "naive_detect_week_start": wk(nv if nv is not None else min(inc["last"] + 1, 25)), "last_week_start": wk(inc["last"])})
    key = pd.DataFrame(key)
    m2 = enrich(fb2, pred2, refs)
    cube = build_cube(m2, refs, 26)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fb2.to_csv(td / "feedback.csv", index=False)
        ev = EV.Evidence(td / "feedback.csv", DATA / "store_master.csv")
        preds_sub = pred2[["feedback_id", "issue_type_id", "severity", "actionable"]].copy()
        preds_sub["actionable"] = preds_sub["actionable"].astype(int)
        for cfg in FINALISTS:
            cb = cube if cfg.get("count_mode", "all") == "all" else build_cube(m2, refs, 26, cfg["count_mode"])
            sel, _ = run_config(cb, cfg)
            flags = cite_evidence(cb, sel)
            flags.to_csv(td / "flags.csv", index=False)
            fl = EV.load_flags(td / "flags.csv")
            r_local = EV.score(preds_sub, truth, fl, key, ev)
            r_org = EV.score(preds_sub, truth, fl, key, ev, evidence_types=true_type)
            res_rows.append({"world": seed, "config": cfg["name"], "lead_score_local": r_local["lead_score"], "lead_score_organiser": r_org["lead_score"],
                             "lead_raw_organiser": r_org["lead_score_raw"], "avg_flags_per_week": r_org["avg_flags_per_week"],
                             "flood": r_org["flood_factor"], "n_flags": r_org["n_flags"], "rejected_local": r_local["n_flags_rejected"],
                             "rejected_organiser": r_org["n_flags_rejected"], "flag_precision": r_org["flag_precision"]})
            for p_, inc in zip(r_org["incidents"], incidents):
                inc_rows.append({"world": seed, "config": cfg["name"], **{k: inc[k] for k in ("store", "issue", "onset", "naive")},
                                 "weekly_true": inc["weekly_true"], "first_flag": p_["your_first_matching_flag"], "lead": p_["lead_weeks"],
                                 "incident_score": p_["incident_score"]})
    print(f"world {wi + 1}/{a.worlds} done", flush=True)

R = pd.DataFrame(res_rows)
P = pd.DataFrame(inc_rows)
R.to_csv(RESULTS / f"e2e_{a.split}_results.csv", index=False)
P.to_csv(RESULTS / f"e2e_{a.split}_incidents.csv", index=False)
summ = R.groupby("config", sort=False).agg(lead_score_organiser=("lead_score_organiser", "mean"), lead_score_local=("lead_score_local", "mean"),
                                           avg_flags_per_week=("avg_flags_per_week", "mean"), rejected_organiser=("rejected_organiser", "sum"),
                                           n_flags=("n_flags", "sum"), flag_precision=("flag_precision", "mean"))
summ["detection_rate"] = P.groupby("config", sort=False)["lead"].apply(lambda x: (x > -2).mean())
summ["mean_lead_weeks"] = P.groupby("config", sort=False)["lead"].mean()
summ.to_csv(RESULTS / f"e2e_{a.split}_summary.csv")
pd.set_option("display.width", 250)
print(summ.round(3).to_string())
