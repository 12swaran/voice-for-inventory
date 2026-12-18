"""Phase-0 feature 5: should a problem reported through several channels get a higher score?

    python FULL_CODE/experiments/detector/31_channel_boost.py     ->  FULL_CODE/docs/evidence/channel_boost.json + .csv

The plan's rule multiplies the score by 2.5 when a staff note backs up a customer complaint and by 1.6 when two customer
channels agree. Every variant is chosen on DEVELOPMENT worlds only; the best one is then scored once on HELD-OUT worlds.
The public incident's cell is excluded from all worlds and its result is never read here.

Channels in the worlds: real background records keep their real channels. Synthetic and injected records draw a channel
from the real channel mix, independently. Duplicate bursts (one person sending the same report again) use a single channel.
Adoption rule, fixed before the runs: held-out lead score AND coverage improve on H_final, false alerts stay at or below
2 a week, and the limit of 3 flags a week holds.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd

from _common import DATA, FULL_CODE, master_and_cube
from _simrun import aggregate, make_worlds, run
from emerging.config import FINAL_CONFIG
from emerging.cube import STAFF_CHANNEL
from emerging.simulate import real_background

OUT = FULL_CODE / "docs" / "evidence"
refs, fb, pred, m, cube = master_and_cube()
inc = pd.read_csv(DATA / "emerging_incidents_train.csv", dtype=str)
avoid = {(cube.stores.index(inc.store_ids[0].upper()), cube.issues.index(inc.issue_type_id[0]))}
op = m[m["is_operational"] & m["evidence_ok"]]
mix = op["channel"].value_counts(normalize=True)
channels = [STAFF_CHANNEL] + [c for c in mix.index if c != STAFF_CHANNEL]
p = mix[channels].to_numpy()

real = np.zeros((len(channels), *cube.C.shape))          # real channel counts per cell
s_of, i_of, c_of = ({v: k for k, v in enumerate(x)} for x in (cube.stores, cube.issues, channels))
np.add.at(real, (op["channel"].map(c_of).to_numpy(), op["store_id_resolved"].str.upper().map(s_of).to_numpy(),
                 op["issue_type_id"].map(i_of).to_numpy(), op["week_index"].to_numpy() - 1), 1)
assert (real.sum(0) == cube.C).all()


def add_channels(wd: dict) -> None:
    w, rng = wd["world"], np.random.default_rng(wd["seed"] + 77)
    c = w.cube
    known = real[..., :c.W] if wd["bg"].startswith("real") else np.zeros((len(channels), *c.C.shape))
    extra = (c.C - known.sum(0)).astype(int)
    assert (extra >= 0).all()
    k = known.copy()
    single = {(s, n["issue"], x) for n in w.nuisance if n["kind"] == "duplicates" for s in n["stores"] for x in range(n["w0"], n["w1"] + 1)}
    for s, i, x in zip(*np.nonzero(extra)):
        n = extra[s, i, x]
        if (s, i, x) in single:
            k[rng.choice(len(channels), p=p), s, i, x] += n
        else:
            k[:, s, i, x] += rng.multinomial(n, p)
    c.STAFF, c.CUST = k[0], (k[1:] > 0).sum(0).astype(float)


def config(name: str, staff: float | None, cust: float | None, t: float = 1.0) -> dict:
    cfg = copy.deepcopy(FINAL_CONFIG)
    cfg["name"] = name
    if staff:
        cfg["corroboration"] = {"staff_and_customer": staff, "two_customer_channels": cust}
    for part in cfg["parts"]:
        key = {"ewma": "L", "cusum": "h", "count": "thr"}[part["det"]]
        part[key] *= t
    return cfg


H = config("H_final (no boost)", None, None)
CANDIDATES = [config(f"boost staff x{a} / customers x{b}, thresholds x{t}", a, b, t) for a, b in ((2.5, 1.6), (1.6, 1.3), (1.25, 1.15)) for t in (1.0, 1.25, 1.5, 2.0)]
# same extra sensitivity without using channels, to tell the boost apart from simply lowering the thresholds
CONTROLS = [config(f"no boost, thresholds x{t}", None, None, t) for t in (0.8, 0.9)]
KEEP = ["config", "mean_lead_score", "detection_rate", "synthetic_false_alerts_per_week", "null_world_false_alerts_per_week", "avg_flags_per_week"]


def score(split: str, n_syn: int, n_real: int, cfgs: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    worlds = make_worlds(cube, split, n_syn, n_real, avoid=avoid)
    for wd in worlds:
        add_channels(wd)
    summ, per = run(worlds, cfgs, log_every=0)
    r = summ["bg"].str.startswith("real")
    return aggregate(summ, per)[KEEP], aggregate(summ[r], per[per["bg"].str.startswith("real")])[KEEP[:3] + ["avg_flags_per_week"]], len(worlds)


dev, dev_real, n_dev = score("dev", 10, 5, [H, *CANDIDATES, *CONTROLS])
names = {c["name"] for c in CANDIDATES}
base = dev.iloc[0]
ok = dev[dev["config"].isin(names) & (dev["null_world_false_alerts_per_week"] <= max(2.0, base["null_world_false_alerts_per_week"]))]
best_name = ok.sort_values("mean_lead_score", ascending=False)["config"].iloc[0]
best = next(c for c in CANDIDATES if c["name"] == best_name)
held, held_real, n_held = score("heldout", 10, 5, [H, best, *CONTROLS])
b, h = held[held["config"] == best_name].iloc[0], held.iloc[0]
br, hr = held_real[held_real["config"] == best_name].iloc[0], held_real.iloc[0]
checks = {"held-out lead score improves": b["mean_lead_score"] > h["mean_lead_score"], "held-out coverage improves": b["detection_rate"] > h["detection_rate"],
          "real-background lead score improves": br["mean_lead_score"] > hr["mean_lead_score"],
          "false alerts on incident-free worlds <= 2 a week": b["null_world_false_alerts_per_week"] <= 2.0,
          "never more than 3 flags a week": best["select"]["k"] <= 3}
adopted = all(bool(v) for v in checks.values())
table = pd.concat([d.assign(split=s) for s, d in (("development", dev), ("development, real background only", dev_real), ("held-out", held), ("held-out, real background only", held_real))])
table = table[["split", *KEEP]]
table.round(4).to_csv(OUT / "channel_boost.csv", index=False)
(OUT / "channel_boost.json").write_text(json.dumps({
    "worlds": {"development": n_dev, "held-out": n_held}, "channel_mix": {c: round(float(x), 4) for c, x in zip(channels, p)},
    "chosen_on_development": best_name, "held_out": {"H_final": h[KEEP[1:]].astype(float).round(4).to_dict(), "boost": b[KEEP[1:]].astype(float).round(4).to_dict()},
    "held_out_real_background": {"H_final": hr.iloc[1:].astype(float).round(4).to_dict(), "boost": br.iloc[1:].astype(float).round(4).to_dict()},
    "checks": {k: bool(v) for k, v in checks.items()}, "decision": "adopted" if adopted else "not adopted; the option stays off",
    "limit": "Channels of simulated incidents are drawn independently from the real channel mix. Real incidents may spread across channels differently."}, indent=2) + "\n", encoding="utf-8")
pd.set_option("display.width", 220)
print(table.round(3).to_string(index=False))
print(json.dumps(checks, default=bool, indent=1), "ADOPTED" if adopted else "NOT ADOPTED")
