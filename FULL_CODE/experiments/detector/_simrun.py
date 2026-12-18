"""Simulation runner shared by the development, tuning and held-out experiments."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from emerging.registry import LamCache, run_config
from emerging.scoring import lead_score, match_flags
from emerging.simulate import (
    INCIDENT_KINDS,
    NULL_KINDS,
    build_world,
    real_background,
    synthetic_background,
)

ALL_KINDS = INCIDENT_KINDS + NULL_KINDS + ["mixed"]


def make_worlds(real_cube, split: str, n_syn: int, n_real: int, avoid=(), kinds=ALL_KINDS):
    """split 'dev' or 'heldout' -> disjoint seed ranges and different background generators.
    dev:     synthetic backgrounds (template = public weeks 1-13) + REAL public-half background (weeks 1-13)
    heldout: synthetic backgrounds with a different generator (store sizes jittered, stronger store effects,
             more overdispersion) + REAL full background (weeks 1-26, incidents in weeks 14-26), evaluated once."""
    worlds = []
    base_seed = 10_000 if split == "dev" else 90_000
    for k_i, kind in enumerate(kinds):
        for j in range(n_syn):
            seed = base_seed + 1000 * k_i + j
            rng = np.random.default_rng(seed + 7)
            if split == "dev":
                bg = synthetic_background(real_cube, rng)
            else:
                bg = synthetic_background(real_cube, rng, phi=0.25, store_effect_sd=0.7, volume_jitter=0.3)
            w = build_world(bg, kind, seed, onset_range=(13, 21))
            worlds.append({"world": w, "kind": kind, "bg": "synthetic", "scored": (13, 25), "seed": seed})
        for j in range(n_real):
            seed = base_seed + 500 + 1000 * k_i + j
            if split == "dev":
                bg = real_background(real_cube, (0, 13))
                w = build_world(bg, kind, seed, onset_range=(4, 8), avoid=avoid)
                worlds.append({"world": w, "kind": kind, "bg": "real_public_half", "scored": (4, 12), "seed": seed})
            else:
                bg = real_background(real_cube, (0, real_cube.W))
                w = build_world(bg, kind, seed, onset_range=(13, 21), avoid=avoid)
                worlds.append({"world": w, "kind": kind, "bg": "real_full", "scored": (13, 25), "seed": seed})
    return worlds


def evaluate_world(wd: dict, cfgs: list[dict]) -> tuple[list[dict], list[dict]]:
    w = wd["world"]
    cube = w.cube
    cache = LamCache(cube)
    summary, per_inc = [], []
    for cfg in cfgs:
        t = time.perf_counter()
        sel, _ = run_config(cube, cfg, cache)
        rt = time.perf_counter() - t
        lo, hi = wd["scored"]
        sel = sel[(sel["w"] >= lo) & (sel["w"] <= hi)].reset_index(drop=True)
        valid = (w.Cvalid[sel["s"].to_numpy(), sel["i"].to_numpy(), sel["w"].to_numpy()] >= 2) if len(sel) else np.zeros(0, bool)
        ls = lead_score(sel, valid, w.incidents, wd["scored"])
        matched = match_flags(sel, w.incidents)
        nuis = np.array([w.is_nuisance_flag(r.s, r.i, r.w) is not None for r in sel.itertuples()], bool) if len(sel) else np.zeros(0, bool)
        unmatched = ~matched
        summary.append({"config": cfg["name"], "kind": wd["kind"], "bg": wd["bg"], "seed": wd["seed"],
                        "lead_score": ls["lead_score"], "lead_raw": ls["lead_raw"], "flood": ls["flood"],
                        "avg_flags_per_week": ls["avg_flags_per_week"], "n_flags": len(sel), "n_matched": int(matched.sum()),
                        "n_unmatched": int(unmatched.sum()), "n_nuisance_flags": int(nuis.sum()),
                        "n_invalid_evidence": int((~valid).sum()), "n_incidents": len(w.incidents), "runtime_s": rt})
        for k, r in enumerate(ls["incidents"]):
            inc = w.incidents[k]
            r.update({"config": cfg["name"], "kind": wd["kind"], "bg": wd["bg"], "seed": wd["seed"],
                      "store_format": cube.formats[inc.stores[0]], "bg_rate": float(cube.C[inc.stores[0], inc.issue, max(0, inc.onset - 8):inc.onset].mean())})
            per_inc.append(r)
    return summary, per_inc


def run(worlds, cfgs, log_every=25):
    S, P = [], []
    t0 = time.perf_counter()
    for n, wd in enumerate(worlds):
        s, p = evaluate_world(wd, cfgs)
        S += s
        P += p
        if log_every and (n + 1) % log_every == 0:
            print(f"  {n + 1}/{len(worlds)} worlds, {time.perf_counter() - t0:.0f}s", flush=True)
    return pd.DataFrame(S), pd.DataFrame(P)


def aggregate(summary: pd.DataFrame, per_inc: pd.DataFrame) -> pd.DataFrame:
    """One row per config: detection quality on incident worlds, false alerts on synthetic worlds."""
    inc_worlds = summary[~summary["kind"].isin(["fluctuation", "seasonal", "volume_change", "duplicates"])]
    syn = summary[summary["bg"] == "synthetic"]
    null_syn = syn[syn["kind"].isin(["fluctuation", "seasonal", "volume_change", "duplicates"])]
    rows = []
    for cfg, g in per_inc.groupby("config", sort=False):
        det = g["detected"].mean()
        fired = g[g["naive_fired"]]
        iw = inc_worlds[inc_worlds["config"] == cfg]
        sy = syn[syn["config"] == cfg]
        ns = null_syn[null_syn["config"] == cfg]
        n_weeks_syn = 13
        rows.append({
            "config": cfg,
            "mean_lead_score": iw["lead_score"].mean(),
            "mean_incident_score": g["incident_score"].mean(),
            "incident_score_naive_fired": fired["incident_score"].mean(),
            "detection_rate": det,
            "mean_lead_weeks_naive_fired": fired["lead"].mean(),
            "median_delay_from_onset": g.loc[g["detected"], "delay_from_onset"].median(),
            "mean_delay_from_onset": g.loc[g["detected"], "delay_from_onset"].mean(),
            "missed_rate": 1 - det,
            "avg_flags_per_week": summary.loc[summary["config"] == cfg, "avg_flags_per_week"].mean(),
            "mean_flood_factor": summary.loc[summary["config"] == cfg, "flood"].mean(),
            "synthetic_false_alerts_per_week": (sy["n_unmatched"].sum() / (len(sy) * n_weeks_syn)) if len(sy) else np.nan,
            "synthetic_alert_precision": (sy["n_matched"].sum() / max(sy["n_flags"].sum(), 1)) if len(sy) else np.nan,
            "null_world_false_alerts_per_week": (ns["n_flags"].sum() / (len(ns) * n_weeks_syn)) if len(ns) else np.nan,
            "nuisance_flags_per_null_world": (ns["n_nuisance_flags"].sum() / len(ns)) if len(ns) else np.nan,
            "evidence_rejection_rate": summary.loc[summary["config"] == cfg, "n_invalid_evidence"].sum()
                                       / max(summary.loc[summary["config"] == cfg, "n_flags"].sum(), 1),
            "runtime_ms_per_world": 1000 * summary.loc[summary["config"] == cfg, "runtime_s"].mean(),
        })
    return pd.DataFrame(rows)


def by_kind(per_inc: pd.DataFrame, value="incident_score") -> pd.DataFrame:
    return per_inc.pivot_table(index="config", columns="kind", values=value, aggfunc="mean", sort=False)
