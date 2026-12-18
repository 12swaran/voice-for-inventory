"""Run any detector configuration (a plain dict) on a cube. Used by the experiments and by the final engine.

Config keys
  det       'baseline' | 'growth' | 'zscore' | 'ewma' | 'cusum' | 'count' | 'multiweek' | 'hybrid'
  norm, window, guard, prior_m, prior_weeks   -> expected-count model (detectors.expected_counts)
  chain     None | 'chain' | 'region' | 'both'  -> multiply expectation by the leave-one-store-out chain/region factor
  select    dict of select.SelectParams fields
  hybrid:   parts = [config, ...]; score = max over parts of (part score / part threshold); alarm = score >= 1
"""
from __future__ import annotations

import numpy as np

from . import detectors as D
from .cube import Cube
from .select import SelectParams, select_flags

THRESH_KEY = {"growth": "ratio", "zscore": "zthr", "ewma": "L", "cusum": "h", "count": "thr", "multiweek": "thr", "baseline": "zthr"}


class LamCache:
    def __init__(self, cube: Cube, C=None, V=None):
        self.cube, self.C, self.V = cube, (cube.C if C is None else C), (cube.V if V is None else V)
        self.store = {}

    def get(self, norm="expected", window=8, guard=0, prior_m=100.0, prior_weeks=4.0, chain=None, chain_a=5.0):
        key = (norm, window, guard, prior_m, prior_weeks, chain, chain_a)
        if key not in self.store:
            base_key = (norm, window, guard, prior_m, prior_weeks, None, chain_a)
            if base_key not in self.store:
                self.store[base_key] = D.expected_counts(self.cube, self.C, self.V, norm=norm, window=window, guard=guard,
                                                         prior_m=prior_m, prior_weeks=prior_weeks)
            lam, ok = self.store[base_key]
            if chain:
                f = np.ones_like(lam)
                if chain in ("chain", "both"):
                    f = np.maximum(f, D.chain_factor(self.cube, lam, self.C, "chain", a=chain_a))
                if chain in ("region", "both"):
                    f = np.maximum(f, D.chain_factor(self.cube, lam, self.C, "region", a=chain_a))
                lam = lam * f
            self.store[key] = (lam, ok)
        return self.store[key]


def _lam_args(cfg):
    return {k: cfg[k] for k in ("norm", "window", "guard", "prior_m", "prior_weeks", "chain", "chain_a") if k in cfg}


def score_config(cube: Cube, cfg: dict, cache: LamCache | None = None, C=None, V=None):
    C = cube.C if C is None else C
    V = cube.V if V is None else V
    cache = cache or LamCache(cube, C, V)
    det = cfg["det"]
    mc = cfg.get("min_count", 2)
    mw = cfg.get("min_week", 1)
    if det == "baseline":
        return D.det_baseline(cube, C, window=cfg.get("window", 8), zthr=cfg.get("zthr", 3.0), min_count=cfg.get("min_count", 3),
                              min_week=cfg.get("min_week", 4))
    if det == "zscore":
        return D.det_zscore(cube, C, V, norm=cfg.get("norm", "frate"), window=cfg.get("window", 8), guard=cfg.get("guard", 0),
                            zthr=cfg.get("zthr", 2.5), floor=cfg.get("floor", "poisson"), min_count=mc, min_week=mw)
    if det == "hybrid":
        score = np.zeros(C.shape)
        for part in cfg["parts"]:
            s, a = score_config(cube, part, cache, C, V)
            thr = part[THRESH_KEY[part["det"]]]
            score = np.maximum(score, np.where(C >= part.get("min_count", 2), s / thr, 0.0))
        if cfg.get("corroboration"):
            score = score * corroboration_factor(cube, cfg["corroboration"])
        return score, (score >= 1.0) & (C >= mc)
    lam, ok = cache.get(**_lam_args(cfg))
    if det == "growth":
        return D.det_growth(cube, lam, ok, C, ratio=cfg.get("ratio", 2.0), k0=cfg.get("k0", 1.0), min_count=mc, min_week=mw)
    if det == "ewma":
        return D.det_ewma(cube, lam, ok, C, alpha=cfg.get("alpha", 0.3), L=cfg.get("L", 3.0), min_count=mc, min_week=mw)
    if det == "cusum":
        return D.det_cusum(cube, lam, ok, C, rho=cfg.get("rho", 2.0), h=cfg.get("h", 3.0), reset=cfg.get("reset", True),
                           min_count=mc, min_week=mw)
    if det == "count":
        return D.det_count(cube, lam, ok, C, dist=cfg.get("dist", "poisson"), phi=cfg.get("phi", 0.15), thr=cfg.get("thr", 3.0),
                           min_count=mc, min_week=mw, V=V, window=cfg.get("window", 8), guard=cfg.get("guard", 0),
                           prior_m=cfg.get("prior_m", 100.0))
    if det == "multiweek":
        span = cfg.get("span", 2)
        lam_g, ok_g = cache.get(**{**_lam_args(cfg), "guard": span - 1})
        return D.det_multiweek(cube, lam_g, ok_g, C, span=span, thr=cfg.get("thr", 3.0), min_count=mc, min_week=mw)
    raise ValueError(det)


def corroboration_factor(cube: Cube, cfg: dict) -> np.ndarray:
    """Optional score multiplier for cells reported through several channels in the same week (causal: same-week counts only).
    cfg: {"staff_and_customer": m1, "two_customer_channels": m2}. Tested and switched off: docs/evidence/channel_boost.json."""
    f = np.where(cube.CUST >= 2, cfg["two_customer_channels"], 1.0)
    return np.where((cube.STAFF > 0) & (cube.CUST >= 1), np.maximum(f, cfg["staff_and_customer"]), f)


def run_config(cube: Cube, cfg: dict, cache: LamCache | None = None, C=None, V=None, weeks=None, Q=None):
    score, alarm = score_config(cube, cfg, cache, C, V)
    sp = SelectParams(**cfg.get("select", {}))
    return select_flags(cube, score, alarm, sp, C=C, weeks=weeks, Q=Q), score
