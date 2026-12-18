"""Phase 10-11: reproducible synthetic emerging-incident experiments (statistical, on aggregated counts).

A "world" = a background (real classified counts, or a fully synthetic null background) + injected incidents and/or
nuisance events. Everything is driven by numpy Generator seeds, so a world is reproducible from (background, scenario, seed).

Classifier and store-identification noise are modelled explicitly for every injected TRUE record:
  * it is evidence-eligible (store_id present or exact locality in text) with probability q_elig;
  * an eligible record is predicted as the right issue with probability q_cls, otherwise it lands in another issue's
    cell at the same store (noise that the organisers' true-label evidence check would reject);
  * the organisers' naive detector sees the TRUE chain-wide count (background chain count + all incident records).
Background cells are assumed to be correctly labelled with probability `bg_precision` (organiser-view evidence).

Never used for training the classifier; never written into the submission.
"""
from __future__ import annotations

import numpy as np

from .cube import Cube
from .scoring import Incident, naive_week

# ------------------------------------------------------------------------------------------------ incident shapes
def shape(kind: str, rng: np.random.Generator) -> list[float]:
    """Expected number of TRUE incident records per week from onset. Deliberately not exaggerated: early weeks are
    small (1-5 records) because that is what makes early detection hard."""
    if kind in ("ramp_spike", "noise", "missing_store", "competing"):
        L = int(rng.integers(1, 5))                       # weeks of quiet ramp before the big week
        a0 = rng.uniform(0.8, 2.0)
        g = rng.uniform(1.4, 2.2)
        ramp = [a0 * g ** k for k in range(L)]
        peak = rng.uniform(12, 30)
        tail = [peak * f for f in (0.45, 0.22, 0.12)]
        return ramp + [peak] + tail
    if kind == "sudden":
        return [rng.uniform(1.5, 4.0), rng.uniform(10, 20), rng.uniform(12, 22), rng.uniform(5, 10), rng.uniform(2, 4)]
    if kind == "gradual":
        s = rng.uniform(0.7, 1.3)
        return [s * k for k in (1, 2, 3, 4, 5, 6, 7)]
    if kind == "persistent":
        s = rng.uniform(2.0, 3.5)
        return [s] * 7
    if kind == "unseen":
        s = rng.uniform(0.8, 1.3)
        return [s * k for k in (1.5, 3, 5, 8, 8)]
    if kind == "small_store":
        s = rng.uniform(0.8, 1.2)
        return [s * k for k in (1.2, 2, 2.5, 3.5, 5, 4)]
    if kind == "large_store":
        s = rng.uniform(0.8, 1.2)
        return [s * k for k in (2, 3, 4, 5, 6, 6)]
    if kind == "spread_follow":
        s = rng.uniform(0.8, 1.3)
        return [s * k for k in (1, 2, 4, 6, 4)]
    raise ValueError(kind)


INCIDENT_KINDS = ["ramp_spike", "sudden", "gradual", "persistent", "unseen", "small_store", "large_store", "spreading",
                  "noise", "missing_store", "competing"]
NULL_KINDS = ["fluctuation", "seasonal", "volume_change", "duplicates"]


class World:
    """Mutable copy of a cube plus the truth needed for scoring."""

    def __init__(self, cube: Cube, rng: np.random.Generator, bg_precision: float = 0.9, CH_true: np.ndarray | None = None):
        self.cube = cube.copy()
        self.rng = rng
        self.Cvalid = rng.binomial(self.cube.C.astype(int), bg_precision).astype(float)   # organiser-view correct evidence
        self.CH_true = (self.cube.CH.copy() if CH_true is None else CH_true.copy())
        self.incidents: list[Incident] = []
        self.nuisance: list[dict] = []
        self.busy = set()

    # -------------------------------------------------------------------------------------------- injection
    def add_records(self, s: int, i: int, w: int, n_true: int, q_elig: float, q_cls: float):
        c = self.cube
        if n_true <= 0 or w >= c.W:
            return
        elig = self.rng.binomial(n_true, q_elig)
        correct = self.rng.binomial(elig, q_cls)
        wrong = elig - correct
        c.C[s, i, w] += correct
        self.Cvalid[s, i, w] += correct
        c.V[s, w] += elig
        if wrong:
            others = self.rng.choice([j for j in range(c.I) if j != i], size=wrong)
            np.add.at(c.C[s, :, w], others, 1)
        # chain-wide predicted counts (all rows, with or without a store) and the TRUE chain count for the naive rule
        pred_right = correct + self.rng.binomial(n_true - elig, q_cls)
        c.CH[i, w] += pred_right
        self.CH_true[i, w] += n_true

    def inject(self, kind: str, s: int, i: int, onset: int, pattern: list[float], q_elig=0.85, q_cls=0.9,
               extra_stores: list[tuple[int, int, list[float]]] | None = None, scale: float = 1.0):
        stores, firsts, last = [s], [onset], onset
        for k, mu in enumerate(pattern):
            n = int(self.rng.poisson(mu * scale))
            if k == 0:
                n = max(n, 1)                                  # onset week = first week with feedback
            self.add_records(s, i, onset + k, n, q_elig, q_cls)
            if n:
                last = max(last, onset + k)
        for (s2, w2, pat2) in (extra_stores or []):
            stores.append(s2)
            firsts.append(w2)
            for k, mu in enumerate(pat2):
                n = max(int(self.rng.poisson(mu)), 1 if k == 0 else 0)
                self.add_records(s2, i, w2 + k, n, q_elig, q_cls)
                if n:
                    last = max(last, w2 + k)
        last = min(last, self.cube.W - 1)
        inc = Incident(kind=kind, issue=i, stores=stores, first_weeks=firsts, onset=onset, last=last, pattern=list(pattern),
                       meta={"q_elig": q_elig, "q_cls": q_cls})
        inc.naive = naive_week(self.CH_true[i], onset)
        self.incidents.append(inc)
        for st in stores:
            self.busy.add((st, i))
        return inc

    # -------------------------------------------------------------------------------------------- nuisance (null) events
    def seasonal(self, i: int, w0: int, weeks: int, mult: float):
        c = self.cube
        for w in range(w0, min(c.W, w0 + weeks)):
            add = self.rng.poisson(c.C[:, i, w] * (mult - 1) + 0.15 * (mult - 1))
            c.C[:, i, w] += add
            self.Cvalid[:, i, w] += add
            c.V[:, w] += add
            chain_add = self.rng.poisson(c.CH[i, w] * (mult - 1))
            c.CH[i, w] += chain_add
            self.CH_true[i, w] += chain_add
        self.nuisance.append({"kind": "seasonal", "issue": i, "w0": w0, "w1": w0 + weeks - 1, "stores": None})

    def volume_change(self, s: int, w0: int, weeks: int, mult: float):
        c = self.cube
        for w in range(w0, min(c.W, w0 + weeks)):
            add = self.rng.poisson(c.C[s, :, w] * (mult - 1) + 0.1 * (mult - 1))
            c.C[s, :, w] += add
            self.Cvalid[s, :, w] += add
            ni = self.rng.poisson(max(c.V[s, w] - c.C[s, :, w].sum(), 0) * (mult - 1))
            c.V[s, w] += add.sum() + ni
        self.nuisance.append({"kind": "volume_change", "issue": None, "w0": w0, "w1": w0 + weeks - 1, "stores": [s]})

    def duplicate_burst(self, s: int, i: int, w: int, n: int):
        c = self.cube
        c.C[s, i, w] += n
        self.Cvalid[s, i, w] += n
        c.V[s, w] += n
        c.CH[i, w] += n
        self.CH_true[i, w] += n
        self.nuisance.append({"kind": "duplicates", "issue": i, "w0": w, "w1": w, "stores": [s]})

    def is_nuisance_flag(self, s: int, i: int, w: int) -> str | None:
        for n in self.nuisance:
            if n["issue"] is not None and n["issue"] != i:
                continue
            if n["stores"] is not None and s not in n["stores"]:
                continue
            if n["w0"] <= w <= n["w1"] + 1:
                return n["kind"]
        return None


# ------------------------------------------------------------------------------------------------ backgrounds
def synthetic_background(template: Cube, rng: np.random.Generator, n_weeks: int = 26, phi: float = 0.12,
                         store_effect_sd: float = 0.5, festival: bool = True, volume_jitter: float = 0.0,
                         template_weeks: tuple[int, int] = (0, 13)) -> Cube:
    """Null background with realistic structure (store sizes, issue mix, overdispersion, chain-wide weekly swings,
    smooth issue seasonality, an optional festival-week volume surge) but NO emerging incidents. Store sizes and the
    issue mix are estimated from the template cube's `template_weeks` only (public half by default)."""
    w0, w1 = template_weeks
    C0, V0 = template.C[:, :, w0:w1], template.V[:, w0:w1]
    S, I = C0.shape[:2]
    vol = V0.mean(1) * np.exp(rng.normal(0, volume_jitter, S))
    share = C0.sum((0, 2)) / max(V0.sum(), 1)
    ni_share = 1 - share.sum()
    eff = np.exp(rng.normal(0, store_effect_sd, (S, I)))
    p = share[None, :] * eff
    p = p / p.sum(1, keepdims=True) * share.sum()
    g = np.exp(rng.normal(0, 0.05, n_weeks))
    if festival:
        fw = rng.integers(3, n_weeks - 2)
        g[fw] *= rng.uniform(1.2, 1.4)
    amp = rng.uniform(0, 0.3, I)
    ph = rng.uniform(0, 2 * np.pi, I)
    season = 1 + amp[:, None] * np.sin(2 * np.pi * np.arange(n_weeks)[None, :] / 26 + ph[:, None])
    mean = vol[:, None, None] * p[:, :, None] * g[None, None, :] * season[None, :, :]
    n = 1 / phi
    C = rng.negative_binomial(n, n / (n + mean)).astype(float)
    NI = rng.poisson(vol[:, None] * ni_share * g[None, :])
    V = C.sum(1) + NI
    CH = C.sum(0) + rng.poisson(C.sum(0) * 0.22)
    cube = template.copy()
    cube.C, cube.V, cube.CH = C, V.astype(float), CH.astype(float)
    cube.week_starts = [template.week_starts[0] + (k * (template.week_starts[1] - template.week_starts[0])) for k in range(n_weeks)]
    for a in ("A", "H", "K", "NCH", "DAYS", "CUST", "STAFF"):
        setattr(cube, a, np.zeros_like(C))
    cube.ev = cube.ev.iloc[0:0]
    return cube


def real_background(cube: Cube, weeks: tuple[int, int]) -> Cube:
    w0, w1 = weeks
    c = cube.copy()
    for a in ("C", "A", "H", "K", "NCH", "DAYS", "CUST", "STAFF"):
        setattr(c, a, getattr(cube, a)[:, :, w0:w1].copy())
    c.V = cube.V[:, w0:w1].copy()
    c.CH = cube.CH[:, w0:w1].copy()
    c.week_starts = cube.week_starts[w0:w1]
    c.ev = c.ev.iloc[0:0]
    return c


# ------------------------------------------------------------------------------------------------ scenario worlds
def _pick_cell(world: World, rng, store_pool, issue_pool, hist_weeks, max_rate=None, min_rate=None, avoid=()):
    c = world.cube
    for _ in range(500):
        s = int(rng.choice(store_pool))
        i = int(rng.choice(issue_pool))
        if (s, i) in world.busy or (s, i) in avoid:
            continue
        r = c.C[s, i, hist_weeks[0]:hist_weeks[1]].mean()
        if max_rate is not None and r > max_rate:
            continue
        if min_rate is not None and r < min_rate:
            continue
        return s, i
    raise RuntimeError("no cell found")


def build_world(base: Cube, kind: str, seed: int, onset_range: tuple[int, int], avoid=(), n_incidents: int = 3,
                CH_true: np.ndarray | None = None) -> World:
    """kind: one of INCIDENT_KINDS (3 incidents of that kind), NULL_KINDS (no incidents, nuisance only) or 'mixed'
    (3 ramp_spike incidents + a seasonal surge + a store volume surge + duplicate bursts)."""
    rng = np.random.default_rng(seed)
    world = World(base, rng, CH_true=CH_true)
    c = world.cube
    S, I = c.S, c.I
    hist = (max(0, onset_range[0] - 8), onset_range[0])
    fmt = np.array(c.formats)
    all_st = np.arange(S)
    small = all_st[fmt == "Saffron Express"]
    large = all_st[fmt == "Saffron Hyper"]
    issues = np.arange(I)
    lo, hi = onset_range

    def onset():
        return int(rng.integers(lo, hi + 1))

    if kind in NULL_KINDS or kind == "mixed":
        if kind in ("seasonal", "mixed"):
            for _ in range(2 if kind == "seasonal" else 1):
                world.seasonal(int(rng.choice(issues)), onset(), int(rng.integers(3, 6)), rng.uniform(1.6, 2.5))
        if kind in ("volume_change", "mixed"):
            for _ in range(3 if kind == "volume_change" else 1):
                world.volume_change(int(rng.choice(all_st)), onset(), int(rng.integers(3, 6)), rng.uniform(1.8, 3.0))
        if kind in ("duplicates", "mixed"):
            for _ in range(6 if kind == "duplicates" else 2):
                s, i = _pick_cell(world, rng, all_st, issues, hist, max_rate=0.5, avoid=avoid)
                world.duplicate_burst(s, i, onset(), int(rng.integers(2, 4)))
        if kind != "mixed":
            return world
    k_inc = "ramp_spike" if kind == "mixed" else kind
    n = 4 if kind == "competing" else n_incidents
    common_onset = onset()
    for _ in range(n):
        o = common_onset if kind == "competing" else onset()
        if k_inc == "small_store":
            s, i = _pick_cell(world, rng, small, issues, hist, max_rate=0.6, avoid=avoid)
        elif k_inc == "large_store":
            s, i = _pick_cell(world, rng, large, issues, hist, min_rate=1.5, avoid=avoid)
        elif k_inc == "unseen":
            s, i = _pick_cell(world, rng, all_st, issues, hist, max_rate=0.0, avoid=avoid)
        else:
            s, i = _pick_cell(world, rng, all_st, issues, hist, max_rate=1.5, avoid=avoid)
        q_elig, q_cls = 0.85, 0.9
        if k_inc == "noise":
            q_cls = rng.uniform(0.55, 0.75)
        if k_inc == "missing_store":
            q_elig = rng.uniform(0.35, 0.6)
        extra = None
        pat_kind = k_inc
        if k_inc == "spreading":
            pat_kind = "ramp_spike"
            same_region = [x for x in all_st if c.regions[x] == c.regions[s] and x != s and (x, i) not in world.busy]
            extra = []
            for s2 in rng.choice(same_region, size=min(2, len(same_region)), replace=False):
                extra.append((int(s2), o + int(rng.integers(1, 4)), shape("spread_follow", rng)))
        world.inject(k_inc, s, i, o, shape(pat_kind, rng), q_elig=q_elig, q_cls=q_cls, extra_stores=extra)
    return world
