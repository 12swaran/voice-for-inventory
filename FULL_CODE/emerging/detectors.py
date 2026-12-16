"""Phases 4-5: normalisation (expected-count models) and statistical detectors.

Every function here is CAUSAL by construction: the value for week w uses only arrays at weeks <= w, and the
"history" used for a baseline is always the window [w - guard - window, w - guard), i.e. strictly before week w.
All detectors return (score, alarm) arrays of shape [S, I, W]; selection (top-k, budget, evidence) lives in select.py.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .cube import Cube

EPS = 1e-12


def _hist(w: int, window: int, guard: int) -> tuple[int, int]:
    h1 = w - guard
    return max(0, h1 - window), max(0, h1)


# ------------------------------------------------------------------------------------------------ normalisation
def expected_counts(cube: Cube, C: np.ndarray | None = None, V: np.ndarray | None = None, norm: str = "expected",
                    window: int = 8, guard: int = 0, prior_m: float = 100.0, prior_weeks: float = 4.0,
                    lam_floor: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Expected count lambda[s,i,w] of complaints in week w under 'normal' behaviour, from weeks before w only.

    norm (Phase 4 methods):
      'raw'      A  store's own mean weekly count (weeks with no observed exposure are skipped)
      'frate'    B  store's own historical complaint rate (complaints / other feedback) x this week's other feedback
      'footfall' C  per-footfall rate, shrunk toward the chain's per-footfall rate (prior worth `prior_weeks` weeks)
      'smoothed' D  per-feedback rate shrunk toward the chain rate (prior worth `prior_m` feedback records), times the
                    store's historical mean exposure
      'expected' E  same smoothed rate times THIS week's exposure (other feedback at the store this week)
    The chain prior is leave-one-store-out (the store itself never inflates its own prior).
    Returns (lam, ok) where ok[w] says whether any history exists for week w."""
    C = cube.C if C is None else C
    V = cube.V if V is None else V
    S, I, W = C.shape
    O = np.clip(V[:, None, :] - C, 0, None)                      # other feedback at the store (exposure)
    ff = cube.footfall[:, None]
    lam = np.full((S, I, W), np.nan)
    ok = np.zeros(W, bool)
    for w in range(W):
        h0, h1 = _hist(w, window, guard)
        if h1 <= h0:
            continue
        hC = C[:, :, h0:h1].sum(-1)
        hO = O[:, :, h0:h1].sum(-1)
        nobs = (V[:, h0:h1] > 0).sum(-1)[:, None].astype(float)  # weeks with observed exposure
        if nobs.max() == 0:
            continue
        ok[w] = True
        tot_C = hC.sum(0, keepdims=True)
        tot_O = hO.sum(0, keepdims=True)
        r0 = (tot_C - hC) / np.maximum(tot_O - hO, 1.0)          # chain rate per feedback record, leave-one-out
        if norm == "raw":
            l = hC / np.maximum(nobs, 1.0)
        elif norm == "frate":
            l = hC / np.maximum(hO, 1.0) * O[:, :, w]
        elif norm == "footfall":
            nh = float(h1 - h0)
            tot_ff = ff.sum()
            r0_ff = (tot_C - hC) / (nh * np.maximum(tot_ff - ff, 1.0))
            l = (hC + prior_weeks * r0_ff * ff) / (nh + prior_weeks)
        elif norm in ("smoothed", "expected"):
            r = (hC + prior_m * r0) / (hO + prior_m)
            if norm == "smoothed":
                expo = hO / np.maximum(nobs, 1.0)
            else:
                cur = O[:, :, w]
                hist_mean = hO / np.maximum(nobs, 1.0)
                expo = np.where(V[:, w][:, None] > 0, cur, hist_mean)   # no exposure observed -> historical mean
            l = r * expo
        else:
            raise ValueError(norm)
        lam[:, :, w] = np.maximum(l, lam_floor)
    return lam, ok


def chain_factor(cube: Cube, lam: np.ndarray, C: np.ndarray | None = None, scope: str = "chain", a: float = 5.0,
                 fmax: float = 5.0) -> np.ndarray:
    """Phase/Experiment G: leave-one-store-out ratio of observed / expected counts for the same issue at OTHER stores
    in the same week (scope 'chain' = all stores, 'region' = same region). >1 means the whole chain/region is up
    (festival, season, chain-wide event), so the store's expectation is inflated by that factor. Never < 1, so a
    genuine local problem is never made MORE suspicious by a chain-wide dip; `a` is a pseudo-count that stops tiny
    chain counts producing large factors."""
    C = cube.C if C is None else C
    lamz = np.nan_to_num(lam)
    if scope == "chain":
        obs = C.sum(0, keepdims=True) - C
        exp = lamz.sum(0, keepdims=True) - lamz
    else:
        obs = np.zeros_like(C)
        exp = np.zeros_like(C)
        for r in np.unique(cube.regions):
            m = cube.regions == r
            obs[m] = C[m].sum(0, keepdims=True) - C[m]
            exp[m] = lamz[m].sum(0, keepdims=True) - lamz[m]
    return np.clip((obs + a) / (exp + a), 1.0, fmax)


# ------------------------------------------------------------------------------------------------ tails
def poisson_surprise(c: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """-log10 P(X >= c), X ~ Poisson(lam)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        lp = stats.poisson.logsf(c - 1, np.maximum(lam, EPS))
    return np.where(c > 0, -lp / np.log(10), 0.0)


def nb_surprise(c: np.ndarray, lam: np.ndarray, phi: float) -> np.ndarray:
    """Negative binomial with mean lam and variance lam + phi*lam^2."""
    if phi <= 0:
        return poisson_surprise(c, lam)
    n = 1.0 / phi
    p = n / (n + np.maximum(lam, EPS))
    with np.errstate(invalid="ignore", divide="ignore"):
        lp = stats.nbinom.logsf(c - 1, n, p)
    return np.where(c > 0, -lp / np.log(10), 0.0)


def binom_surprise(c: np.ndarray, n: np.ndarray, p: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        lp = stats.binom.logsf(c - 1, np.maximum(n, c).astype(float), np.clip(p, EPS, 1 - EPS))
    return np.where(c > 0, -lp / np.log(10), 0.0)


# ------------------------------------------------------------------------------------------------ detectors
def _mask_weeks(arr, ok, min_week):
    out = arr.copy()
    bad = ~ok.copy()
    bad[:min_week] = True
    out[:, :, bad] = 0
    return out


def det_baseline(cube: Cube, C=None, window=8, zthr=3.0, min_count=3, min_week=4, sd_floor=1.0):
    """Experiment A: the organisers' rule. Raw weekly counts; z = (x - mean) / max(sd, 1) over the previous <= 8 weeks;
    flag when count >= 3 and z >= 3 (from the 5th week on)."""
    C = cube.C if C is None else C
    S, I, W = C.shape
    z = np.zeros((S, I, W))
    for w in range(min_week, W):
        h = C[:, :, max(0, w - window):w]
        mu = h.mean(-1)
        sd = np.maximum(h.std(-1), sd_floor)
        z[:, :, w] = (C[:, :, w] - mu) / sd
    alarm = (C >= min_count) & (z >= zthr)
    alarm[:, :, :min_week] = False
    return z, alarm


def det_growth(cube: Cube, lam, ok, C=None, ratio=2.0, k0=1.0, min_count=2, min_week=1):
    """Experiment B: growth ratio = (count + k0) / (expected + k0). k0 smooths unseen issues (expected ~ 0)."""
    C = cube.C if C is None else C
    g = (C + k0) / (np.nan_to_num(lam) + k0)
    g = _mask_weeks(g, ok, min_week)
    return g, (g >= ratio) & (C >= min_count)


def det_zscore(cube: Cube, C=None, V=None, norm="frate", window=8, guard=0, zthr=2.5, floor="poisson", min_count=2,
               min_week=1, prior_m=100.0):
    """Experiment C: rolling z-score of a normalised value.
    norm: 'raw' counts, 'frate' complaints/feedback, 'footfall' complaints per 1000 visitors, 'smoothed' EB-smoothed rate.
    floor: 'abs' -> sd >= fixed minimum (1 complaint, or 0.02 for rates); 'poisson' -> sd >= Poisson noise expected at
    this week's exposure (stops near-zero historical variance producing huge z)."""
    C = cube.C if C is None else C
    V = cube.V if V is None else V
    S, I, W = C.shape
    Vb = V[:, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        if norm == "raw":
            X = C.copy()
        elif norm == "frate":
            X = np.where(Vb > 0, C / np.maximum(Vb, 1), np.nan)
        elif norm == "footfall":
            X = C / cube.footfall[:, None, None] * 1000.0
        elif norm == "smoothed":
            tot = C.sum(0, keepdims=True) / np.maximum(V.sum(0)[None, None, :], 1)
            X = np.where(Vb > 0, (C + prior_m * tot) / (Vb + prior_m), np.nan)
        else:
            raise ValueError(norm)
    z = np.zeros((S, I, W))
    okw = np.zeros(W, bool)
    for w in range(W):
        h0, h1 = _hist(w, window, guard)
        if h1 - h0 < 2:
            continue
        okw[w] = True
        h = X[:, :, h0:h1]
        with np.errstate(invalid="ignore"):
            mu = np.nan_to_num(np.nanmean(h, -1)) if np.isnan(h).any() else h.mean(-1)
            sd = np.nan_to_num(np.nanstd(h, -1)) if np.isnan(h).any() else h.std(-1)
        x = np.nan_to_num(X[:, :, w])
        if floor == "abs":
            fl = 1.0 if norm == "raw" else (1000.0 / cube.footfall[:, None] if norm == "footfall" else 0.02)
        else:  # Poisson noise of the expected count at this exposure, in the units of X
            base = np.maximum(mu, 0)
            if norm == "raw":
                fl = np.sqrt(np.maximum(base, 0.25))
            elif norm == "footfall":
                cnt = base * cube.footfall[:, None] / 1000.0
                fl = np.sqrt(np.maximum(cnt, 0.25)) * 1000.0 / cube.footfall[:, None]
            else:
                n = np.maximum(V[:, w], 1)[:, None]
                fl = np.sqrt(np.maximum(base * n, 0.25)) / n
        z[:, :, w] = (x - mu) / np.maximum(sd, fl)
    z = _mask_weeks(z, okw, min_week)
    return z, (z >= zthr) & (C >= min_count)


def det_ewma(cube: Cube, lam, ok, C=None, alpha=0.3, L=3.0, min_count=2, min_week=1, clip=(-2.0, 8.0)):
    """Experiment D: EWMA of Poisson-standardised residuals y = (count - expected)/sqrt(expected).
    E_w = alpha*y_w + (1-alpha)*E_{w-1}; alarm when E_w >= L * sqrt(alpha/(2-alpha)). Recent weeks weigh most, so a
    run of moderately high weeks accumulates. Residuals are clipped so one huge week does not dominate for long."""
    C = cube.C if C is None else C
    lamz = np.nan_to_num(lam, nan=1.0)
    y = np.clip((C - lamz) / np.sqrt(np.maximum(lamz, 0.1)), *clip)
    S, I, W = C.shape
    E = np.zeros((S, I, W))
    prev = np.zeros((S, I))
    for w in range(W):
        if ok[w] and w >= min_week:
            prev = alpha * y[:, :, w] + (1 - alpha) * prev
        E[:, :, w] = prev
    sig = np.sqrt(alpha / (2 - alpha))
    score = _mask_weeks(E / sig, ok, min_week)
    return score, (score >= L) & (C >= min_count)


def det_cusum(cube: Cube, lam, ok, C=None, rho=2.0, h=3.0, reset=True, min_count=2, min_week=1):
    """Experiment E: Poisson CUSUM for a rho-fold rate increase. S_w = max(0, S_{w-1} + c*ln(rho) - lam*(rho-1)).
    Small but persistent excesses accumulate; normal weeks pull S back toward 0 (recovery). With reset=True S restarts
    at 0 after an alarm, so a persistent problem has to build up again before it can re-alarm."""
    C = cube.C if C is None else C
    lamz = np.nan_to_num(lam)
    S_, I, W = C.shape
    out = np.zeros((S_, I, W))
    s = np.zeros((S_, I))
    lr = np.log(rho)
    for w in range(W):
        if ok[w] and w >= min_week:
            s = np.maximum(0.0, s + C[:, :, w] * lr - lamz[:, :, w] * (rho - 1))
        out[:, :, w] = s
        if reset:
            s = np.where((s >= h) & (C[:, :, w] >= min_count), 0.0, s)
    out = _mask_weeks(out, ok, min_week)
    return out, (out >= h) & (C >= min_count)


def det_count(cube: Cube, lam, ok, C=None, dist="poisson", phi=0.15, thr=3.0, min_count=2, min_week=1, V=None,
              window=8, guard=0, prior_m=100.0):
    """Experiment F: tail probability of this week's count under 'normal'. score = -log10 P(X >= count).
    dist 'poisson' | 'nb' (overdispersed, var = lam + phi*lam^2) | 'binom' (count out of this week's store feedback,
    with an EB-smoothed historical share)."""
    C = cube.C if C is None else C
    if dist == "poisson":
        s = poisson_surprise(C, np.nan_to_num(lam, nan=1e6))
    elif dist == "nb":
        s = nb_surprise(C, np.nan_to_num(lam, nan=1e6), phi)
    elif dist == "binom":
        V = cube.V if V is None else V
        S_, I, W = C.shape
        s = np.zeros((S_, I, W))
        for w in range(W):
            h0, h1 = _hist(w, window, guard)
            if h1 <= h0:
                continue
            hC = C[:, :, h0:h1].sum(-1)
            hV = V[:, h0:h1].sum(-1)[:, None]
            p0 = (hC.sum(0, keepdims=True) - hC) / np.maximum(hV.sum() - hV, 1)
            p = (hC + prior_m * p0) / (hV + prior_m)
            s[:, :, w] = binom_surprise(C[:, :, w], np.broadcast_to(V[:, w][:, None], hC.shape), p)
    else:
        raise ValueError(dist)
    s = _mask_weeks(s, ok, min_week)
    return s, (s >= thr) & (C >= min_count)


def det_multiweek(cube: Cube, lam_g, ok_g, C=None, span=2, thr=3.0, min_count=2, min_week=1):
    """Poisson surprise of the last `span` weeks pooled (needs lam computed with guard = span-1 so that the pooled weeks
    are not in their own baseline). Catches gradual / persistent rises that no single week makes significant."""
    C = cube.C if C is None else C
    S_, I, W = C.shape
    cs = np.zeros_like(C)
    ls = np.zeros_like(C)
    for k in range(span):
        cs[:, :, k:] += C[:, :, :W - k]
        ls[:, :, k:] += np.nan_to_num(lam_g[:, :, :W - k], nan=1e6)
    s = poisson_surprise(cs, ls)
    s = _mask_weeks(s, ok_g, min_week)
    return s, (s >= thr) & (C >= min_count)
