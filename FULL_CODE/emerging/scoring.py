"""Phase 12 scoring, identical in arithmetic to evaluate.py, for cube-level simulations.

naive_detect_week: the first week (from onset on) whose chain-wide count of the issue exceeds
    mean + 3 * max(sd, sqrt(mean), 1) of the previous up-to-8 weeks (population sd, as numpy's default).
lead = naive - first valid matching flag, clipped to [-2, 4]; never flagged = -2; incident score = (lead + 2) / 6;
lead score = mean incident score * min(1, 3 / average flags per week in the scored weeks).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LEAD_MIN, LEAD_MAX = -2, 4
BUDGET = 3.0


def naive_week(series: np.ndarray, onset: int, max_hist: int = 8, k: float = 3.0, end: int | None = None) -> int | None:
    end = len(series) if end is None else min(end, len(series))
    for w in range(onset, end):
        h = series[max(0, w - max_hist):w]
        if len(h) == 0:
            continue
        mu = float(np.mean(h))
        thr = mu + k * max(float(np.std(h)), np.sqrt(mu), 1.0)
        if series[w] > thr:
            return w
    return None


@dataclass
class Incident:
    kind: str
    issue: int
    stores: list
    first_weeks: list
    onset: int
    last: int
    naive: int | None = None
    pattern: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def incident_result(flags: pd.DataFrame, valid: np.ndarray, inc: Incident, naive_fallback: str = "last+1") -> dict:
    first = dict(zip(inc.stores, inc.first_weeks))
    if len(flags):
        ok = (flags["i"].to_numpy() == inc.issue) & valid & (flags["w"].to_numpy() >= inc.onset)
        ok &= np.array([s in first and w >= first[s] for s, w in zip(flags["s"], flags["w"])], bool)
        hits = flags.loc[ok, "w"]
    else:
        hits = pd.Series(dtype=int)
    team = int(hits.min()) if len(hits) else None
    if inc.naive is not None:
        naive = inc.naive
    else:   # convention for incidents the naive rule never catches: naive = the week after the incident's last week
        naive = inc.last + 1
    lead = LEAD_MIN if team is None else int(np.clip(naive - team, LEAD_MIN, LEAD_MAX))
    return {"kind": inc.kind, "team_week": team, "naive_week": inc.naive, "naive_fired": inc.naive is not None,
            "onset": inc.onset, "detected": team is not None, "delay_from_onset": None if team is None else team - inc.onset,
            "lead": lead, "incident_score": (lead - LEAD_MIN) / (LEAD_MAX - LEAD_MIN)}


def match_flags(flags: pd.DataFrame, incidents: list[Incident], tail: int = 2) -> np.ndarray:
    """True for flags that point at an injected incident (its issue, one of its stores from the week it arrived, within
    the incident's life + `tail` weeks), like evaluate.py's flag-precision definition."""
    m = np.zeros(len(flags), bool)
    for inc in incidents:
        first = dict(zip(inc.stores, inc.first_weeks))
        for k, r in enumerate(flags.itertuples()):
            if r.i == inc.issue and r.s in first and first[r.s] <= r.w <= inc.last + tail:
                m[k] = True
    return m


def lead_score(flags: pd.DataFrame, valid: np.ndarray, incidents: list[Incident], scored: tuple[int, int]) -> dict:
    """scored = (first_week, last_week) inclusive, the 13-week half."""
    inw = (flags["w"] >= scored[0]) & (flags["w"] <= scored[1]) if len(flags) else pd.Series(dtype=bool)
    fl = flags[inw].reset_index(drop=True) if len(flags) else flags
    v = valid[inw.to_numpy()] if len(flags) else valid
    n_weeks = scored[1] - scored[0] + 1
    avg = len(fl) / n_weeks
    flood = min(1.0, BUDGET / avg) if avg > 0 else 1.0
    res = [incident_result(fl, v, inc) for inc in incidents]
    raw = float(np.mean([r["incident_score"] for r in res])) if res else 0.0
    return {"incidents": res, "lead_raw": raw, "flood": flood, "lead_score": raw * flood, "avg_flags_per_week": avg,
            "n_flags": len(fl), "n_valid": int(v.sum()) if len(fl) else 0}
