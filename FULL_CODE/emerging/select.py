"""Phase 8: candidate ranking, repeat-alert suppression, alert budget and evidence citation.

Selection walks forward week by week. A week's decision uses only that week's scores and the flags already issued in
earlier weeks (never later weeks), so re-running for one week reproduces exactly the same flags.
Ties are broken by store_name then issue_type_id (meaningful attributes), never by random ids.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cube import Cube

FLAG_COLS = ["as_of_week_start", "store_id", "issue_type_id", "confidence", "evidence_feedback_ids"]


@dataclass
class SelectParams:
    min_evidence: int = 2          # official rule: >= 2 valid records
    k: int = 3                     # flags per week (top-k)
    budget: str = "topk"           # 'topk' | 'rolling' (avg <= per_week over any `horizon` weeks, at most kmax a week)
    per_week: float = 3.0
    horizon: int = 13
    kmax: int = 5
    extra_thr: float = 0.0         # 'rolling': flags beyond k need score >= extra_thr
    suppress_weeks: int = 0        # repeat suppression: same (store, issue) not re-flagged for this many weeks ...
    worsen: float = 2.0            # ... unless this week's count >= worsen x the count when it was last flagged
    min_quality: int = 0           # >= this many cited records must have classifier margin >= quality_margin
    quality_margin: float = 0.5
    emit_from: int = 0             # first week index that may carry flags


def select_flags(cube: Cube, score: np.ndarray, alarm: np.ndarray, p: SelectParams, C: np.ndarray | None = None,
                 weeks: range | None = None, Q: np.ndarray | None = None) -> pd.DataFrame:
    """Returns a DataFrame with columns w, s, i, score, count (one row per flag)."""
    C = cube.C if C is None else C
    S, I, W = C.shape
    weeks = range(W) if weeks is None else weeks
    name_rank = np.argsort(np.argsort(np.array(cube.store_names, dtype=object)))   # stores already name-ordered; kept explicit
    last_w = np.full((S, I), -10_000)
    last_c = np.zeros((S, I))
    used = {}
    rows = []
    for w in weeks:
        if w < p.emit_from:
            used[w] = 0
            continue
        cand = alarm[:, :, w] & (C[:, :, w] >= p.min_evidence)
        if p.min_quality and Q is not None:
            cand &= Q[:, :, w] >= p.min_quality
        if p.suppress_weeks:
            recent = (w - last_w) <= p.suppress_weeks
            worse = C[:, :, w] >= np.ceil(p.worsen * last_c)
            cand &= ~recent | worse
        ss, ii = np.nonzero(cand)
        if len(ss) == 0:
            used[w] = 0
            continue
        sc = score[ss, ii, w]
        order = np.lexsort((ii, name_rank[ss], -sc))          # score desc, then store name, then issue id
        ss, ii, sc = ss[order], ii[order], sc[order]
        if p.budget == "topk":
            n = p.k
        else:
            prev = sum(used.get(x, 0) for x in range(w - p.horizon + 1, w))
            n = int(max(0, min(p.kmax, p.per_week * p.horizon - prev)))
            n_base = min(n, p.k)
            n_extra = int(np.sum(sc[n_base:n] >= p.extra_thr)) if n > n_base else 0
            n = n_base + n_extra
        ss, ii, sc = ss[:n], ii[:n], sc[:n]
        used[w] = len(ss)
        for s_, i_, v in zip(ss, ii, sc):
            rows.append((w, int(s_), int(i_), float(v), float(C[s_, i_, w])))
            last_w[s_, i_] = w
            last_c[s_, i_] = C[s_, i_, w]
    return pd.DataFrame(rows, columns=["w", "s", "i", "score", "count"])


def confidence_from_score(score: float, scale: float = 6.0) -> float:
    """Monotone squash of the ranking score into [0, 1]. A ranking confidence, NOT a calibrated probability."""
    return round(float(1.0 - np.exp(-max(score, 0.0) / scale)), 3)


def cite_evidence(cube: Cube, sel: pd.DataFrame, max_ids: int = 10, score_scale: float = 6.0) -> pd.DataFrame:
    """Turn selected cells into submission rows. Evidence = that store's records of that predicted issue in that week
    that satisfy the official store rule, strongest classifier margin first (most likely to be truly that issue)."""
    if len(sel) == 0:
        return pd.DataFrame(columns=FLAG_COLS)
    ev = cube.ev.sort_values(["s", "i", "w", "issue_margin", "created_at", "feedback_id"],
                             ascending=[True, True, True, False, True, True], kind="mergesort")
    groups = {k: g["feedback_id"].tolist() for k, g in ev.groupby(["s", "i", "w"], sort=False)}
    out = []
    for r in sel.itertuples():
        ids = groups.get((r.s, r.i, r.w), [])[:max_ids]
        out.append({"as_of_week_start": cube.week_starts[r.w].strftime("%Y-%m-%d"), "store_id": cube.stores[r.s],
                    "issue_type_id": cube.issues[r.i], "confidence": confidence_from_score(r.score, score_scale),
                    "evidence_feedback_ids": ";".join(ids)})
    return pd.DataFrame(out, columns=FLAG_COLS)


def quality_counts(cube: Cube, margin: float = 0.5) -> np.ndarray:
    """Q[s,i,w] = eligible records in the cell whose classifier margin >= margin."""
    Q = np.zeros_like(cube.C)
    e = cube.ev[cube.ev["issue_margin"] >= margin]
    np.add.at(Q, (e["s"].to_numpy(), e["i"].to_numpy(), e["w"].to_numpy()), 1)
    return Q
