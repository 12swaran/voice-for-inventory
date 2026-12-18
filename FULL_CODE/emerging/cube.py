"""Phase 3 - weekly aggregation into dense arrays.

Shapes: S stores (ordered by store_name, a meaningful attribute that survives id disguising), I operational issue types
(IT01..IT30, NI01-NI03 excluded), W weeks (0 = first calendar Monday).

  C[s,i,w]   evidence-eligible complaints of issue i at store s in week w (the cells we can cite)
  A, H, K    ... of which actionable / severity high-or-critical / critical
  CUST       distinct customer channels in the cell (every channel except staff notes); STAFF = number of staff notes
  NCH        distinct channels in the cell, DAYS distinct calendar days (a crude duplicate-report guard)
  V[s,w]     ALL evidence-eligible feedback at the store that week (issues + non-issues) = exposure
  CH[i,w]    chain-wide predicted count of issue i over ALL rows (with or without a known store)

A store-week with V == 0 is "no exposure observed", not a genuine zero-complaint week; detectors treat it as missing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import operational_issue_ids

STAFF_CHANNEL = "staff_shift_note"


@dataclass
class Cube:
    stores: list[str]
    store_names: list[str]
    regions: np.ndarray
    footfall: np.ndarray
    formats: list[str]
    issues: list[str]
    week_starts: list[pd.Timestamp]
    C: np.ndarray
    A: np.ndarray
    H: np.ndarray
    K: np.ndarray
    NCH: np.ndarray
    DAYS: np.ndarray
    V: np.ndarray
    CH: np.ndarray
    CUST: np.ndarray
    STAFF: np.ndarray
    ev: pd.DataFrame = field(repr=False)
    count_mode: str = "all"

    @property
    def S(self):
        return len(self.stores)

    @property
    def I(self):  # noqa: E743
        return len(self.issues)

    @property
    def W(self):
        return len(self.week_starts)

    def copy(self) -> "Cube":
        c = Cube(**{k: (v.copy() if isinstance(v, (np.ndarray, pd.DataFrame)) else v) for k, v in self.__dict__.items()})
        return c


def build_cube(master: pd.DataFrame, refs: dict, n_weeks: int, count_mode: str = "all") -> Cube:
    """count_mode: 'all' (every operational prediction), 'actionable' (only actionable=1), 'store_id_only'
    (only rows whose ORIGINAL store_id is filled, as the organisers' baseline does)."""
    sm = refs["store_master"].sort_values(["store_name", "store_id"], kind="mergesort").reset_index(drop=True)
    stores = sm["store_id"].str.upper().tolist()
    s_of = {s: k for k, s in enumerate(stores)}
    issues = operational_issue_ids(refs)
    i_of = {t: k for k, t in enumerate(issues)}
    S, I, W = len(stores), len(issues), n_weeks
    start = refs["calendar"]["week_start"].min()
    week_starts = [start + pd.Timedelta(weeks=k) for k in range(W)]

    m = master[(master["week_index"] >= 1) & (master["week_index"] <= W)].copy()
    m["w"] = m["week_index"].astype(int) - 1
    m["sid"] = m["store_id_resolved"].astype(object).where(m["store_id_resolved"].notna(), None)
    m["s"] = m["sid"].map(lambda x: s_of.get(str(x).upper(), -1) if x is not None else -1)
    m["i"] = m["issue_type_id"].map(i_of).fillna(-1).astype(int)

    CH = np.zeros((I, W))
    op_all = m[m["i"] >= 0]
    np.add.at(CH, (op_all["i"].to_numpy(), op_all["w"].to_numpy()), 1)

    elig = m[m["evidence_ok"] & (m["s"] >= 0)]
    if count_mode == "store_id_only":
        orig = elig["store_id_original"]
        elig = elig[orig.notna() & (orig.astype(str).str.strip() != "")]
    V = np.zeros((S, W))
    np.add.at(V, (elig["s"].to_numpy(), elig["w"].to_numpy()), 1)

    op = elig[elig["i"] >= 0]
    if count_mode == "actionable":
        op = op[op["actionable"].astype(int) == 1]
    s_, i_, w_ = op["s"].to_numpy(), op["i"].to_numpy(), op["w"].to_numpy()
    C, A, H, K = (np.zeros((S, I, W)) for _ in range(4))
    np.add.at(C, (s_, i_, w_), 1)
    np.add.at(A, (s_, i_, w_), op["actionable"].astype(int).to_numpy())
    np.add.at(H, (s_, i_, w_), op["severity"].isin(["high", "critical"]).to_numpy().astype(float))
    np.add.at(K, (s_, i_, w_), (op["severity"] == "critical").to_numpy().astype(float))
    NCH = np.zeros((S, I, W))
    DAYS = np.zeros((S, I, W))
    CUST = np.zeros((S, I, W))
    STAFF = np.zeros((S, I, W))
    staff = (op["channel"] == STAFF_CHANNEL).to_numpy()
    np.add.at(STAFF, (s_[staff], i_[staff], w_[staff]), 1)
    cust = op[~staff].drop_duplicates(["s", "i", "w", "channel"])
    np.add.at(CUST, (cust["s"].to_numpy(), cust["i"].to_numpy(), cust["w"].to_numpy()), 1)
    if len(op):
        g = op.assign(day=op["created_at"].dt.normalize()).groupby(["s", "i", "w"])
        nch = g["channel"].nunique()
        nd = g["day"].nunique()
        idx = tuple(np.array(list(nch.index)).T)
        NCH[idx] = nch.to_numpy()
        DAYS[idx] = nd.to_numpy()

    ev = op[["s", "i", "w", "feedback_id", "issue_margin", "channel", "severity", "actionable", "created_at"]].reset_index(drop=True)
    return Cube(stores=stores, store_names=sm["store_name"].tolist(), regions=sm["region"].to_numpy(),
                footfall=sm["avg_weekly_footfall"].to_numpy(float), formats=sm["format"].tolist(), issues=issues,
                week_starts=week_starts, C=C, A=A, H=H, K=K, NCH=NCH, DAYS=DAYS, V=V, CH=CH, CUST=CUST, STAFF=STAFF, ev=ev, count_mode=count_mode)
