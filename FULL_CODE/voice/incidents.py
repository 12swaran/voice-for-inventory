"""Join reports of the same problem into one incident, whichever channel they came through.

Rule: same identified store + same predicted issue, within 7 days of the incident's first report (configs/product.json).
The window is anchored at the first report, so steady complaints about a common issue cannot chain into one incident that
lasts for months. If `min_text_similarity` is above 0, reports in a window are also linked only when their TF-IDF cosine
reaches it; the committed value is 0 because channels use different languages and styles for the same event.
Records without a store are never joined: nothing shows that they concern the same place.

Predictions and the submission are not touched. One incident means "likely the same problem", not proof of one event.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from settings import load_settings

RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}


def _linked(texts: list[str], threshold: float) -> list[int]:
    """Connected components of 'similar text' (union-find). Returns a group number per text."""
    from vos_classifier import load_engine
    from vos_classifier.features import model_text
    fb = load_engine().clf.fb
    x = fb.char.transform([model_text(t, fb.cfg.get("text")) for t in texts])
    parent = list(range(len(texts)))

    def root(a: int) -> int:
        while parent[a] != a:
            a = parent[a] = parent[parent[a]]
        return a

    for a, b in zip(*np.nonzero((x @ x.T).toarray() >= threshold)):
        parent[root(int(b))] = root(int(a))
    return [root(a) for a in range(len(texts))]


def assign_incidents(master: pd.DataFrame) -> pd.Series:
    """Incident id for every operational record ('' for praise, comments and spam)."""
    cfg = load_settings("product")["incidents"]
    window, threshold = pd.Timedelta(days=cfg["window_days"]), cfg["min_text_similarity"]
    out = pd.Series("", index=master.index, dtype=object)
    d = master[master["is_operational"].astype(bool)]

    def name(first_id) -> str:
        return "INC-" + hashlib.sha256(str(first_id).encode()).hexdigest()[:8].upper()

    lone = d[d["store_id_resolved"].isna()]
    out[lone.index] = [name(i) for i in lone["feedback_id"]]
    d = d[d["store_id_resolved"].notna()].assign(_t=lambda x: pd.to_datetime(x["created_at"]), _id=lambda x: x["feedback_id"].astype(str))
    d = d.sort_values(["store_id_resolved", "issue_type_id", "_t", "_id"], kind="mergesort")
    for _, g in d.groupby(["store_id_resolved", "issue_type_id"], sort=False):
        times, ids = g["_t"].to_numpy(), g["_id"].to_numpy()
        start = 0
        while start < len(g):
            end = int(np.searchsorted(times, times[start] + window.to_timedelta64(), side="right"))
            rows = g.index[start:end]
            if threshold > 0 and end - start > 1:
                groups = _linked(g["text"].astype(str).tolist()[start:end], threshold)
                first = {}
                for k, i in zip(groups, ids[start:end]):
                    first.setdefault(k, i)
                out[rows] = [name(first[k]) for k in groups]
            else:
                out[rows] = name(ids[start])
            start = end
    return out


def incident_table(master: pd.DataFrame) -> pd.DataFrame:
    """One row per incident. `master` needs the incident_id column; pass any subset of the dataset."""
    d = master[master["incident_id"].fillna("").ne("")]
    if d.empty:
        return pd.DataFrame(columns=["incident_id", "store_id", "store_name", "region", "issue_type_id", "issue_type", "owner_function", "severity",
                                     "reports", "channels", "channel_list", "first_seen", "last_seen", "actionable_reports", "quote_id", "quote", "feedback_ids"])
    d = d.assign(_r=d["severity"].map(RANK), _t=pd.to_datetime(d["created_at"]), _id=d["feedback_id"].astype(str))
    d = d.sort_values(["incident_id", "_r", "actionable", "issue_margin", "_t", "_id"], ascending=[True, False, False, False, True, True], kind="mergesort")
    g = d.groupby("incident_id", sort=True)
    top = g.first()
    return pd.DataFrame({
        "store_id": top["store_id_resolved"], "store_name": top["store_name"], "region": top["region"],
        "issue_type_id": top["issue_type_id"], "issue_type": top["issue_type"], "owner_function": top["owner_function"],
        "severity": top["severity"], "reports": g.size(), "channels": g["channel"].nunique(),
        "channel_list": g["channel"].agg(lambda s: ";".join(sorted(s.dropna().unique()))),
        "first_seen": g["_t"].min(), "last_seen": g["_t"].max(), "actionable_reports": g["actionable"].sum(),
        "quote_id": top["_id"], "quote": top["text"], "feedback_ids": g["_id"].agg(";".join),
    }).reset_index()


def incident_counts(master: pd.DataFrame) -> dict:
    """Dataset totals for the build audit."""
    t = incident_table(master)
    has_store = t["store_id"].notna()
    multi = t["channels"].gt(1)
    return {"operational_records": int(t["reports"].sum()), "incidents": int(len(t)),
            "records_with_store": int(t.loc[has_store, "reports"].sum()), "incidents_with_store": int(has_store.sum()),
            "incidents_reported_in_several_channels": int(multi.sum()), "records_in_those_incidents": int(t.loc[multi, "reports"].sum())}
