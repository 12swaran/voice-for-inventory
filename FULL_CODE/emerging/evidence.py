"""Phase 7: the official evidence rule, re-implemented to match evaluate.py's check_evidence() exactly.

A flag is valid if >= 2 distinct cited ids (a) exist in feedback.csv, (b) belong to the flagged store (store_id equal,
or store_id empty and the lower-cased locality is a substring of the lower-cased text), (c) were created in the flag's
Monday-Sunday week and (d) carry the flag's issue_type_id in the label map given (our predictions locally; the
organisers use the true labels)."""
from __future__ import annotations

import pandas as pd

from .data import calendar_start
from timestamps import local_time


class EvidenceChecker:
    def __init__(self, fb: pd.DataFrame, refs: dict, label_of: dict):
        sm = refs["store_master"]
        self.locality = {r.store_id.upper(): r.store_name.split(" ", 2)[2].lower() for r in sm.itertuples()}
        start = calendar_start(refs)
        sid = fb["store_id"].fillna("").astype(str).str.strip().str.upper()
        wk = (local_time(fb["created_at"]).dt.normalize() - start).dt.days // 7
        self.week = dict(zip(fb["feedback_id"], wk))
        self.store = dict(zip(fb["feedback_id"], sid))
        self.text = dict(zip(fb["feedback_id"], fb["text"].fillna("").astype(str).str.lower()))
        self.label = label_of
        self.start = start

    def belongs(self, fid: str, store: str) -> bool:
        s = self.store[fid]
        if s:
            return s == store
        loc = self.locality.get(store)
        return bool(loc) and loc in self.text[fid]

    def check_row(self, week_start: str, store: str, issue: str, ids: str) -> dict:
        w = (pd.Timestamp(week_start) - self.start).days // 7
        store = store.upper()
        cited = list(dict.fromkeys(x.strip().upper() for x in str(ids).replace(",", ";").split(";") if x.strip()))
        why = {"unknown_id": 0, "other_store": 0, "other_week": 0, "other_issue_type": 0, "valid": 0}
        for fid in cited:
            if fid not in self.week:
                why["unknown_id"] += 1
            elif not self.belongs(fid, store):
                why["other_store"] += 1
            elif self.week[fid] != w:
                why["other_week"] += 1
            elif self.label.get(fid) != issue:
                why["other_issue_type"] += 1
            else:
                why["valid"] += 1
        why["n_cited"] = len(cited)
        why["flag_valid"] = why["valid"] >= 2
        return why

    def check(self, flags: pd.DataFrame) -> pd.DataFrame:
        rows = [self.check_row(r.as_of_week_start, r.store_id, r.issue_type_id, r.evidence_feedback_ids) for r in flags.itertuples()]
        return pd.concat([flags.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
