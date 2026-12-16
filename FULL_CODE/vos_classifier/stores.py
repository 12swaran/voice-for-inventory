"""Store identification for feedback records.

Order of resolution (the original store_id is never overwritten):
 1. `store_id` present and valid in store_master            -> source="store_id"
 2. exactly one store locality named in the text (exact,
    case-insensitive, word-boundary, punctuation-tolerant)    -> source="text_exact"
 3. conservative fuzzy match of a locality (typos such as
    "Kothurd", "Velacheri"), unique best candidate only      -> source="text_fuzzy"
 4. otherwise                                                 -> source="unresolved" (or "ambiguous")

Note: the official evidence rule (evaluate.py) only accepts a record without store_id if
the *exact lower-cased locality substring* is in the text, so `evidence_ok` is reported
separately and fuzzy matches must never be cited as flag evidence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

try:
    from rapidfuzz import fuzz, process
except ImportError:  # pragma: no cover
    fuzz = process = None


def locality_of(store_name: str) -> str:
    # "Saffron Market Kothrud" -> "Kothrud" (same rule as evaluate.py)
    return store_name.split(" ", 2)[2]


def _loc_pattern(loc: str) -> re.Pattern:
    parts = [re.escape(p) for p in re.split(r"[\s.]+", loc.lower()) if p]
    return re.compile(r"(?<![a-z0-9])" + r"[\s.\-]*".join(parts) + r"(?![a-z0-9])")


@dataclass
class StoreMatch:
    store_id_inferred: str | None
    source: str
    matched_text: str | None
    evidence_ok: bool


class StoreResolver:
    def __init__(self, store_master: pd.DataFrame, fuzzy_threshold: int = 90, min_len_fuzzy: int = 6):
        self.sm = store_master.copy()
        self.valid_ids = set(self.sm.store_id.astype(str).str.upper())
        self.loc = {r.store_id.upper(): locality_of(r.store_name) for r in self.sm.itertuples()}
        self.loc_lower = {k: v.lower() for k, v in self.loc.items()}
        self.patterns = {k: _loc_pattern(v) for k, v in self.loc.items()}
        self.fuzzy_threshold = fuzzy_threshold
        self.min_len_fuzzy = min_len_fuzzy
        self._fuzzy_choices = {v.lower(): k for k, v in self.loc.items() if len(v.replace(" ", "")) >= min_len_fuzzy}

    def _exact(self, text_l: str) -> list[str]:
        hits = [sid for sid, p in self.patterns.items() if p.search(text_l)]
        if len(hits) > 1:  # drop a hit whose locality is a substring of another hit's locality
            locs = {h: self.loc_lower[h] for h in hits}
            hits = [h for h in hits if not any(h != o and locs[h] in locs[o] for o in hits)]
        return hits

    def _fuzzy(self, text_l: str) -> tuple[str | None, str | None]:
        if process is None:
            return None, None
        toks = re.findall(r"[a-z0-9]+", text_l)
        cands = {}
        for n in (1, 2):
            for i in range(len(toks) - n + 1):
                w = " ".join(toks[i:i + n])
                if len(w.replace(" ", "")) < self.min_len_fuzzy:
                    continue
                res = process.extractOne(w, list(self._fuzzy_choices), scorer=fuzz.ratio)
                if res and res[1] >= self.fuzzy_threshold:
                    sid = self._fuzzy_choices[res[0]]
                    cands[sid] = max(cands.get(sid, 0), res[1])
        if len(cands) == 1:
            sid = next(iter(cands))
            return sid, self.loc[sid]
        return None, None

    def resolve_one(self, store_id, text: str, use_fuzzy: bool = True) -> StoreMatch:
        sid = str(store_id).strip().upper() if isinstance(store_id, str) and store_id.strip() else None
        if sid and sid in self.valid_ids:
            return StoreMatch(sid, "store_id", None, True)
        text_l = str(text).lower()
        hits = self._exact(text_l)
        if len(hits) == 1:
            h = hits[0]
            return StoreMatch(h, "text_exact", self.loc[h], self.loc_lower[h] in text_l)
        if len(hits) > 1:
            return StoreMatch(None, "ambiguous", ";".join(self.loc[h] for h in hits), False)
        if use_fuzzy:
            h, m = self._fuzzy(text_l)
            if h:
                return StoreMatch(h, "text_fuzzy", m, False)
        return StoreMatch(None, "unresolved", None, False)

    def resolve(self, df: pd.DataFrame, use_fuzzy: bool = True) -> pd.DataFrame:
        out = [self.resolve_one(s, t, use_fuzzy) for s, t in zip(df["store_id"], df["text"])]
        return pd.DataFrame({
            "store_id_original": df["store_id"].values,
            "store_id_inferred": [o.store_id_inferred for o in out],
            "store_source": [o.source for o in out],
            "store_matched_text": [o.matched_text for o in out],
            "store_evidence_ok": [o.evidence_ok for o in out],
        }, index=df.index)
