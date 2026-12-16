"""Official business rules (README annotation guideline + issue_taxonomy.csv), applied after the models.

Rules (each can be toggled so its effect can be measured):
  R1 severity_floor     severity = max(predicted severity, policy_severity_floor[issue_type])
  R2 non_issue          NI01-NI03 -> severity "low", actionable 0       (labels: 497/497 low, 0 actionable)
  R3 store_routing      store-dependent issue (IT01-IT22, IT30) with no identifiable store -> actionable 0
                        (IT23-IT29 may stay actionable without a store)
  R4 critical_harm      a high-floor category (safety / allergen / food safety / hygiene / misconduct) whose text
                        reports actual harm (illness, injury, hospital, allergic reaction, harassment ...) -> critical
                        (optional: measured separately because keyword rules can over-fire)
                        v1.1: cues are word-anchored. In v1.0 bare substrings fired inside "multigrain" (ulti),
                        "nirasha"/"crash" (rash), "Maharashtra" etc.
  R4b critical_harm_ext IT18 + allergy mention (undeclared allergen) / IT04 + physical assault cue -> critical
  R5 payment_floor      IT27 >= medium (already covered by R1 via the taxonomy; kept explicit for documentation)

Rules never *lower* severity, and R3 never forces an operational complaint to be actionable.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

SEV_ORDER = ["low", "medium", "high", "critical"]
SEV_RANK = {s: i for i, s in enumerate(SEV_ORDER)}
NON_ISSUE = {"NI01", "NI02", "NI03"}
NO_STORE_NEEDED = {f"IT{i}" for i in range(23, 30)}

# Actual harm / imminent danger cues (English, Hinglish, Tamil, Marathi transliterations).
# Every cue is anchored at a word start (\b) and short cues are whole words, so that e.g. "ulti" (vomit) does not fire
# inside "multigrain", "rash" not inside "nirasha"/"crash", "chot" not inside "chota" (v1.1 fix; v1.0 used bare substrings).
HARM = re.compile(
    r"\b(?:"
    r"hospital\w*|admit\w*|doctor\w*|clinic\w*|stitch\w*|injur\w*|fractur\w*|bleed\w*|blood\b|chot\b|"
    r"food poison\w*|poisoning\b|vomit\w*|ulti\b|ulatya\b|julab\b|vaanthi\b|vandhi\b|loose motions?\b|diarr\w*|"
    r"stomach (?:upset|infection|ache)|infection\w*|infetion\b|pot bighad\w*|pet kharab\b|beemar\b|bimar\b|aajari\b|"
    r"sick\b|fever\b|rash(?:es)?\b|allerg(?:ic|y)? reaction|reaction hua\b|reactioon\b|swallow\w*|gilnar\w*|nigal\w*|choking\b|"
    r"harass\w*|groped\b|touched me\b|molest\w*|assault\w*|slapped\b|thappad\b|hit me\b|pushed (?:me|my)\b|dhakka diya\b|"
    r"fell (?:and|on)\b|fisal gay\w*|slipped and\b|vazhukki vizh\w*|ghasarun pad\w*|electric shock\b|current laga\b|shock laga\b"
    r")",
    re.I)
HIGH_FLOOR_TYPES = {"IT04", "IT06", "IT08", "IT10", "IT16", "IT17", "IT18"}

# R4b critical_harm_ext: two more cases from the README definition of `critical`:
# - "an allergen that is present but not declared on the label". For a labelling complaint (IT18), a mention of an
#   allergy means an undeclared allergen.
# - "assault". Physical contact by staff (IT04): grabbing, pushing, hitting. Verbal abuse stays `high`.
UNDECLARED_ALLERGEN = re.compile(r"\ballerg\w*", re.I)
PHYSICAL_ASSAULT = re.compile(
    r"\b(?:grabbed\b|haath pakad\w*|dhakka (?:dil\w*|mar\w*|maara)\b|thalli\s?vitt\w*|adichaa?n\w*|maarl[ae]\b)", re.I)


def apply_policy(pred: pd.DataFrame, taxonomy: pd.DataFrame, store_known: pd.Series | np.ndarray | None = None,
                 texts: pd.Series | None = None, rules=("severity_floor", "non_issue", "store_routing")) -> pd.DataFrame:
    """pred: DataFrame with issue_type_id, severity, actionable (index-aligned with store_known / texts)."""
    out = pred.copy()
    floor = dict(zip(taxonomy.issue_type_id, taxonomy.policy_severity_floor))
    it = out["issue_type_id"].astype(str)
    sev_rank = out["severity"].map(SEV_RANK).fillna(0).astype(int).to_numpy()
    if "severity_floor" in rules or "payment_floor" in rules:
        fr = it.map(floor).map(SEV_RANK).fillna(0).astype(int).to_numpy()
        sev_rank = np.maximum(sev_rank, fr)
    if "critical_harm" in rules and texts is not None:
        # only the high-floor categories can be raised, so only those texts are scanned (same result, ~10x less regex work)
        cand = it.isin(HIGH_FLOOR_TYPES).to_numpy()
        harm = np.zeros(len(it), dtype=bool)
        if cand.any():
            harm[cand] = texts.astype(str)[cand].str.contains(HARM).to_numpy()
        sev_rank = np.where(harm, SEV_RANK["critical"], sev_rank)
    if "critical_harm_ext" in rules and texts is not None:
        tx = texts.astype(str)
        ext = np.zeros(len(it), dtype=bool)
        for code, pat in (("IT18", UNDECLARED_ALLERGEN), ("IT04", PHYSICAL_ASSAULT)):
            m = (it == code).to_numpy()
            if m.any():
                ext[m] = tx[m].str.contains(pat).to_numpy()
        sev_rank = np.where(ext, SEV_RANK["critical"], sev_rank)
    act = out["actionable"].astype(int).to_numpy()
    if "non_issue" in rules:
        ni = it.isin(NON_ISSUE).to_numpy()
        sev_rank = np.where(ni, 0, sev_rank)
        act = np.where(ni, 0, act)
    if "store_routing" in rules and store_known is not None:
        sk = np.asarray(store_known).astype(bool)
        needs_store = it.str.startswith("IT").to_numpy() & ~it.isin(NO_STORE_NEEDED).to_numpy()
        act = np.where(needs_store & ~sk, 0, act)
    out["severity"] = [SEV_ORDER[i] for i in sev_rank]
    out["actionable"] = act.astype(int)
    return out


def policy_violations(df: pd.DataFrame, taxonomy: pd.DataFrame, store_known=None) -> dict:
    """Count rule violations in a label/prediction table (used to validate both truth and predictions)."""
    floor = dict(zip(taxonomy.issue_type_id, taxonomy.policy_severity_floor))
    it = df["issue_type_id"].astype(str)
    below = (df["severity"].map(SEV_RANK) < it.map(floor).map(SEV_RANK)).sum()
    ni_bad = (it.isin(NON_ISSUE) & ((df["actionable"].astype(int) == 1) | (df["severity"] != "low"))).sum()
    res = {"below_floor": int(below), "non_issue_actionable_or_not_low": int(ni_bad)}
    if store_known is not None:
        sk = np.asarray(store_known).astype(bool)
        needs = it.str.startswith("IT").to_numpy() & ~it.isin(NO_STORE_NEEDED).to_numpy()
        res["store_dependent_actionable_without_store"] = int((needs & ~sk & (df["actionable"].astype(int).to_numpy() == 1)).sum())
    return res
