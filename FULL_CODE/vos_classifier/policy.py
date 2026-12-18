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
    re.IGNORECASE)
HIGH_FLOOR_TYPES = {"IT04", "IT06", "IT08", "IT10", "IT16", "IT17", "IT18"}

# R4b critical_harm_ext: two more cases from the README definition of `critical`:
# - "an allergen that is present but not declared on the label". For a labelling complaint (IT18), a mention of an
#   allergy means an undeclared allergen.
# - "assault". Physical contact by staff (IT04): grabbing, pushing, hitting. Verbal abuse stays `high`.
UNDECLARED_ALLERGEN = re.compile(r"\ballerg\w*", re.IGNORECASE)
PHYSICAL_ASSAULT = re.compile(
    r"\b(?:grabbed\b|haath pakad\w*|dhakka (?:dil\w*|mar\w*|maara)\b|thalli\s?vitt\w*|adichaa?n\w*|maarl[ae]\b)", re.IGNORECASE)


# Words that mention a safety, hygiene, allergen or misconduct topic (English, Hinglish, Tamil, Marathi). A mention is weaker
# evidence than the harm cues above, so it never changes a label: it only sends a low/medium record to Needs Review.
# Decision and numbers: docs/evidence/safety_word_audit.json.
SAFETY_WORDS = {
    "hygiene": re.compile(r"\b(?:cockroach\w*|rat|rats|rodent\w*|chuh[ae]\w*|jhurale?|jhural|undir|elis?|karappaan\w*|keed[ae]|kide|poochi\w*|puzhu\w*|"
                          r"insects?|worms?|maggots?|flies|pests?|droppings?|mould\w*|mold|moldy|fungus|bhurshi|badbu|sadl[ae]\w*)\b", re.IGNORECASE),
    "safety": re.compile(r"\b(?:slipp\w*|fisal\w*|ghasr\w*|vazhukk\w*|wet floor|exposed wir\w*|loose wir\w*|shock|short circuit|sparks?|fire exit|"
                         r"cordon\w*|hazard\w*|unsafe|khatarn\w*|dhok[ae]dayak|aabathu|injur\w*|chot|jakham\w*|kaayam|adi pat\w*)\b", re.IGNORECASE),
    "allergen": re.compile(r"\b(?:allerg\w*|peanuts?(?! butter)|gluten|nuts? free|moongfali|shengdan\w*|nilakadalai|verkadalai)\b", re.IGNORECASE),
    "misconduct": re.compile(r"\b(?:abus\w*|gaali\w*|gali di|shivi\w*|harass\w*|threat\w*|dhamk\w*|molest\w*|misbehav\w*|batta?me+z\w*|badtameez\w*|"
                             r"cheat\w*|dhokha|fasavn\w*|yemaath\w*|mirat\w*)\b", re.IGNORECASE),
}


def safety_word_family(texts: pd.Series) -> pd.Series:
    """First matching family of SAFETY_WORDS per text, '' when none matches."""
    t = texts.fillna("").astype(str)
    out = pd.Series("", index=t.index, dtype=object)
    for family, pattern in SAFETY_WORDS.items():
        out[out.eq("") & t.str.contains(pattern)] = family
    return out


def validate_taxonomy(
    taxonomy: pd.DataFrame,
    expected_issue_ids=None,
    require_routing_cols: bool = False,
    *,
    required_cols=None,
) -> pd.DataFrame:
    """Validate an issue taxonomy DataFrame strictly without falling back to defaults."""
    if not isinstance(taxonomy, pd.DataFrame):
        raise ValueError("taxonomy must be a pandas DataFrame")
    if taxonomy.empty:
        raise ValueError("taxonomy DataFrame must not be empty")

    req = {"issue_type_id", "policy_severity_floor"}
    if require_routing_cols:
        req |= {"owner_function", "issue_type", "is_actionable_category"}
    if required_cols is not None:
        req |= set(required_cols)
    missing_cols = sorted(req - set(taxonomy.columns))
    if missing_cols:
        raise ValueError(f"taxonomy is missing required column(s): {missing_cols}")

    raw_ids = taxonomy["issue_type_id"]
    if raw_ids.isna().any():
        raise ValueError("taxonomy contains null issue_type_id")
    tid = raw_ids.astype(str).str.strip()
    if tid.eq("").any():
        raise ValueError("taxonomy contains blank issue_type_id")
    if tid.duplicated().any():
        dups = sorted(tid[tid.duplicated()].unique().tolist())
        raise ValueError(f"taxonomy contains duplicate issue_type_id: {dups}")

    floors = taxonomy["policy_severity_floor"]
    bad_floor_mask = ~floors.isin(SEV_ORDER)
    if bad_floor_mask.any():
        bad_vals = floors[bad_floor_mask].tolist()
        raise ValueError(f"taxonomy contains invalid policy_severity_floor value(s): {bad_vals}")

    out = taxonomy.copy()
    out["issue_type_id"] = tid

    if "is_actionable_category" in out.columns:
        act_raw = out["is_actionable_category"]
        if pd.api.types.is_bool_dtype(act_raw) or (
            act_raw.dtype == object and any(isinstance(v, bool) for v in act_raw)
        ):
            raise ValueError("taxonomy is_actionable_category must contain 0 or 1, not boolean")
        act_num = pd.to_numeric(act_raw, errors="coerce")
        if act_num.isna().any() or not act_num.isin([0, 1]).all():
            raise ValueError("taxonomy is_actionable_category must contain only 0 or 1")

    if expected_issue_ids is not None:
        expected = {str(x) for x in expected_issue_ids}
        missing = sorted(expected - set(tid))
        if missing:
            raise ValueError(f"taxonomy is missing expected issue_type_id(s): {missing}")

    return out


def apply_policy(pred: pd.DataFrame, taxonomy: pd.DataFrame, store_known: pd.Series | np.ndarray | None = None,
                 texts: pd.Series | None = None, rules=("severity_floor", "non_issue", "store_routing")) -> pd.DataFrame:
    """pred: DataFrame with issue_type_id, severity, actionable (index-aligned with store_known / texts)."""
    out = pred.copy()
    floor = dict(zip(taxonomy["issue_type_id"].astype(str), taxonomy["policy_severity_floor"].astype(str)))
    it = out["issue_type_id"].astype(str)
    sev_rank = out["severity"].map(SEV_RANK).fillna(0).astype(int).to_numpy()
    if "severity_floor" in rules or "payment_floor" in rules:
        fr = it.map(floor).map(SEV_RANK).fillna(0).astype(int).to_numpy()
        sev_rank = np.maximum(sev_rank, fr)
    if "critical_harm" in rules and texts is not None:
        # only the high-floor categories can be raised, so only those texts are scanned (same result, ~10x less regex work)
        high_floor_ids = {str(k) for k, fl in floor.items() if fl in ("high", "critical")}
        cand = it.isin(high_floor_ids).to_numpy()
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
        if "is_actionable_category" in taxonomy.columns:
            ni_ids = set(
                taxonomy.loc[
                    pd.to_numeric(taxonomy["is_actionable_category"], errors="coerce") == 0,
                    "issue_type_id",
                ].astype(str)
            )
        else:
            ni_ids = NON_ISSUE
        ni = it.isin(ni_ids).to_numpy()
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
    floor = dict(zip(taxonomy["issue_type_id"].astype(str), taxonomy["policy_severity_floor"].astype(str)))
    it = df["issue_type_id"].astype(str)
    below = (df["severity"].map(SEV_RANK) < it.map(floor).map(SEV_RANK)).sum()
    if "is_actionable_category" in taxonomy.columns:
        ni_ids = set(
            taxonomy.loc[
                pd.to_numeric(taxonomy["is_actionable_category"], errors="coerce") == 0,
                "issue_type_id",
            ].astype(str)
        )
    else:
        ni_ids = NON_ISSUE
    ni_bad = (it.isin(ni_ids) & ((df["actionable"].astype(int) == 1) | (df["severity"] != "low"))).sum()
    res = {"below_floor": int(below), "non_issue_actionable_or_not_low": int(ni_bad)}
    if store_known is not None:
        sk = np.asarray(store_known).astype(bool)
        needs = it.str.startswith("IT").to_numpy() & ~it.isin(NO_STORE_NEEDED).to_numpy()
        res["store_dependent_actionable_without_store"] = int((needs & ~sk & (df["actionable"].astype(int).to_numpy() == 1)).sum())
    return res
