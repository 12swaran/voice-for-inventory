"""Should a safety word alone raise severity, whatever issue type was predicted? (Phase-0 feature 3)

    python FULL_CODE/experiments/22_safety_word_audit.py     ->  FULL_CODE/docs/evidence/safety_word_audit.json

1. Counts rows that mention a safety, hygiene, allergen or misconduct word (4 languages) but were predicted as a low-floor
   issue with low or medium severity.
2. On the 3,000 official labels (out-of-fold predictions), measures how many of those rows are truly high or critical.
3. Tries the "firewall" (raise those rows to high) under the chronological protocol and applies the non-inferiority rule.
The word list lives in vos_classifier/policy.py (SAFETY_WORDS).
"""
from __future__ import annotations

from validation import DATA, LANGS, ClassifierPipeline, chronological, gate, labelled_frame, out_of_fold, save  # isort: skip

import pandas as pd

from vos_classifier.pipeline import FINAL_CONFIG
from vos_classifier.policy import SAFETY_WORDS, SEV_RANK, safety_word_family


def downgraded(texts: pd.Series, issue: pd.Series, sev: pd.Series, floor: dict) -> pd.Series:
    """Rows with a safety word, a low-floor predicted issue and low/medium severity; value = word family, '' otherwise."""
    fam = safety_word_family(texts)
    low = issue.map(floor).map(SEV_RANK).lt(2) & sev.map(SEV_RANK).lt(2)
    return fam.where(low, "")


df, tax = labelled_frame()
floor = dict(zip(tax.issue_type_id, tax.policy_severity_floor))
oof = out_of_fold(df, tax, FINAL_CONFIG)
fam = downgraded(df.text, oof.issue_type_id, oof.severity, floor)
hit = fam.ne("")
true_high = df.severity.map(SEV_RANK).ge(2)
by_family = {f: {"rows": int(fam.eq(f).sum()), "truly_high_or_critical": int((fam.eq(f) & true_high).sum())} for f in SAFETY_WORDS}

fb = pd.read_csv(DATA / "feedback.csv", dtype={"store_id": str})
pred = ClassifierPipeline.train(DATA).classify(fb, DATA)
all_fam = downgraded(fb.text, pred.issue_type_id, pred.severity, floor)


def firewall(p: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    p.loc[downgraded(rows.text, p.issue_type_id, p.severity, floor).ne(""), "severity"] = "high"
    return p


base = chronological(df, tax, FINAL_CONFIG)
wall = chronological(df, tax, FINAL_CONFIG, after=firewall)
g = gate(wall, base)
missed = true_high & oof.severity.map(SEV_RANK).lt(2)
out = {
    "question": "Rows that mention a safety word but were predicted as a low-floor issue with low or medium severity",
    "official_labels_out_of_fold": {"labelled_rows": len(df), "rows_found": int(hit.sum()), "truly_high_or_critical": int((hit & true_high).sum()),
                                    "share_truly_high_or_critical": round(float(true_high[hit].mean()), 4) if hit.any() else None,
                                    "by_family": by_family, "by_language": {lg: {"rows": int((hit & df.lang.eq(lg)).sum()), "truly_high_or_critical": int((hit & df.lang.eq(lg) & true_high).sum())} for lg in LANGS},
                                    "all_missed_high_or_critical_rows": int(missed.sum()), "of_those_found_by_a_safety_word": int((missed & hit).sum())},
    "full_dataset": {"rows": len(fb), "rows_found": int(all_fam.ne("").sum()), "by_family": {f: int(all_fam.eq(f).sum()) for f in SAFETY_WORDS},
                     "already_in_needs_review": int((all_fam.ne("") & pred.needs_review.eq(1)).sum())},
    "firewall_raise_to_high": {"before": base, "after": wall, "gate": g},
    "decision": "adopted" if g["passed"] else "not adopted: rows go to Needs Review instead",
}
save("safety_word_audit.json", out)
print(out["official_labels_out_of_fold"], out["full_dataset"], base["main"], wall["main"], base["fold_mean"], wall["fold_mean"], g, sep="\n")
for t in df.text[hit & ~true_high].head(12):
    print("  not high:", t[:140])
for t in df.text[hit & true_high].head(12):
    print("  HIGH:", t[:140])
