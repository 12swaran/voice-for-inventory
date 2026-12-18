"""Honest classifier numbers for the committed configuration, on official labels the model had not seen.

    python FULL_CODE/experiments/23_validation.py     ->  FULL_CODE/docs/evidence/validation.json

Train weeks 1-10, score weeks 11-13 (plus three expanding-window folds). The precision statement comes from the unmodified
official evaluate.py. The website and the briefs read this file, so their numbers cannot drift from it.
"""
from __future__ import annotations

from validation import DATA, EVIDENCE, FINAL_CONFIG, LABELS, LANGS, chronological, fit_predict, labelled_frame, official_evaluator, save, summarize  # isort: skip

import numpy as np
import pandas as pd

df, tax = labelled_frame()
res = chronological(df, tax, FINAL_CONFIG)
tr, va = df[df.week <= 10], df[df.week.between(11, 13)]
p = fit_predict(tr, va, tax, FINAL_CONFIG)

rng = np.random.default_rng(23)
for lg in LANGS:
    m = (va.lang == lg).to_numpy()
    t, q = va.loc[m, LABELS].reset_index(drop=True), p.loc[m, LABELS].reset_index(drop=True)
    idx = [rng.choice(len(t), len(t)) for _ in range(500)]
    boot = [summarize(t.iloc[i].reset_index(drop=True), q.iloc[i].reset_index(drop=True))["classification_score"] for i in idx]
    hc = t.severity.isin(["high", "critical"])
    res["language"][lg].update(
        name=LANGS[lg], ci95=[round(float(np.percentile(boot, c)), 4) for c in (2.5, 97.5)], issue_accuracy=round(float((t.issue_type_id == q.issue_type_id).mean()), 4),
        high_or_critical=int(hc.sum()), high_or_critical_caught=int((hc & q.severity.isin(["high", "critical"])).sum()))

truth = EVIDENCE / "validation_truth.tmp.csv"
empty = EVIDENCE / "validation_flags.tmp.csv"
score = EVIDENCE / "validation_score.tmp.json"
pd.read_csv(DATA / "feedback_labels_train.csv").loc[lambda d: d.feedback_id.isin(va.feedback_id)].to_csv(truth, index=False)
empty.write_text("as_of_week_start,store_id,issue_type_id,confidence,evidence_feedback_ids\n", encoding="utf-8")
try:
    ev = official_evaluator(p[LABELS].assign(feedback_id=va.feedback_id), truth, score, empty)
finally:
    for f in (truth, empty, score):
        f.unlink(missing_ok=True)
assert abs(ev["classification_score"] - res["main"]["classification_score"]) < 1e-4, "official evaluator and our metric disagree"

t_crit, t_hc = va.severity.eq("critical"), va.severity.isin(["high", "critical"])
p_hc = p.severity.isin(["high", "critical"])
margin = float(np.round(np.percentile(p.issue_margin, 20), 3))
low = p.issue_margin < margin
right = p.issue_type_id.eq(va.issue_type_id)
save("validation.json", {
    "what": "Train on official labels of weeks 1-10, score weeks 11-13; the model never saw these rows",
    "text_preparation": FINAL_CONFIG["features"].get("text"),
    "n": len(va), "classification_score": ev["classification_score"], "issue_type_macro_f1": ev["issue_type_macro_f1"],
    "severity_weighted_f1": ev["severity_weighted_f1"], "actionable_f1": ev["actionable_f1"],
    "precision_statement": ev["precision_statement"],
    "severity": {"true_high_or_critical": int(t_hc.sum()), "caught_as_high_or_critical": int((t_hc & p_hc).sum()),
                 "true_critical": int(t_crit.sum()), "caught_as_critical": int((t_crit & p.severity.eq("critical")).sum())},
    "folds": res["folds"], "fold_mean": res["fold_mean"], "language": res["language"],
    "review_threshold": {"issue_margin_below": margin, "rule": "20th percentile of the margin on weeks 11-13", "share_sent_to_review": round(float(low.mean()), 4),
                         "issue_accuracy_in_review": round(float(right[low].mean()), 4), "issue_accuracy_outside_review": round(float(right[~low].mean()), 4),
                         "share_of_issue_errors_in_review": round(float((low & ~right).sum() / max(1, (~right).sum())), 4)},
})
print(open(EVIDENCE / "validation.json", encoding="utf-8").read())
