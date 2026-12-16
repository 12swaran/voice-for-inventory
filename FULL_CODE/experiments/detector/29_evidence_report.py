"""Phase 7: evidence validation of the SUBMITTED flags.

* official evaluate.py on submission/ (public incident, weeks 1-13) + our re-implementation of the evidence rule (all 26 weeks)
* organiser-view robustness: the organisers check rule (d) with TRUE issue types. For every flag we estimate the probability
  that >= 2 cited records truly are the flagged issue, using the classifier's validated per-class precision (weeks 11-13
  validation, model trained on weeks 1-10) and whether each cited record's margin is above the review threshold
* cross-channel corroboration (distinct channels) and distinct days among cited records (duplicate-report check)
Outputs: results/detector/evidence_validation_report.json, evidence_per_flag.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _common import DATA, RESULTS, ROOT, dump, classify_cached, load_refs
from emerging.evidence import EvidenceChecker

SUB = ROOT / "submission"
refs = load_refs(DATA)
fb, pred = classify_cached(DATA)
preds_file = pd.read_csv(SUB / "R5_predictions.csv", dtype=str)
flags = pd.read_csv(SUB / "R5_emerging_flags.csv", dtype=str)
label = dict(zip(preds_file["feedback_id"], preds_file["issue_type_id"]))

# official scorer output, produced by: python pack/evaluate.py --submission submission/R5_predictions.csv --truth data/feedback_labels_train.csv --out results/detector/official_score_final_submission.json
r = json.loads((RESULTS / "official_score_final_submission.json").read_text())

chk = EvidenceChecker(fb, refs, label).check(flags)
prec = pd.read_csv(ROOT / "results" / "per_class_issue_tfidf_directsev_decact_rules.csv").set_index("label")["precision"].to_dict()
meta = pred.set_index("feedback_id")
review_margin = 0.539   # vos_classifier REVIEW_MARGIN (20th percentile of validation margins)


def p_at_least_two(ps):
    """P(at least 2 of the independent Bernoulli(p_k) are true)."""
    ps = list(ps)
    p0 = np.prod([1 - p for p in ps])
    p1 = sum(p * np.prod([1 - q for j, q in enumerate(ps) if j != k]) for k, p in enumerate(ps))
    return float(1 - p0 - p1)


rows = []
for f, c in zip(flags.itertuples(), chk.itertuples()):
    ids = str(f.evidence_feedback_ids).split(";")
    m = meta.loc[ids]
    base_p = prec.get(f.issue_type_id, 0.8)
    # confident records (margin above the review threshold) are much more often right; use precision for them and a
    # conservative 0.6 for low-margin ones (validation: 92% of issue-type errors sit below the review threshold)
    ps = [min(0.99, base_p) if mg >= review_margin else 0.6 for mg in m["issue_margin"]]
    fbm = fb.set_index("feedback_id").loc[ids]
    rows.append({"as_of_week_start": f.as_of_week_start, "store_id": f.store_id, "issue_type_id": f.issue_type_id, "n_cited": len(ids),
                 "valid_ids_local": c.valid, "flag_valid_local": c.flag_valid, "confident_cited": int((m["issue_margin"] >= review_margin).sum()),
                 "p_valid_under_true_labels_est": round(p_at_least_two(ps), 4), "distinct_channels": fbm["channel"].nunique(),
                 "distinct_days": pd.to_datetime(fbm["created_at"]).dt.normalize().nunique(),
                 "cited_with_store_id": int(fbm["store_id"].notna().sum()), "cited_by_locality": int(fbm["store_id"].isna().sum())})
per = pd.DataFrame(rows)
per.to_csv(RESULTS / "evidence_per_flag.csv", index=False)
rep = {
    "official_evaluate_public_weeks_1_13": {k: r[k] for k in ("n_flags", "n_flags_valid", "n_flags_rejected", "rejection_reasons", "avg_flags_per_week",
                                                             "flood_factor", "lead_score_raw", "lead_score", "flag_precision", "incidents")},
    "all_weeks": {"flags": int(len(per)), "valid_local": int(per["flag_valid_local"].sum()),
                  "rejected_local": int((~per["flag_valid_local"]).sum()),
                  "mean_cited_ids": round(float(per["n_cited"].mean()), 2), "min_cited_ids": int(per["n_cited"].min()) if len(per) else None,
                  "flags_with_2plus_confident_records": int((per["confident_cited"] >= 2).sum()),
                  "mean_est_p_valid_under_true_labels": round(float(per["p_valid_under_true_labels_est"].mean()), 4) if len(per) else None,
                  "min_est_p_valid_under_true_labels": round(float(per["p_valid_under_true_labels_est"].min()), 4) if len(per) else None,
                  "flags_cross_channel_2plus": int((per["distinct_channels"] >= 2).sum()),
                  "flags_all_cited_same_day": int((per["distinct_days"] == 1).sum()),
                  "cited_ids_by_store_id": int(per["cited_with_store_id"].sum()), "cited_ids_by_locality_text": int(per["cited_by_locality"].sum())},
    "notes": ["Locally, rule (d) uses our own predictions, so every cited record passes it by construction.",
              "The organisers use TRUE issue types; p_valid_under_true_labels_est is an estimate, not a measurement.",
              "Fuzzy store matches are never cited (they would fail rule (b))."],
}
dump(rep, "evidence_validation_report.json")
print(rep)
