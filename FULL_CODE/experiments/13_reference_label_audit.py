"""Section 23 - audit the AI reference labels against the OFFICIAL annotation convention (model-free).

For each independent-sample row, find its nearest officially-labelled neighbour (weeks 1-13) by character n-gram
TF-IDF cosine similarity (no trained classifier involved). If the neighbour is a near-template (cosine >= SIM) and its
official label differs from the AI reference label, the row is flagged as a "convention conflict": the AI labeller
probably applied the guideline differently from the official annotators.

The frozen independent_test_labels.csv is NOT modified. Results are reported as a sensitivity analysis:
agreement on all rows (primary, frozen labels) vs. agreement on rows without a convention conflict.

Caveat: this audit was added after seeing model-vs-reference disagreements, so it is post-hoc. It uses only official
labels as the arbiter, never model predictions.

Run: python FULL_CODE/experiments/13_reference_label_audit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, jdump, load_prepared  # noqa: E402
from vos_classifier.features import clean_text  # noqa: E402
from vos_classifier.metrics import summarize  # noqa: E402

IND = ROOT / "independent_eval"
SIM = 0.80
MAIN = {"BASELINE": "BASELINE_organisers_keywords", "TFIDF_final": "D7_tfidf_final", "HYBRID_final": "D8_hybrid_final",
        "E5_only": "D6_e5_decomp", "TFIDF_norules": "D0_tfidf_norules", "E_routed": "E_confidence_routed"}


def main() -> None:
    df = load_prepared()
    L = df[df.labelled].reset_index(drop=True)
    side = pd.read_csv(IND / "independent_predictions_all_models.csv")
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1).fit(L.text.map(clean_text))
    A = vec.transform(L.text.map(clean_text))
    B = vec.transform(side.text.map(clean_text))
    S = (B @ A.T).toarray()
    nn = S.argmax(1)
    side["nn_sim"] = S.max(1).round(3)
    side["nn_text"] = L.text.iloc[nn].str[:160].values
    side["nn_official_issue"] = L.issue_type_id.iloc[nn].values
    side["nn_official_sev"] = L.severity.iloc[nn].values
    side["nn_official_act"] = L.actionable.astype(int).iloc[nn].values
    close = side.nn_sim >= SIM
    side["conflict_issue"] = close & (side.nn_official_issue != side.ref_issue_type_id)
    side["conflict_act"] = close & (side.nn_official_act != side.ref_actionable)
    side["conflict_sev"] = close & (side.nn_official_sev != side.ref_severity)
    side["convention_conflict"] = side.conflict_issue | side.conflict_act

    # ---- phrase-level convention audit (official labels as arbiter; patterns picked post-hoc from the recurring
    #      model-vs-reference disagreement themes - disclosed as post-hoc). A convention is "established" when the
    #      official labels contain >= 10 matches with >= 90 % purity for one issue type.
    PHRASES = {
        "online order ... mess/gadbad": r"online ord\w*.{0,40}(mess|gadbad)",
        "home delivery ... bad experience": r"home delivery.{0,40}(bura|bad|mosam|kharab|vait|exprnc|experience)",
        "charged more than expected": r"more than expected|expected se zyada|apeksh|adhigama|jaast paise",
        "money not credited back": r"credit nahi|credit zale nahit|wapas credit|not credited|credit aagala",
        "rotten / smell in fresh area": r"rotten|azhugi|sadla|sada hua|naatram|smell",
        "rude cashier / staff": r"rude|thimiru|akdu|oradla|badtameez",
        "payment page failing": r"payment page",
        "glass piece in food": r"glass|kaach|kanch|kannadi",
    }
    conv = {}
    side["phrase_conflict"] = False
    side["phrase_convention"] = ""
    for name, pat in PHRASES.items():
        offi = L[L.text.str.contains(pat, case=False, regex=True)]
        vc = offi.issue_type_id.value_counts()
        n = int(len(offi))
        maj, purity = (vc.index[0], float(vc.iloc[0] / n)) if n else (None, 0.0)
        established = n >= 10 and purity >= 0.9
        m = side.text.str.contains(pat, case=False, regex=True)
        conflict = m & established & (side.ref_issue_type_id != maj)
        side.loc[conflict, "phrase_conflict"] = True
        side.loc[conflict, "phrase_convention"] = f"{name}: official {maj} ({vc.iloc[0] if n else 0}/{n})"
        conv[name] = {"official_n": n, "official_distribution": vc.head(5).to_dict(), "majority": maj, "purity": round(purity, 3),
                      "established": established, "independent_rows_matching": int(m.sum()), "reference_conflicts": int(conflict.sum())}
    out_conv = conv
    side["convention_conflict"] = side.convention_conflict | side.phrase_conflict
    out = {"NOTE": "Model-free audit of AI reference labels against nearest official-labelled template. Post-hoc sensitivity analysis.",
           "similarity_threshold": SIM, "rows_with_close_official_template": int(close.sum()),
           "conflicts": {"issue": int(side.conflict_issue.sum()), "actionable": int(side.conflict_act.sum()),
                         "severity": int(side.conflict_sev.sum()), "issue_or_actionable": int(side.convention_conflict.sum())},
           "conflict_rate_among_close": {"issue": round(float(side.conflict_issue[close].mean()), 3),
                                         "actionable": round(float(side.conflict_act[close].mean()), 3),
                                         "severity": round(float(side.conflict_sev[close].mean()), 3)},
           "conflicts_on_rows_marked_ambiguous": int((side.convention_conflict & (side.ambiguous == 1)).sum()),
           "phrase_conventions": out_conv,
           "phrase_conflicts_total": int(side.phrase_conflict.sum()),
           "top_issue_conflicts": [f"ref {a} vs official-template {b}: {n}" for (a, b), n in
                                   side[side.conflict_issue].groupby(["ref_issue_type_id", "nn_official_issue"]).size().sort_values(ascending=False).head(12).items()],
           "actionable_conflicts": {f"ref {a} vs official-template {b}": int(n) for (a, b), n in
                                    side[side.conflict_act].groupby(["ref_actionable", "nn_official_act"]).size().items()},
           "sensitivity": {}}

    truth = pd.DataFrame({"issue_type_id": side.ref_issue_type_id, "severity": side.ref_severity, "actionable": side.ref_actionable.astype(int)})
    keep = ~side.convention_conflict
    for name, p in MAIN.items():
        pred = pd.DataFrame({"issue_type_id": side[f"{p}__issue"], "severity": side[f"{p}__sev"], "actionable": side[f"{p}__act"].astype(int)})
        a, b = summarize(truth, pred), summarize(truth[keep].reset_index(drop=True), pred[keep].reset_index(drop=True))
        out["sensitivity"][name] = {
            "all_rows": {k: round(a[k], 3) for k in ("issue_accuracy", "issue_macro_f1", "severity_accuracy", "severity_weighted_f1",
                                                     "actionable_accuracy", "actionable_f1", "classification_score", "all_three_correct")} | {"n": a["n"]},
            "without_convention_conflicts": {k: round(b[k], 3) for k in ("issue_accuracy", "issue_macro_f1", "severity_accuracy",
                                                                         "severity_weighted_f1", "actionable_accuracy", "actionable_f1",
                                                                         "classification_score", "all_three_correct")} | {"n": b["n"]},
        }
        # how often does the model agree with the official template on the conflict rows?
        c = side.convention_conflict
        tmpl_issue = side.nn_official_issue.where(~side.phrase_conflict, side.phrase_convention.str.extract(r"official (\w+)")[0])
        out["sensitivity"][name]["on_conflict_rows_model_matches"] = {
            "reference_issue": int((side.loc[c, f"{p}__issue"] == side.loc[c, "ref_issue_type_id"]).sum()),
            "official_convention_issue": int((side.loc[c, f"{p}__issue"] == tmpl_issue[c]).sum()),
            "n_conflict_rows": int(c.sum())}

    cols = ["row", "feedback_id", "lang_heuristic", "channel", "text", "ref_issue_type_id", "ref_severity", "ref_actionable", "ambiguous",
            "uncertainty_note", "nn_sim", "nn_text", "nn_official_issue", "nn_official_sev", "nn_official_act", "conflict_issue",
            "conflict_act", "conflict_sev", "phrase_conflict", "phrase_convention"]
    side.loc[side.convention_conflict | side.conflict_sev, cols].to_csv(IND / "reference_label_convention_conflicts.csv", index=False, encoding="utf-8-sig")
    side[["row", "feedback_id", "nn_sim", "nn_official_issue", "nn_official_sev", "nn_official_act", "convention_conflict"]].to_csv(
        IND / "reference_label_audit_all_rows.csv", index=False)

    # extend the human review queue with the conflict flag
    q = pd.read_csv(IND / "human_review_queue.csv")
    add = side[side.convention_conflict & ~side.row.isin(q.row)]
    if len(add):
        extra = add[["row", "feedback_id", "sample", "lang_heuristic", "channel", "has_store_id", "locality_named_in_text", "text",
                     "ref_issue_type_id", "ref_severity", "ref_actionable", "ambiguous", "uncertainty_note"]].copy()
        extra["review_reason"] = ""
        q = pd.concat([q, extra], ignore_index=True)
    conf = side.set_index("row")
    q["official_template_label"] = q.row.map(lambda r: (conf.at[r, "phrase_convention"] if conf.at[r, "phrase_conflict"] else
                                                        f"nearest official: {conf.at[r, 'nn_official_issue']}/{conf.at[r, 'nn_official_sev']}/{conf.at[r, 'nn_official_act']} (sim {conf.at[r, 'nn_sim']})"))
    flag = q.row.map(conf.convention_conflict).astype(bool)
    q["review_reason"] = q.review_reason.fillna("")
    q.loc[flag, "review_reason"] = q.loc[flag, "review_reason"] + "reference conflicts with official labelling convention; "
    for c in ("human_issue_type_id", "human_severity", "human_actionable", "human_notes"):
        if c not in q:
            q[c] = ""
    q = q.sort_values("row")
    q.to_csv(IND / "human_review_queue.csv", index=False, encoding="utf-8-sig")
    out["human_review_queue_rows"] = int(len(q))
    jdump(out, RESULTS / "reference_label_audit.json")
    import json
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
