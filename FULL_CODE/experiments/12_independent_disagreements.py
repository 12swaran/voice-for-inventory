"""Section 23 - disagreement analysis + human-review queue for the independent (AI-labelled) sample.

Inputs : independent_eval/independent_predictions_all_models.csv  (written by 11_independent_eval.py)
Outputs: results/independent_disagreements.json
         independent_eval/human_review_queue.csv     (ambiguous rows + rows where every main model disagrees with the reference)
         independent_eval/disagreement_examples.csv

Reference labels are AI-generated. Every number here is an AGREEMENT ESTIMATE, not verified accuracy.
Bootstrap 95% intervals (1,000 resamples, seed 23, main models only) are reported so the sampling uncertainty is visible.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, jdump  # noqa: E402
from vos_classifier.metrics import summarize  # noqa: E402

IND = ROOT / "independent_eval"
MAIN = {"BASELINE": "BASELINE_organisers_keywords", "TFIDF": "D7_tfidf_final", "HYBRID": "D8_hybrid_final", "E5": "D6_e5_decomp",
        "TFIDF_norules": "D0_tfidf_norules", "E_ROUTED": "E_confidence_routed"}


def cols(side: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return pd.DataFrame({"issue_type_id": side[f"{prefix}__issue"], "severity": side[f"{prefix}__sev"],
                         "actionable": side[f"{prefix}__act"].astype(int)})


def boot(truth, pred, n=2000, seed=23):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(truth))
    cls, all3, iss = [], [], []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        s = summarize(truth.iloc[b].reset_index(drop=True), pred.iloc[b].reset_index(drop=True))
        cls.append(s["classification_score"])
        all3.append(s["all_three_correct"])
        iss.append(s["issue_accuracy"])
    q = lambda v: [round(float(np.quantile(v, 0.025)), 3), round(float(np.quantile(v, 0.975)), 3)]  # noqa: E731
    return {"classification_score_ci95": q(cls), "all_three_ci95": q(all3), "issue_agreement_ci95": q(iss)}


def main() -> None:
    side = pd.read_csv(IND / "independent_predictions_all_models.csv")
    truth = pd.DataFrame({"issue_type_id": side.ref_issue_type_id, "severity": side.ref_severity, "actionable": side.ref_actionable.astype(int)})
    prefixes = sorted({c.split("__")[0] for c in side.columns if c.endswith("__issue")})
    out = {"NOTE": "Agreement with AI-generated reference labels; estimates only.", "bootstrap": {}, "model_vs_model_issue_agreement": {}}

    main = {k: v for k, v in MAIN.items() if v in prefixes}
    for p in main.values():
        out["bootstrap"][p] = boot(truth, cols(side, p), n=1000)
    for a in main:
        for b in main:
            if a < b:
                out["model_vs_model_issue_agreement"][f"{a} vs {b}"] = round(float((side[f"{main[a]}__issue"] == side[f"{main[b]}__issue"]).mean()), 3)

    # ---- who is right when TF-IDF and E5/hybrid disagree on issue type (by language) ----
    T, H, E = main.get("TFIDF"), main.get("HYBRID"), main.get("E5")
    pair = {}
    if T and E:
        d = side[side[f"{T}__issue"] != side[f"{E}__issue"]]
        pair["tfidf_vs_e5"] = {"n": int(len(d)), "tfidf_matches_ref": int((d[f"{T}__issue"] == d.ref_issue_type_id).sum()),
                               "e5_matches_ref": int((d[f"{E}__issue"] == d.ref_issue_type_id).sum()),
                               "by_lang": {l: {"n": int(len(g)), "tfidf": int((g[f"{T}__issue"] == g.ref_issue_type_id).sum()),
                                               "e5": int((g[f"{E}__issue"] == g.ref_issue_type_id).sum())}
                                           for l, g in d.groupby("lang_heuristic")}}
    if T and H:
        d = side[side[f"{T}__issue"] != side[f"{H}__issue"]]
        pair["tfidf_vs_hybrid"] = {"n": int(len(d)), "tfidf_matches_ref": int((d[f"{T}__issue"] == d.ref_issue_type_id).sum()),
                                   "hybrid_matches_ref": int((d[f"{H}__issue"] == d.ref_issue_type_id).sum()),
                                   "by_lang": {l: {"n": int(len(g)), "tfidf": int((g[f"{T}__issue"] == g.ref_issue_type_id).sum()),
                                                   "hybrid": int((g[f"{H}__issue"] == g.ref_issue_type_id).sum())}
                                               for l, g in d.groupby("lang_heuristic")}}
        for tgt, c in (("severity", "sev"), ("actionable", "act")):
            d = side[side[f"{T}__{c}"] != side[f"{H}__{c}"]]
            ref = side.loc[d.index, "ref_severity" if c == "sev" else "ref_actionable"]
            pair[f"tfidf_vs_hybrid_{tgt}"] = {"n": int(len(d)), "tfidf_matches_ref": int((d[f"{T}__{c}"] == ref).sum()),
                                              "hybrid_matches_ref": int((d[f"{H}__{c}"] == ref).sum())}
    out["pairwise_disagreements"] = pair

    # ---- error taxonomy for the main models ----
    err = {}
    for name, p in main.items():
        e = {}
        wrong_i = side[side[f"{p}__issue"] != side.ref_issue_type_id]
        e["issue_confusions_top"] = [f"ref {a} -> pred {b}: {n}" for (a, b), n in
                                     wrong_i.groupby(["ref_issue_type_id", f"{p}__issue"]).size().sort_values(ascending=False).head(12).items()]
        wrong_s = side[side[f"{p}__sev"] != side.ref_severity]
        e["severity_confusions"] = [f"ref {a} -> pred {b}: {n}" for (a, b), n in
                                    wrong_s.groupby(["ref_severity", f"{p}__sev"]).size().sort_values(ascending=False).items()]
        wrong_a = side[side[f"{p}__act"] != side.ref_actionable]
        e["actionable_confusions"] = {f"ref {a} -> pred {b}": int(n) for (a, b), n in wrong_a.groupby(["ref_actionable", f"{p}__act"]).size().items()}
        e["share_of_issue_errors_on_ambiguous_rows"] = round(float(wrong_i.ambiguous.mean()), 3) if len(wrong_i) else None
        e["issue_errors_by_lang"] = wrong_i.lang_heuristic.value_counts().to_dict()
        # contextual slices
        txt = side.text.str.lower()
        slices = {
            "short_<=6_words": side.text.str.split().str.len() <= 6,
            "call_centre_transcripts": side.channel == "call_centre_ticket",
            "staff_shift_notes": side.channel == "staff_shift_note",
            "negation_cues": txt.str.contains(r"\bnot\b|nahi|nahin|\bnhi\b|illa|navhta|navhti|nahit|\bnever\b", regex=True),
            "multi_problem_cues": txt.str.contains(r"\balso\b|\baur\b|\bani\b|upar se|\bplus\b|\bvera\b", regex=True),
            "harm_cues": txt.str.contains(r"hospital|doctor|vomit|ulti|sick|beemar|aajari|allerg|rash|injur|chot|stitch|swallow", regex=True),
            "store_not_identifiable": (side.has_store_id == 0) & (side.locality_named_in_text == 0),
        }
        sl = {}
        for k, m in slices.items():
            sub_t, sub_p = truth[m.to_numpy()], cols(side, p)[m.to_numpy()]
            if len(sub_t) >= 5:
                s = summarize(sub_t.reset_index(drop=True), sub_p.reset_index(drop=True))
                sl[k] = {"n": int(m.sum()), "issue_agree": round(s["issue_accuracy"], 3), "sev_agree": round(s["severity_accuracy"], 3),
                         "act_agree": round(s["actionable_accuracy"], 3), "all3": round(s["all_three_correct"], 3)}
        e["context_slices"] = sl
        err[name] = e
    out["errors"] = err

    # ---- human review queue ----
    model_cols = [main[k] for k in ("TFIDF", "HYBRID", "E5") if k in main]
    all_disagree_issue = np.logical_and.reduce([side[f"{p}__issue"] != side.ref_issue_type_id for p in model_cols])
    all_agree_each_other = np.logical_and.reduce([side[f"{p}__issue"] == side[f"{model_cols[0]}__issue"] for p in model_cols])
    side["review_reason"] = ""
    side.loc[side.ambiguous == 1, "review_reason"] += "labeller marked ambiguous; "
    side.loc[all_disagree_issue & all_agree_each_other, "review_reason"] += "all 3 trained models agree on a different issue type; "
    q = side[side.review_reason != ""].copy()
    keep = ["row", "feedback_id", "sample", "lang_heuristic", "channel", "has_store_id", "locality_named_in_text", "text",
            "ref_issue_type_id", "ref_severity", "ref_actionable", "ambiguous", "uncertainty_note", "review_reason"]
    q = q[keep]
    # models' suggestions are shown AFTER the reference so a reviewer can see both; reviewer fills the human_* columns
    for k in ("TFIDF", "HYBRID", "E5"):
        if k in main:
            q[f"{k.lower()}_suggestion"] = (side.loc[q.index, f"{main[k]}__issue"] + "/" + side.loc[q.index, f"{main[k]}__sev"] + "/" +
                                            side.loc[q.index, f"{main[k]}__act"].astype(str))
    for c in ("human_issue_type_id", "human_severity", "human_actionable", "human_notes"):
        q[c] = ""
    q.to_csv(IND / "human_review_queue.csv", index=False, encoding="utf-8-sig")
    out["human_review_queue"] = {"rows": int(len(q)), "ambiguous": int((q.ambiguous == 1).sum()),
                                 "models_unanimous_against_reference": int((all_disagree_issue & all_agree_each_other).sum())}

    ex = side[(side[f"{T}__issue"] != side.ref_issue_type_id) | (side[f"{T}__sev"] != side.ref_severity) |
              (side[f"{T}__act"] != side.ref_actionable)] if T else side.iloc[:0]
    ex.to_csv(IND / "disagreement_examples.csv", index=False, encoding="utf-8-sig")
    jdump(out, RESULTS / "independent_disagreements.json")
    import json
    print(json.dumps({k: v for k, v in out.items() if k != "errors"}, indent=1))
    for k, v in err.items():
        print("=" * 20, k)
        print(json.dumps(v, indent=1, ensure_ascii=False)[:2500])


if __name__ == "__main__":
    main()
