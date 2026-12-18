"""Handover check: critical / high severity recall of the selected TF-IDF engine, and a fix for the critical_harm rule.

Why this script exists
* Handover audit (official labels only) found that the v1.0 `critical_harm` keyword rule used bare substrings.
  "ulti" (vomit) fired inside "multigrain", "rash" inside "nirasha"/"crash", "Maharashtra" etc. On weeks 1-13 it
  fired on 147 labelled rows of which only 29 were critical.
* v1.1 anchors every cue at a word boundary (bug fix, no new vocabulary).
* v1.1 + `critical_harm_ext` adds two cases written directly from the README definition of critical:
  - undeclared allergen (IT18 + allergy mention)
  - physical assault (IT04 + grab/push cue)
  The cue words were chosen by reading training-week (1-10) critical rows. So the main-split (weeks 11-13) number is the
  cleaner test; folds whose validation weeks are <= 10 overlap the rows used to pick the cues (disclosed).

Decision rule fixed before running: adopt a variant only if its mean classification score over the 4 official folds is
>= that of the current rule (v1.0) and its critical recall is not lower. The independent AI-labelled sample is reported
for information only and plays no role in the decision.

Run: python FULL_CODE/experiments/16_severity_rule_check.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, jdump, load_prepared, load_taxonomy, splits  # noqa: E402

import vos_classifier.policy as pol  # noqa: E402
from vos_classifier.metrics import summarize  # noqa: E402
from vos_classifier.model import VoSClassifier  # noqa: E402
from vos_classifier.pipeline import FINAL_CONFIG  # noqa: E402

HARM_V10 = re.compile(
    r"hospital|admit|doctor|clinic|stitch|injur|fractur|bleed|blood|chot |chot\.|chot,|kamar mein chot|"
    r"food poison|poisoning|vomit|ulti|ulatya|julab|vaanthi|vandhi|loose motion|diarr|stomach (upset|infection|ache)|"
    r"infection|infetion|pot bighad|pet kharab|beemar|bimar|aajari|sick|fever|"
    r"rash|allerg(ic)? reaction|reaction hua|reactioon|swallow|gilnar|nigal|choking|"
    r"harass|groped|touched me|molest|assault|slapped|thappad|hit me|pushed (me|my)|dhakka diya|"
    r"fell (and|on)|fisal gay|slipped and|vazhukki vizh|ghasarun pad|electric shock|current laga|shock laga", re.IGNORECASE)
HARM_V11 = pol.HARM
BASE = ["severity_floor", "non_issue", "store_routing"]
VARIANTS = {
    "no_harm_rule": (BASE, HARM_V11),
    "harm_v1.0_substring": (BASE + ["critical_harm"], HARM_V10),
    "harm_v1.1_wordanchored": (BASE + ["critical_harm"], HARM_V11),
    "harm_v1.1+ext": (BASE + ["critical_harm", "critical_harm_ext"], HARM_V11),
}
KEYS = ("classification_score", "severity_weighted_f1", "all_three_correct", "high_or_critical_recall", "critical_recall",
        "dangerous_underestimated")


def sev_detail(truth: pd.DataFrame, p: pd.DataFrame) -> dict:
    m = summarize(truth, p)
    d = {k: m[k] for k in KEYS}
    tc, pc = truth.severity.to_numpy() == "critical", p.severity.to_numpy() == "critical"
    th = np.isin(truth.severity.to_numpy(), ["high", "critical"])
    ph = np.isin(p.severity.to_numpy(), ["high", "critical"])
    d.update(n=len(truth), n_true_critical=int(tc.sum()), n_pred_critical=int(pc.sum()),
             critical_precision=float((tc & pc).sum() / pc.sum()) if pc.sum() else None,
             n_true_high_or_critical=int(th.sum()), high_or_critical_precision=float((th & ph).sum() / ph.sum()) if ph.sum() else None,
             high_recall_exact=float((p.severity.to_numpy()[truth.severity.to_numpy() == "high"] != "low").mean()))
    return d


def predict_variants(clf, X_df) -> dict:
    out = {}
    for name, (rules, rx) in VARIANTS.items():
        pol.HARM = rx
        try:
            out[name] = clf.predict(X_df, None, rules=rules)
        finally:
            pol.HARM = HARM_V11
    return out


def main() -> None:
    df = load_prepared()
    tax = load_taxonomy()
    res = {"official": {}, "independent_ai_reference_estimate": {}, "per_language_main": {}, "missed_critical_main": []}
    cfg = json.loads(json.dumps(FINAL_CONFIG))
    for fold, (tr, va) in splits(df).items():
        clf = VoSClassifier(cfg).fit(tr, tax)
        preds = predict_variants(clf, va)
        truth = va[["issue_type_id", "severity", "actionable"]].astype({"actionable": int})
        for name, p in preds.items():
            res["official"].setdefault(name, {})[fold] = sev_detail(truth, p)
        if fold == "main":
            for name, p in preds.items():
                for lang in ("en", "hi", "ta", "mr"):
                    m = (va.lang == lang).to_numpy()
                    res["per_language_main"].setdefault(name, {})[lang] = sev_detail(truth[m], p[m])
            p = preds["harm_v1.1+ext"]
            miss = (truth.severity == "critical") & (p.severity != "critical")
            for i in va.index[miss]:
                res["missed_critical_main"].append({"feedback_id": va.at[i, "feedback_id"], "lang": va.at[i, "lang"],
                                                    "true_issue": va.at[i, "issue_type_id"], "pred_issue": p.at[i, "issue_type_id"],
                                                    "pred_severity": p.at[i, "severity"], "text": va.at[i, "text"][:200]})
    # summary over folds
    summ = {}
    for name, folds in res["official"].items():
        summ[name] = {k: float(np.mean([f[k] for f in folds.values() if f[k] is not None])) for k in
                      ("classification_score", "severity_weighted_f1", "critical_recall", "high_or_critical_recall", "all_three_correct")}
        summ[name]["critical_precision_mean"] = float(np.mean([f["critical_precision"] or 0 for f in folds.values()]))
        summ[name]["main_classification_score"] = folds["main"]["classification_score"]
        summ[name]["main_critical_recall"] = folds["main"]["critical_recall"]
    res["official_fold_mean"] = summ
    ref_score, ref_crit = summ["harm_v1.0_substring"]["classification_score"], summ["harm_v1.0_substring"]["critical_recall"]
    res["decision"] = {n: bool(s["classification_score"] >= ref_score - 1e-9 and s["critical_recall"] >= ref_crit - 1e-9)
                       for n, s in summ.items()}

    # Independent AI-reference sample: estimate only (labels never used for training/tuning/decision)
    ref = pd.read_csv(ROOT / "independent_eval" / "independent_test_labels.csv")
    S = df.set_index("feedback_id").loc[ref.feedback_id].reset_index()
    S.index = ref.index
    tr_all = df[df.labelled]
    clf = VoSClassifier(cfg).fit(tr_all, tax)
    truth = ref.rename(columns={"ref_issue_type_id": "issue_type_id", "ref_severity": "severity", "ref_actionable": "actionable"})[
        ["issue_type_id", "severity", "actionable"]].astype({"actionable": int})
    for name, p in predict_variants(clf, S).items():
        res["independent_ai_reference_estimate"][name] = sev_detail(truth, p)
    jdump(res, RESULTS / "severity_rule_check.json")

    print("Official folds (mean of main + 3 rolling):")
    for n, s in summ.items():
        print(f"  {n:24s} cls={s['classification_score']:.4f} main={s['main_classification_score']:.4f} "
              f"crit_rec={s['critical_recall']:.3f} (main {s['main_critical_recall']:.3f}) crit_prec={s['critical_precision_mean']:.3f} "
              f"hiRec={s['high_or_critical_recall']:.3f} all3={s['all_three_correct']:.3f} adopt_ok={res['decision'][n]}")
    for fold in splits(df):
        print(fold, {n: (round(res['official'][n][fold]['critical_recall'] or 0, 2), res['official'][n][fold]['n_pred_critical'],
                         res['official'][n][fold]['n_true_critical']) for n in VARIANTS})
    print("Independent AI-reference ESTIMATE:")
    for n, d in res["independent_ai_reference_estimate"].items():
        print(f"  {n:24s} cls={d['classification_score']:.4f} crit_rec={d['critical_recall']} n_true_crit={d['n_true_critical']} "
              f"n_pred_crit={d['n_pred_critical']} hiRec={d['high_or_critical_recall']:.3f}")


if __name__ == "__main__":
    main()
