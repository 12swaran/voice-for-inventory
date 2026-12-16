"""Section 23 - run every experimental model on the independent (AI-labelled) sample from weeks 14-26.

* Models are trained on ALL 3,000 official labels (weeks 1-13) with the hyper-parameters already chosen by
  inner CV on training weeks; nothing is tuned on the independent sample.
* independent_test_labels.csv is read ONLY here (evaluation), never by a training script.
* Reported numbers are AGREEMENT WITH AI-GENERATED REFERENCE LABELS - estimates, not verified hidden-test accuracy.

Run: python FULL_CODE/experiments/11_independent_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, baseline_predict, jdump, load_prepared, load_taxonomy  # noqa: E402
from vos_classifier.embed import E5Embedder  # noqa: E402
from vos_classifier.metrics import summarize  # noqa: E402
from vos_classifier.model import VoSClassifier  # noqa: E402

IND = ROOT / "independent_eval"
RULES = ["severity_floor", "non_issue", "store_routing"]


def main() -> None:
    df = load_prepared()
    tax = load_taxonomy()
    L = df[df.labelled]
    ref = pd.read_csv(IND / "independent_test_labels.csv")
    S = df.set_index("feedback_id").loc[ref.feedback_id].reset_index()
    assert (S.week >= 14).all() and (~S.labelled).all(), "independent sample must be unlabelled weeks 14-26"
    S.index = ref.index
    truth = ref.rename(columns={"ref_issue_type_id": "issue_type_id", "ref_severity": "severity", "ref_actionable": "actionable"})[
        ["issue_type_id", "severity", "actionable"]]

    # embeddings computed fresh for both training rows and the sample (no id-keyed cache)
    emb = E5Embedder(backend="onnx-int8")
    E_L = emb.encode(L.text.tolist())
    E_S = emb.encode(S.text.tolist())

    de = json.loads((RESULTS / "de_results.json").read_text(encoding="utf-8"))
    abc = json.loads((RESULTS / "abc_results.json").read_text(encoding="utf-8"))["experiments"]
    models = {}
    # A/B/C pure-ML configs (direct targets, no rules) - rebuilt from the chosen params
    fs_map = {"A_word": dict(word=True, char=False, emb=False, meta=False), "A_char": dict(word=False, char=True, emb=False, meta=False),
              "A_word+char": dict(word=True, char=True, emb=False, meta=False),
              "A_word+char+meta": dict(word=True, char=True, emb=False, meta=True, w_meta=0.5),
              "B_e5": dict(word=False, char=False, emb=True, meta=False), "B_e5+meta": dict(word=False, char=False, emb=True, meta=True, w_meta=0.5),
              "C_hybrid": dict(word=True, char=True, emb=True, meta=True, w_meta=0.5)}
    for exp, v in abc.items():
        if exp.startswith("BASELINE") or "|" not in exp:
            continue
        name, model = exp.split("|")
        p = v["params"]
        f = dict(fs_map[name])
        if p["issue"].get("w_emb"):
            f["w_emb"] = p["issue"]["w_emb"]
        c = {"features": f, "policy": [], "calibrate": False,
             "issue": {"model": model, "C": p["issue"]["C"], "class_weight": "balanced"},
             "severity": {"strategy": "direct", "model": model, "C": p["severity"]["C"], "class_weight": None},
             "actionable": {"strategy": "direct", "model": model, "C": p["actionable"]["C"], "class_weight": None}}
        models[exp] = (c, [])
    # D configs (with rules / decomposition) - unique short names
    D_SHORT = {
        "D0 tfidf direct, no rules": "D0_tfidf_norules",
        "D2 tfidf direct + all rules": "D2_tfidf_rules",
        "D2 tfidf direct + all rules + critical_harm": "D2h_tfidf_rules_harm",
        "D3 tfidf decomposed sev+act + all rules": "D3_tfidf_decomp",
        "D4 hybrid direct + all rules": "D4_hybrid_rules",
        "D5 hybrid decomposed sev+act + all rules": "D5_hybrid_decomp",
        "D6 e5+meta LR decomposed + all rules": "D6_e5_decomp",
        "D7 tfidf direct sev + decomposed act + all rules": "D7_tfidf_final",
        "D8 hybrid direct sev + decomposed act + all rules": "D8_hybrid_final",
    }
    for k, short in D_SHORT.items():
        v = de[k]
        models[short] = (v["config"], v["rules"])

    res, preds = {}, {}
    bp = baseline_predict(S, tax)
    preds["BASELINE_organisers_keywords"] = bp
    for name, (c, rules) in models.items():
        use_emb = c["features"].get("emb", False)
        clf = VoSClassifier(c).fit(L, tax, E_L if use_emb else None)
        preds[name] = clf.predict(S, E_S if use_emb else None, rules=rules)
        print("predicted", name, flush=True)

    # Experiment E on the independent sample: TF-IDF final model, rows below the training-side (OOF) 20 % margin
    # quantile are re-predicted by the hybrid final model. Threshold comes from de_results (training weeks only).
    from vos_classifier.policy import apply_policy
    thr = de["E_oof_margin_quantiles"]["0.2"]["threshold"]
    unsure = (preds["D7_tfidf_final"].issue_margin < thr).to_numpy()
    mix = preds["D7_tfidf_final"].copy()
    for col in ("issue_type_id", "severity", "actionable"):
        mix.loc[unsure, col] = preds["D8_hybrid_final"].loc[unsure, col]
    mix[["issue_type_id", "severity", "actionable"]] = apply_policy(mix[["issue_type_id", "severity", "actionable"]], tax,
                                                                    S.store_known.to_numpy(), S.text, RULES)[["issue_type_id", "severity", "actionable"]]
    preds["E_confidence_routed"] = mix
    print(f"E routed {unsure.mean():.1%} of independent rows to the hybrid", flush=True)

    for name, p in preds.items():
        p = p[["issue_type_id", "severity", "actionable"]].astype({"actionable": int})
        r = {"all": summarize(truth, p)}
        r["random_sample_only"] = summarize(truth[ref["sample"] == "random"], p[ref["sample"] == "random"])
        r["unambiguous_only"] = summarize(truth[ref.ambiguous == 0], p[ref.ambiguous == 0])
        r["ambiguous_only"] = summarize(truth[ref.ambiguous == 1], p[ref.ambiguous == 1])
        for lang in ("en", "hi", "ta", "mr"):
            m = (ref.lang_heuristic == lang).to_numpy()
            r[f"lang_{lang}"] = summarize(truth[m], p[m])
        for ch in ("online_review", "in_app", "staff_shift_note", "call_centre_ticket"):
            m = (ref.channel == ch).to_numpy()
            r[f"ch_{ch}"] = summarize(truth[m], p[m])
        res[name] = r
        a = r["all"]
        print(f"{name:55s} issAgree={a['issue_accuracy']:.3f} issF1={a['issue_macro_f1']:.3f} sevAgree={a['severity_accuracy']:.3f} "
              f"sevF1={a['severity_weighted_f1']:.3f} actAgree={a['actionable_accuracy']:.3f} actF1={a['actionable_f1']:.3f} "
              f"cls={a['classification_score']:.3f} all3={a['all_three_correct']:.3f} unamb_all3={r['unambiguous_only']['all_three_correct']:.3f}")

    # save all predictions side by side for disagreement analysis
    side = ref[["row", "feedback_id", "sample", "lang_heuristic", "channel", "has_store_id", "locality_named_in_text", "text",
                "ref_issue_type_id", "ref_severity", "ref_actionable", "ambiguous", "uncertainty_note"]].copy()
    for name, p in preds.items():
        short = name.replace("|", "_")
        side[f"{short}__issue"] = p.issue_type_id.values
        side[f"{short}__sev"] = p.severity.values
        side[f"{short}__act"] = p.actionable.astype(int).values
    side.to_csv(IND / "independent_predictions_all_models.csv", index=False, encoding="utf-8")
    jdump({"NOTE": "Agreement with AI-generated reference labels (independent_test_labels.csv). These are ESTIMATES, "
                   "not official ground truth and not verified hidden-test accuracy.", "results": res}, RESULTS / "independent_eval_results.json")


if __name__ == "__main__":
    main()
