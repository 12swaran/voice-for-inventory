"""Experiment D (best model + official policy rules, plus decomposed severity / actionable) and
Experiment E (confidence-based hybrid: TF-IDF for confident rows, Indic-E5 hybrid for uncertain rows).

Everything is evaluated on the same week 11-13 validation rows, plus 3 rolling chronological folds for the
final candidates. Configurations are chosen by inner GroupKFold CV on training weeks (see 04_experiments_abc.py);
policy rules have no tunable parameters.

Run: python FULL_CODE/experiments/05_experiments_de.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RESULTS,
    EmbStore,
    Timer,
    eval_slices,
    jdump,
    load_prepared,
    load_taxonomy,
    splits,
)

from vos_classifier.metrics import ISSUE_TYPES, SEVERITIES, confusion, per_class_table  # noqa: E402
from vos_classifier.model import VoSClassifier  # noqa: E402
from vos_classifier.policy import apply_policy, policy_violations  # noqa: E402

EMB_TAG = "onnx-int8_query"


def cfg(features, issue_C=0.3, sev_C=0.3, act_C=0.3, sev_strategy="direct", act_strategy="direct", policy=(), model="svm"):
    return {
        "features": features,
        "issue": {"model": model, "C": issue_C, "class_weight": "balanced"},
        "severity": {"strategy": sev_strategy, "model": model, "C": sev_C, "class_weight": None},
        "actionable": {"strategy": act_strategy, "model": model, "C": act_C, "class_weight": None},
        "policy": list(policy),
        "calibrate": False,
    }


TFIDF = dict(word=True, char=True, emb=False, meta=True, w_meta=0.5)
HYBRID = dict(word=True, char=True, emb=True, meta=True, w_meta=0.5, w_emb=1.0)
RULES_ALL = ("severity_floor", "non_issue", "store_routing")


def load_abc_params():
    p = RESULTS / "abc_results.json"
    if not p.exists():
        return {}
    r = json.loads(p.read_text(encoding="utf-8"))["experiments"]
    return {k: v.get("params") for k, v in r.items()}


def run(name, config, tr, va, E_tr, E_va, rules=None, store=None, keep=None):
    use_emb = config["features"].get("emb", False)
    with Timer() as tf:
        clf = VoSClassifier(config).fit(tr, load_taxonomy(), E_tr if use_emb else None)
    with Timer() as tp:
        pred = clf.predict(va, E_va if use_emb else None, rules=rules)
    m = eval_slices(va, pred, tr)
    viol = policy_violations(pred, load_taxonomy(), va.store_known.to_numpy())
    if store is not None:
        store[name] = {"config": config, "rules": list(rules) if rules is not None else config["policy"], "metrics": m,
                       "fit_s": tf.s, "predict_s": tp.s, "policy_violations": viol, "n_features": clf.n_features}
    a = m["all"]
    print(f"{name:55s} cls={a['classification_score']:.4f} iss={a['issue_macro_f1']:.4f} sev={a['severity_weighted_f1']:.4f} "
          f"act={a['actionable_f1']:.4f} all3={a['all_three_correct']:.3f} hiRec={a['high_or_critical_recall']:.3f} "
          f"crit={a['critical_recall']:.2f} dedup={m['dedup']['classification_score']:.4f} viol={viol}", flush=True)
    if keep is not None:
        keep[name] = (clf, pred)
    return clf, pred


def main() -> None:
    df = load_prepared()
    tax = load_taxonomy()
    sp = splits(df)
    tr, va = sp["main"]
    emb = EmbStore(EMB_TAG)
    E_tr, E_va = emb.get(tr.feedback_id), emb.get(va.feedback_id)
    abc = load_abc_params()
    out = {}
    keep = {}

    # pick C values for the TF-IDF and hybrid SVMs from experiment A/C inner-CV (fallback 0.3)
    pa = abc.get("A_word+char+meta|svm") or {}
    pc = abc.get("C_hybrid|svm") or {}
    Ca = {t: (pa.get(t) or {}).get("C", 0.3) for t in ("issue", "severity", "actionable")}
    Cc = {t: (pc.get(t) or {}).get("C", 0.3) for t in ("issue", "severity", "actionable")}
    wc = (pc.get("issue") or {}).get("w_emb") or 1.0
    H = dict(HYBRID, w_emb=wc)
    print("C (tfidf)", Ca, "C (hybrid)", Cc, "w_emb", wc)

    # ---------------- D: before / after rules, one rule at a time --------------------------------------------
    base = cfg(TFIDF, Ca["issue"], Ca["severity"], Ca["actionable"])
    run("D0 tfidf direct, no rules", base, tr, va, E_tr, E_va, rules=[], store=out, keep=keep)
    for r in ("severity_floor", "non_issue", "store_routing", "critical_harm"):
        run(f"D1 tfidf direct + {r}", base, tr, va, E_tr, E_va, rules=[r], store=out)
    run("D2 tfidf direct + all rules", base, tr, va, E_tr, E_va, rules=list(RULES_ALL), store=out, keep=keep)
    run("D2 tfidf direct + all rules + critical_harm", base, tr, va, E_tr, E_va, rules=list(RULES_ALL) + ["critical_harm"], store=out)
    # decomposed targets (use the taxonomy floor + routing structure inside the model)
    dec = cfg(TFIDF, Ca["issue"], Ca["severity"], Ca["actionable"], "decomposed", "decomposed")
    run("D3 tfidf decomposed sev+act + all rules", dec, tr, va, E_tr, E_va, rules=list(RULES_ALL), store=out, keep=keep)
    run("D3 tfidf decomposed sev+act + rules + critical_harm", dec, tr, va, E_tr, E_va, rules=list(RULES_ALL) + ["critical_harm"], store=out)
    dec_s = cfg(TFIDF, Ca["issue"], Ca["severity"], Ca["actionable"], "decomposed", "direct")
    run("D3 tfidf decomposed sev only + all rules", dec_s, tr, va, E_tr, E_va, rules=list(RULES_ALL), store=out)
    dec_a = cfg(TFIDF, Ca["issue"], Ca["severity"], Ca["actionable"], "direct", "decomposed")
    run("D3 tfidf decomposed act only + all rules", dec_a, tr, va, E_tr, E_va, rules=list(RULES_ALL), store=out)
    # same with hybrid features
    hb = cfg(H, Cc["issue"], Cc["severity"], Cc["actionable"])
    run("D4 hybrid direct, no rules", hb, tr, va, E_tr, E_va, rules=[], store=out)
    run("D4 hybrid direct + all rules", hb, tr, va, E_tr, E_va, rules=list(RULES_ALL), store=out)
    hd = cfg(H, Cc["issue"], Cc["severity"], Cc["actionable"], "decomposed", "decomposed")
    run("D5 hybrid decomposed sev+act + all rules", hd, tr, va, E_tr, E_va, rules=list(RULES_ALL), store=out, keep=keep)
    # embeddings-only with rules (Indic-E5 + linear head)
    eb = cfg(dict(word=False, char=False, emb=True, meta=True, w_meta=0.5), 1.0, 1.0, 1.0, "decomposed", "decomposed", model="lr")
    eb["issue"]["C"] = eb["severity"]["C"] = eb["actionable"]["C"] = 30.0
    run("D6 e5+meta LR decomposed + all rules", eb, tr, va, E_tr, E_va, rules=list(RULES_ALL), store=out, keep=keep)
    # mixed: issue from hybrid, severity/actionable from tfidf decomposed
    clf_t, pred_t = keep["D3 tfidf decomposed sev+act + all rules"]
    clf_h, pred_h = keep["D5 hybrid decomposed sev+act + all rules"]

    # ---------------- E: confidence-based hybrid --------------------------------------------------------------
    # Thresholds chosen on TRAINING-side out-of-fold margins (inner CV), never on validation.
    from sklearn.model_selection import GroupKFold
    margins, correct = [], []
    for a, b in GroupKFold(n_splits=3).split(tr, groups=tr.dup_group):
        c = VoSClassifier(dec).fit(tr.iloc[a], tax)
        p = c.predict(tr.iloc[b])
        margins.append(p.issue_margin.to_numpy())
        correct.append(p.issue_type_id.to_numpy() == tr.iloc[b].issue_type_id.to_numpy())
    margins, correct = np.concatenate(margins), np.concatenate(correct)
    qs = {}
    for q in (0.1, 0.2, 0.3, 0.4, 0.5):
        thr = float(np.quantile(margins, q))
        qs[q] = {"threshold": thr, "oof_acc_below": float(correct[margins < thr].mean()), "oof_acc_above": float(correct[margins >= thr].mean())}
    out["E_oof_margin_quantiles"] = qs
    print("E oof margin quantiles", json.dumps(qs))
    for q, d in qs.items():
        unsure = (pred_t.issue_margin < d["threshold"]).to_numpy()
        mix = pred_t.copy()
        for col in ("issue_type_id", "severity", "actionable"):
            mix.loc[unsure, col] = pred_h.loc[unsure, col]
        mix = apply_policy(mix, tax, va.store_known.to_numpy(), va.text, list(RULES_ALL))
        m = eval_slices(va, mix, tr)
        out[f"E route bottom {int(q*100)}% margin -> hybrid"] = {"metrics": m, "frac_embedded": float(unsure.mean()), "threshold": d["threshold"]}
        a = m["all"]
        print(f"E q={q:.1f} embedded={unsure.mean():.2%} cls={a['classification_score']:.4f} iss={a['issue_macro_f1']:.4f} "
              f"sev={a['severity_weighted_f1']:.4f} act={a['actionable_f1']:.4f} all3={a['all_three_correct']:.3f}", flush=True)
    # per-target mix: issue from hybrid, sev/act from tfidf (rules re-applied)
    mix = pred_t.copy()
    mix["issue_type_id"] = pred_h.issue_type_id
    mix = apply_policy(mix, tax, va.store_known.to_numpy(), va.text, list(RULES_ALL))
    m = eval_slices(va, mix, tr)
    out["E per-target: issue=hybrid, sev/act=tfidf decomposed"] = {"metrics": m}
    print("E per-target mix", round(m["all"]["classification_score"], 4))

    # ---------------- rolling chronological folds for main candidates -----------------------------------------
    roll = {}
    cands = {"tfidf_direct_norules": (base, []), "tfidf_direct_rules": (base, list(RULES_ALL)),
             "tfidf_decomposed_rules": (dec, list(RULES_ALL)), "hybrid_decomposed_rules": (hd, list(RULES_ALL)),
             "e5_lr_decomposed_rules": (eb, list(RULES_ALL))}
    for fold, (ftr, fva) in sp.items():
        if fold == "main":
            continue
        e_tr, e_va = emb.get(ftr.feedback_id), emb.get(fva.feedback_id)
        for cn, (c, r) in cands.items():
            st = {}
            run(f"ROLL {fold} {cn}", c, ftr, fva, e_tr, e_va, rules=r, store=st)
            roll.setdefault(cn, {})[fold] = st[f"ROLL {fold} {cn}"]["metrics"]["all"]
    out["rolling"] = roll

    # ---------------- detailed per-class tables for the best TF-IDF and hybrid configs -------------------------
    for nm, (clf, pred) in (("tfidf_decomposed_rules", keep["D3 tfidf decomposed sev+act + all rules"]),
                            ("hybrid_decomposed_rules", keep["D5 hybrid decomposed sev+act + all rules"]),
                            ("e5_lr_decomposed_rules", keep["D6 e5+meta LR decomposed + all rules"]),
                            ("tfidf_direct_norules", keep["D0 tfidf direct, no rules"])):
        per_class_table(va.issue_type_id, pred.issue_type_id, ISSUE_TYPES).to_csv(RESULTS / f"per_class_issue_{nm}.csv", index=False)
        confusion(va.issue_type_id, pred.issue_type_id, ISSUE_TYPES).to_csv(RESULTS / f"confusion_issue_{nm}.csv")
        confusion(va.severity, pred.severity, SEVERITIES).to_csv(RESULTS / f"confusion_severity_{nm}.csv")
        confusion(va.actionable.astype(int), pred.actionable, [0, 1]).to_csv(RESULTS / f"confusion_actionable_{nm}.csv")
        pred.assign(feedback_id=va.feedback_id, text=va.text, lang=va.lang, channel=va.channel, store_known=va.store_known,
                    true_issue=va.issue_type_id, true_sev=va.severity, true_act=va.actionable.astype(int)).to_csv(
            RESULTS / "val_predictions" / f"DE_{nm}.csv", index=False)
    jdump(out, RESULTS / "de_results.json")


if __name__ == "__main__":
    main()
