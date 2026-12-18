"""Experiment D supplement: 'direct severity + decomposed actionable + rules' for TF-IDF and hybrid, on the main split
and all rolling folds (D3 showed decomposed severity hurt but decomposed actionable helped). Appends to de_results.json.

Run: python FULL_CODE/experiments/05b_final_candidates.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util  # noqa: E402

from common import RESULTS, EmbStore, jdump, load_prepared, splits  # noqa: E402

spec = importlib.util.spec_from_file_location("de", Path(__file__).resolve().parent / "05_experiments_de.py")
de = importlib.util.module_from_spec(spec)
spec.loader.exec_module(de)


def main() -> None:
    df = load_prepared()
    sp = splits(df)
    emb = EmbStore(de.EMB_TAG)
    res = json.loads((RESULTS / "de_results.json").read_text(encoding="utf-8"))
    abc = de.load_abc_params()
    pa, pc = abc["A_word+char+meta|svm"], abc["C_hybrid|svm"]
    H = dict(de.HYBRID, w_emb=pc["issue"]["w_emb"] or 1.0)
    cands = {
        "D7 tfidf direct sev + decomposed act + all rules": de.cfg(de.TFIDF, pa["issue"]["C"], pa["severity"]["C"], pa["actionable"]["C"], "direct", "decomposed"),
        "D8 hybrid direct sev + decomposed act + all rules": de.cfg(H, pc["issue"]["C"], pc["severity"]["C"], pc["actionable"]["C"], "direct", "decomposed"),
    }
    store, keep = {}, {}
    tr, va = sp["main"]
    for name, c in cands.items():
        de.run(name, c, tr, va, emb.get(tr.feedback_id), emb.get(va.feedback_id), rules=list(de.RULES_ALL), store=store, keep=keep)
    res.update(store)
    for fold, (ftr, fva) in sp.items():
        if fold == "main":
            continue
        for name, c in cands.items():
            st = {}
            short = "tfidf_directsev_decact_rules" if name.startswith("D7") else "hybrid_directsev_decact_rules"
            de.run(f"ROLL {fold} {short}", c, ftr, fva, emb.get(ftr.feedback_id), emb.get(fva.feedback_id), rules=list(de.RULES_ALL), store=st)
            res["rolling"].setdefault(short, {})[fold] = st[f"ROLL {fold} {short}"]["metrics"]["all"]
    from vos_classifier.metrics import (
        ISSUE_TYPES,
        SEVERITIES,
        confusion,
        per_class_table,
    )
    for name, short in (("D7 tfidf direct sev + decomposed act + all rules", "tfidf_directsev_decact_rules"),
                        ("D8 hybrid direct sev + decomposed act + all rules", "hybrid_directsev_decact_rules")):
        clf, pred = keep[name]
        per_class_table(va.issue_type_id, pred.issue_type_id, ISSUE_TYPES).to_csv(RESULTS / f"per_class_issue_{short}.csv", index=False)
        confusion(va.severity, pred.severity, SEVERITIES).to_csv(RESULTS / f"confusion_severity_{short}.csv")
        confusion(va.actionable.astype(int), pred.actionable, [0, 1]).to_csv(RESULTS / f"confusion_actionable_{short}.csv")
        confusion(va.issue_type_id, pred.issue_type_id, ISSUE_TYPES).to_csv(RESULTS / f"confusion_issue_{short}.csv")
        pred.assign(feedback_id=va.feedback_id, text=va.text, lang=va.lang, channel=va.channel, store_known=va.store_known,
                    true_issue=va.issue_type_id, true_sev=va.severity, true_act=va.actionable.astype(int)).to_csv(
            RESULTS / "val_predictions" / f"DE_{short}.csv", index=False)
    jdump(res, RESULTS / "de_results.json")
    print(json.dumps({k: {f: round(v[f]["classification_score"], 4) for f in v} for k, v in res["rolling"].items()}, indent=1))


if __name__ == "__main__":
    main()
