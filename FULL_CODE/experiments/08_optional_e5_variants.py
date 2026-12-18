"""Optional experiments: Indic-E5 prefix choice ("query: " / "passage: " / none) and quantisation (ONNX INT8 vs FP32).

Same main split (weeks 1-10 -> 11-13), same classifier settings as B_e5|svm and the final hybrid (D8) config.
Also evaluated on the independent AI-labelled sample (agreement estimates only; nothing is tuned on it).

Run: python FULL_CODE/experiments/08_optional_e5_variants.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RESULTS,
    ROOT,
    WORK,
    Timer,
    eval_slices,
    jdump,
    load_prepared,
    load_taxonomy,
    splits,
)

from vos_classifier.embed import E5Embedder  # noqa: E402
from vos_classifier.metrics import summarize  # noqa: E402
from vos_classifier.model import VoSClassifier  # noqa: E402

VARIANTS = {  # tag -> (backend, prefix)
    "onnx-int8_query": ("onnx-int8", "query: "),
    "onnx-int8_passage": ("onnx-int8", "passage: "),
    "onnx-int8_noprefix": ("onnx-int8", ""),
    "onnx-fp32_query": ("onnx-fp32", "query: "),
}


def cached(tag: str, ids) -> np.ndarray:
    X = np.load(WORK / f"emb_{tag}_labelled.npy")
    m = dict(zip(pd.read_csv(WORK / f"emb_{tag}_labelled_ids.csv").feedback_id, range(len(X))))
    return X[[m[i] for i in ids]]


def main() -> None:
    df = load_prepared()
    tax = load_taxonomy()
    tr, va = splits(df)["main"]
    L = df[df.labelled]
    ref = pd.read_csv(ROOT / "independent_eval" / "independent_test_labels.csv")
    S = df.set_index("feedback_id").loc[ref.feedback_id].reset_index()
    S.index = ref.index
    truth_S = ref.rename(columns={"ref_issue_type_id": "issue_type_id", "ref_severity": "severity", "ref_actionable": "actionable"})[
        ["issue_type_id", "severity", "actionable"]]
    de = json.loads((RESULTS / "de_results.json").read_text(encoding="utf-8"))
    hybrid_cfg = de["D8 hybrid direct sev + decomposed act + all rules"]["config"]
    e5_cfg = {"features": {"word": False, "char": False, "emb": True, "meta": False}, "policy": [], "calibrate": False,
              "issue": {"model": "svm", "C": 3.0, "class_weight": "balanced"},
              "severity": {"strategy": "direct", "model": "svm", "C": 3.0, "class_weight": None},
              "actionable": {"strategy": "direct", "model": "svm", "C": 3.0, "class_weight": None}}
    out = {}
    for tag, (backend, prefix) in VARIANTS.items():
        meta = json.loads((WORK / f"emb_{tag}_labelled.json").read_text())
        Etr, Eva, EL = cached(tag, tr.feedback_id), cached(tag, va.feedback_id), cached(tag, L.feedback_id)
        emb = E5Embedder(backend=backend, prefix=prefix)
        with Timer() as t:
            ES = emb.encode(S.text.tolist())
        r = {"embed_meta_labelled": meta, "embed_seconds_independent_420": round(t.s, 2)}
        for cname, cfg, rules in (("B_e5_svm_norules", e5_cfg, []), ("hybrid_final", hybrid_cfg, ["severity_floor", "non_issue", "store_routing"])):
            clf = VoSClassifier(json.loads(json.dumps(cfg))).fit(tr, tax, Etr)
            m = eval_slices(va, clf.predict(va, Eva, rules=rules), tr)["all"]
            clf2 = VoSClassifier(json.loads(json.dumps(cfg))).fit(L, tax, EL)
            p = clf2.predict(S, ES, rules=rules)[["issue_type_id", "severity", "actionable"]]
            s = summarize(truth_S, p.astype({"actionable": int}))
            r[cname] = {"official_val": {k: round(m[k], 4) for k in ("issue_macro_f1", "severity_weighted_f1", "actionable_f1",
                                                                      "classification_score", "all_three_correct")},
                        "independent_agreement": {k: round(s[k], 4) for k in ("issue_accuracy", "issue_macro_f1", "severity_weighted_f1",
                                                                               "actionable_f1", "classification_score", "all_three_correct")}}
            print(f"{tag:22s} {cname:18s} val_cls={m['classification_score']:.4f} val_all3={m['all_three_correct']:.3f} "
                  f"ind_cls={s['classification_score']:.3f} ind_all3={s['all_three_correct']:.3f}", flush=True)
        out[tag] = r
    # INT8 vs FP32 embedding similarity on labelled rows
    a, b = np.load(WORK / "emb_onnx-int8_query_labelled.npy"), np.load(WORK / "emb_onnx-fp32_query_labelled.npy")
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    out["int8_vs_fp32_cosine"] = {"mean": float(cos.mean()), "p05": float(np.quantile(cos, 0.05)), "min": float(cos.min())}
    print("int8 vs fp32 cosine", out["int8_vs_fp32_cosine"])
    jdump(out, RESULTS / "optional_e5_variants.json")


if __name__ == "__main__":
    main()
