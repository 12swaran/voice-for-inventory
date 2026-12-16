"""Experiment D supplement 2: does the optional `critical_harm` keyword rule help the final TF-IDF / hybrid configs?
Evaluated on the main split and all rolling folds (official labels only). The HARM regex in policy.py was written from the
README guideline before this test and is NOT edited based on any evaluation result (in particular not on the independent sample).

Run: python FULL_CODE/experiments/05c_critical_harm.py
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
    D7 = res["D7 tfidf direct sev + decomposed act + all rules"]["config"]
    D8 = res["D8 hybrid direct sev + decomposed act + all rules"]["config"]
    rules_h = list(de.RULES_ALL) + ["critical_harm"]
    summary = {}
    for fold, (tr, va) in sp.items():
        Etr, Eva = emb.get(tr.feedback_id), emb.get(va.feedback_id)
        for short, c in (("tfidf_final", D7), ("hybrid_final", D8)):
            for tag, rules in (("rules", list(de.RULES_ALL)), ("rules+harm", rules_h)):
                st = {}
                name = f"{fold} {short} {tag}"
                de.run(name, c, tr, va, Etr, Eva, rules=rules, store=st)
                a = st[name]["metrics"]["all"]
                summary.setdefault(f"{short} {tag}", {})[fold] = {k: a[k] for k in (
                    "classification_score", "severity_weighted_f1", "all_three_correct", "critical_recall", "high_or_critical_recall")}
                if fold == "main" and tag == "rules+harm":
                    res[f"D9 {short} + critical_harm"] = st[name]
    res["critical_harm_test"] = summary
    jdump(res, RESULTS / "de_results.json")
    print(json.dumps({k: {f: round(v["classification_score"], 4) for f, v in d.items()} for k, d in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
