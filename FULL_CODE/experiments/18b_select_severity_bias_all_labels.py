"""Pick the single production (class_weight, high_bias) for the severity SVM by the SAME nested rule as experiment 18, run on
all 3,000 official labels (GroupKFold(3) over duplicate-text groups). Also checks that VoSClassifier's `high_bias` config
reproduces experiment 18's score-shift predictions exactly.

Run: python FULL_CODE/experiments/18b_select_severity_bias_all_labels.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, jdump, load_prepared, load_taxonomy, splits  # noqa: E402
from vos_classifier.model import VoSClassifier  # noqa: E402

spec = importlib.util.spec_from_file_location("e18", Path(__file__).resolve().parent / "18_severity_recall_tfidf.py")
e18 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e18)


def main() -> None:
    df = load_prepared()
    tax = load_taxonomy()
    L = df[df.labelled]
    inner = {}
    for a, b in GroupKFold(n_splits=3).split(L, groups=L.dup_group):
        ta, tb = L.iloc[a], L.iloc[b]
        for cw in e18.CWS:
            clf = VoSClassifier(e18.cfg_for(cw)).fit(ta, tax)
            for d, p in e18.predict_all_deltas(clf, tb).items():
                inner.setdefault((cw, d), []).append(e18.metrics(e18.truth_of(tb), p))
    mean = {k: {m: float(np.mean([x[m] for x in v if x[m] is not None])) for m in v[0]} for k, v in inner.items()}
    ref = mean[(None, 0.0)]["classification_score"]
    ok = [k for k, v in mean.items() if v["classification_score"] >= ref - e18.TOL]
    pick = sorted(ok, key=lambda k: (-round(mean[k]["high_or_critical_recall"], 6), k[1], k[0] is not None))[0]
    for k in sorted(mean, key=lambda k: (str(k[0]), k[1])):
        v = mean[k]
        print(f"cw={str(k[0]):8s} delta={k[1]:.1f} cls={v['classification_score']:.4f} hiRec={v['high_or_critical_recall']:.3f} "
              f"crit={v['critical_recall']:.3f} sevF1={v['severity_weighted_f1']:.4f} {'OK' if k in ok else '  '}{' <= PICK' if k == pick else ''}")

    # equivalence check: config high_bias == experiment-18 score shift (main split)
    tr, va = splits(df)["main"]
    c = e18.cfg_for(pick[0])
    clf = VoSClassifier(c).fit(tr, tax)
    via18 = e18.predict_all_deltas(clf, va)[pick[1]]
    c2 = json.loads(json.dumps(c))
    c2["severity"]["high_bias"] = pick[1]
    clf.config = c2
    viacfg = clf.predict(va)
    same = bool((via18[["issue_type_id", "severity", "actionable"]].to_numpy() == viacfg[["issue_type_id", "severity", "actionable"]].to_numpy()).all())
    print("pick:", pick, "| config high_bias reproduces exp-18 predictions:", same)
    jdump({"inner_mean_all_labels": {f"{k[0]}|{k[1]}": v for k, v in mean.items()}, "pick": {"class_weight": pick[0], "high_bias": pick[1]},
           "config_equivalence_check": same}, RESULTS / "severity_bias_selection_all_labels.json")


if __name__ == "__main__":
    main()
