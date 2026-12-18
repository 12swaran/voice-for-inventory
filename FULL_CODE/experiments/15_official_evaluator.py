"""Score with the OFFICIAL evaluate.py (unmodified copy in pack/), honestly:

1. Validation-only official score: models trained on weeks 1-10, predictions for weeks 11-13 scored against a truth file that
   contains ONLY the weeks 11-13 official labels (so no training rows are scored). Rows outside the truth file are ignored
   by evaluate.py's inner join. The incident file is copied next to the truth so the scorer runs; lead score is not the focus.
2. Full submission files (R5_predictions.csv for all 39,769 rows from the model trained on all 3,000 labels). Scoring that on
   feedback_labels_train.csv is IN-SAMPLE (training rows) and is reported only as a format/sanity check.

Run: python FULL_CODE/experiments/15_official_evaluator.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, EmbStore, jdump, load_prepared, load_taxonomy, splits  # noqa: E402

from vos_classifier.model import VoSClassifier  # noqa: E402

PACK = ROOT / "pack"
TMP = ROOT / "work" / "official_eval"


def run_eval(pred_csv: Path, truth_csv: Path, flags_csv: Path | None, out_json: Path) -> dict:
    cmd = [sys.executable, str(PACK / "evaluate.py"), "--submission", str(pred_csv), "--truth", str(truth_csv),
           "--feedback", str(ROOT / "data" / "feedback.csv"), "--stores", str(ROOT / "data" / "store_master.csv"), "--out", str(out_json)]
    if flags_csv is not None:
        cmd += ["--flags", str(flags_csv)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-2000:])
        raise SystemExit("official evaluator failed")
    return json.loads(out_json.read_text())


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    df = load_prepared()
    tax = load_taxonomy()
    tr, va = splits(df)["main"]
    de = json.loads((RESULTS / "de_results.json").read_text(encoding="utf-8"))
    emb = EmbStore("onnx-int8_query")
    truth = pd.read_csv(ROOT / "data" / "feedback_labels_train.csv")
    vtruth = truth[truth.feedback_id.isin(va.feedback_id)]
    vt_path = TMP / "val_w11_13_truth.csv"
    vtruth.to_csv(vt_path, index=False)
    shutil.copy(ROOT / "data" / "emerging_incidents_train.csv", TMP / "val_w11_13_incidents.csv")
    empty_flags = TMP / "empty_flags.csv"
    empty_flags.write_text("as_of_week_start,store_id,issue_type_id,confidence,evidence_feedback_ids\n")

    out = {"NOTE": "classification part of the official evaluate.py on weeks 11-13 official labels (models trained on weeks 1-10 only). "
                   "Lead score is meaningless here (empty flags).", "validation_official": {}}
    import importlib.util
    spec = importlib.util.spec_from_file_location("baseline", PACK / "baseline" / "baseline.py")
    bl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bl)
    cands = {"BASELINE": None, "TFIDF_final_D7": de["D7 tfidf direct sev + decomposed act + all rules"],
             "HYBRID_final_D8": de["D8 hybrid direct sev + decomposed act + all rules"],
             "E5_only_D6": de["D6 e5+meta LR decomposed + all rules"], "TFIDF_norules_D0": de["D0 tfidf direct, no rules"]}
    for name, v in cands.items():
        if v is None:
            p = bl.label(va[["feedback_id", "text"]].copy(), tax.set_index("issue_type_id"))[["feedback_id", "issue_type_id", "severity", "actionable"]]
        else:
            use = v["config"]["features"].get("emb", False)
            clf = VoSClassifier(v["config"]).fit(tr, tax, emb.get(tr.feedback_id) if use else None)
            pp = clf.predict(va, emb.get(va.feedback_id) if use else None, rules=v["rules"])
            p = pp[["issue_type_id", "severity", "actionable"]].assign(feedback_id=va.feedback_id.values)[["feedback_id", "issue_type_id", "severity", "actionable"]]
        pc = TMP / f"pred_{name}.csv"
        p.to_csv(pc, index=False)
        r = run_eval(pc, vt_path, empty_flags, TMP / f"score_{name}.json")
        out["validation_official"][name] = {k: r.get(k) for k in ("classification", "issue_type_macro_f1", "severity_weighted_f1", "actionable_f1", "n_scored")
                                            if k in r} | {"raw_keys": sorted(r.keys())[:30]}
        print(name, {k: r.get(k) for k in ("classification", "issue_type_macro_f1", "severity_weighted_f1", "actionable_f1")}, flush=True)

    # full submission sanity check (IN-SAMPLE, format check only)
    sub = ROOT / "submission"
    if (sub / "R5_predictions.csv").exists():
        flags = sub / "R5_emerging_flags.csv"
        r = run_eval(sub / "R5_predictions.csv", ROOT / "data" / "feedback_labels_train.csv", flags if flags.exists() else empty_flags,
                     TMP / "score_full_submission_insample.json")
        out["full_submission_in_sample_sanity_check"] = {"WARNING": "scored on the 3,000 TRAINING labels the model was fitted on - not an accuracy estimate",
                                                         **{k: r.get(k) for k in ("primary_score", "classification", "lead_score", "issue_type_macro_f1",
                                                                                  "severity_weighted_f1", "actionable_f1", "flags_per_week", "incidents")}}
        print("full submission (in-sample sanity)", out["full_submission_in_sample_sanity_check"])
    jdump(out, RESULTS / "official_evaluator_results.json")


if __name__ == "__main__":
    main()
