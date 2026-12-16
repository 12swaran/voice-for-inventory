"""Train the FINAL selected engine on ALL 3,000 official labels and save every artefact needed to classify without retraining.

    python FULL_CODE/train_final.py --data data

Writes to FULL_CODE/trained_models/:
* vos_tfidf_v1.joblib: the complete engine. Contains the vectorisers, the SVMs, the policy config and the bundled store
  master, taxonomy and calendar.
* vos_tfidf_v1.sha256: checksum of the model file.
* components/: the same pieces as separate files, for inspection or integration:
  - word_tfidf_vectorizer.joblib, char_tfidf_vectorizer.joblib
  - issue_type_svm.joblib, severity_svm.joblib, actionable_specificity_svm.joblib
  - asset_store_master.csv, asset_taxonomy.csv, asset_week_calendar.csv
  - preprocessing.json (text cleaning, feature blocks, rules and regexes)
  - model_card.json
* model_card.json: training metadata (label hash, counts, versions, config, training time).

Only data/feedback_labels_train.csv is used as labels. The independent AI reference labels are never read here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vos_classifier.pipeline import FINAL_CONFIG, ClassifierPipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE.parent / "data"))
    ap.add_argument("--out", default=str(HERE / "trained_models"))
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t = time.perf_counter()
    pipe = ClassifierPipeline.train(data, FINAL_CONFIG)
    print(f"trained on {pipe.meta['n_train']} official labels (weeks {pipe.meta['train_weeks']}) in {time.perf_counter() - t:.1f}s; "
          f"{pipe.meta['n_features']} features")
    mp = out / "vos_tfidf_v1.joblib"
    pipe.save(mp)
    sha = hashlib.sha256(mp.read_bytes()).hexdigest()
    (out / "vos_tfidf_v1.sha256").write_text(f"{sha}  {mp.name}\n")
    files = pipe.export_components(out / "components")
    card = dict(pipe.meta, model_file=mp.name, model_sha256=sha, model_size_mb=round(mp.stat().st_size / 2**20, 2),
                components={k: round(v / 2**20, 3) for k, v in files.items()})
    (out / "model_card.json").write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
    print(f"saved {mp} ({card['model_size_mb']} MB, sha256 {sha[:16]}...) + {len(files)} component files")

    # round-trip check: reload and classify a few labelled rows, must equal the in-memory predictions
    fb = pd.read_csv(data / "feedback.csv", dtype={"store_id": str}).head(500)
    p1 = pipe.classify(fb)
    p2 = ClassifierPipeline.load(mp).classify(fb)
    same = p1[["issue_type_id", "severity", "actionable"]].equals(p2[["issue_type_id", "severity", "actionable"]])
    print("reload round-trip identical:", same)
    if not same:
        raise SystemExit("saved model does not reproduce in-memory predictions")


if __name__ == "__main__":
    main()
