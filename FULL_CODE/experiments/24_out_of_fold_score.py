"""Official evaluator on out-of-fold predictions for all 3,000 public labels.

    python FULL_CODE/experiments/24_out_of_fold_score.py     ->  FULL_CODE/docs/evidence/score_oof.json

The submitted predictions score 1.0 on these labels because the model was trained on them. Here every row is predicted by a
model that saw neither that row nor any row with the same text (5 groups). The flags file is the submitted one. The evaluator
looks up the issue type of every record a flag cites, so the unlabelled rows keep their submitted predictions; they are not scored.
The committed model itself is trained on all labels, so this measures the method, not that exact file.
"""
from __future__ import annotations

from validation import DATA, EVIDENCE, FINAL_CONFIG, LABELS, ROOT, labelled_frame, official_evaluator, out_of_fold, save  # isort: skip

import pandas as pd

df, tax = labelled_frame()
oof = out_of_fold(df, tax, FINAL_CONFIG)[LABELS].assign(feedback_id=df.feedback_id)
submitted = pd.read_csv(ROOT / "submission" / "R5_predictions.csv")
full = pd.concat([submitted[~submitted.feedback_id.isin(oof.feedback_id)], oof], ignore_index=True)
tmp = EVIDENCE / "oof.tmp.json"
try:
    ev = official_evaluator(full, DATA / "feedback_labels_train.csv", tmp, ROOT / "submission" / "R5_emerging_flags.csv")
finally:
    tmp.unlink(missing_ok=True)
ev["what"] = "Out-of-fold: 5 groups of identical texts, each predicted by a model trained on the other groups"
ev["labelled_rows"] = len(df)
save("score_oof.json", ev)
print({k: v for k, v in ev.items() if not isinstance(v, (list, dict))}, ev["precision_statement"])
