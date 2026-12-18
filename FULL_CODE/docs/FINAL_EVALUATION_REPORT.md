# Final evaluation report: Voice-of-Store classification engine (handover)

> **Historical report, kept as evidence.** It describes classifier v1.1 and the first detector study. The current classifier (v1.2) reads only the customer's side of call transcripts, so its numbers differ: see [`evidence/validation.json`](evidence/validation.json) and [`evidence/detector_simulation.json`](evidence/detector_simulation.json). The detector settings did not change. Measurement files named below are in [`evidence/previous_model/`](evidence/previous_model/). Files listed under "not shipped" at the end exist only in the research workspace.

**Selected engine:** TF-IDF (word + character n-grams + metadata) → linear SVMs → official policy rules.
**Engine version:** 1.1.0. **Model:** `FULL_CODE/trained_models/vos_tfidf_v1.joblib` (6.97 MB, sha256 `53e73387…6e11e9`).
**Training data:** all 3,000 official labels (weeks 1–13); no other labels.
**Runtime:** CPU only, fully offline, no Hugging Face packages imported.

All numbers below were measured, and each comes from a result file named in that section. Official-label results and
independent AI-reference **estimates** are kept separate throughout. Nothing here is a hidden-test score.

| | Official validation (train w1–10 → score w11–13, n=734) | Rolling-fold mean (4 chronological folds) | Independent AI-reference estimate (w14–26, n=420) |
|---|---|---|---|
| **Classification score** | **0.943** (official `evaluate.py`: 0.942998) | **0.923** | **0.909** |
| All three labels correct | 0.883 | 0.847 | 0.829 |
| High-or-critical recall | **0.919** | 0.898 | 0.910 |
| Critical recall | 0.818 (9 / 11) | 0.867 pooled (26 / 30) | 0.200 (1 / 5) |

Source: `evidence/previous_model/handover_checks.json` (experiment 17).

---

## 1. What changed during the handover checks (v1.0 → v1.1)

The handover checks found one real weakness: **recall of high and critical severity**. On official validation, v1.0
caught only 5 of 11 critical complaints. Its harm keyword rule also fired on substrings inside unrelated words.
Following the brief, I fixed this inside the selected TF-IDF engine. **No further Hugging Face experiments were run**,
for two reasons. First, the hybrid misses the same critical cases (0 / 5 critical on the independent sample, the same as
TF-IDF v1.0). Second, the fix below closes the hybrid's severity-recall advantage.

| Change | How it was chosen (official labels only) | Effect |
|---|---|---|
| Harm rule anchored at word starts (`\b`), with short cues matched as whole words | Exp. 16. Decision rule fixed before running: adopt only if the fold-mean score is ≥ v1.0 and critical recall is not lower | Critical precision 0.74 → 1.00 (fold mean); the fold-mean score rises |
| Two README-defined critical cases: undeclared allergen (IT18 + "allerg…"), physical assault (IT04 + grab/push/hit cue) | Exp. 16 (same rule) | Fold-mean critical recall 0.70 → 0.86; main split 5 / 11 → 8 / 11 |
| Severity SVM `class_weight="balanced"` + `high_bias=0.2` (decision shift towards high/critical) | Exp. 18: **nested** GroupKFold inside each outer fold, adoption rule fixed in advance. Exp. 18b re-ran the same selection on all 3,000 labels | High-or-critical recall improved on **4 of 4** folds (fold mean 0.863 → 0.898). Score change −0.001 in the nested test; the final config scores +0.002 on the fold mean |

Issue-type and actionable predictions did not change (0 of 39,769 rows differ from v1.0). Only severity changed, on 594
rows. Of those, 108 rows dropped from v1.0 `critical` to `high`; none of them contains a word-anchored v1.1 harm cue.
The other 486 changed rows were raised (low/medium → high, or → critical).

**Disclosure.** The harm cue words were picked by reading training-week critical rows. The v1.1 choices were judged on the
same 4 official folds used to report results, so the fold numbers are slightly optimistic. The independent sample played
no part in any decision. The hybrid comparison below uses the **v1.0 rules for the hybrid**: it was not re-tuned with the
v1.1 changes, per the instruction to stop Hugging Face work.

## 2. Leakage checks (results: `evidence/previous_model/handover_checks.json` → `A_leakage`)

| Check | Result |
|---|---|
| Labels exist only for weeks 1–13; weeks 14–26 have none | ✅ 3,000 labels, weeks 1–13, 0 labelled rows in weeks 14–26 |
| Train/validation split by **time**, no id or week overlap | ✅ main and 3 rolling folds: id overlap 0, week overlap 0 |
| Vectorisers and models fitted on training rows only | ✅ `FeatureBuilder.fit(train)`; validation rows are only transformed; no unlabelled-text (transductive) fitting |
| Hyperparameters chosen without touching validation weeks | ✅ GroupKFold inner CV on training weeks, with groups = duplicate-text groups |
| Exact-duplicate texts across train/validation | 34 of 734 validation texts also appear in training (every copy has the identical label). Score with them removed: **0.9415** vs 0.943, so negligible |
| Near-duplicates (char TF-IDF cosine to the nearest training row, vectoriser fitted on training only) | On the 618 "novel" rows (similarity < 0.8) the score is **0.936** vs 0.943 overall. Accuracy rises with similarity as expected, with no cliff |
| Label scramble test | ✅ Shuffling validation labels leaves predictions byte-identical, so labels never reach prediction |
| Model inputs | Text TF-IDF + channel, rating, length bins and store-known flags. **Not used:** feedback_id, dates/weeks, raw store_id value, store attributes, any label |
| No taxonomy ids written in the texts | ✅ 0 texts contain an `IT`/`NI` code |
| Independent AI labels never used for training/tuning | ✅ The sha256 is unchanged. Only scoring scripts (08, 11, 13, 16, 17) read the file; no training code does |

## 3. Performance by language

### Official validation, main split (train w1–10 → score w11–13)

| Language | n | Classification score (95% CI) | Issue macro-F1 | Severity wF1 | Actionable F1 | All 3 correct | High/critical recall |
|---|---|---|---|---|---|---|---|
| English | 344 | **0.958** (0.932–0.971) | 0.940 | 0.968 | 0.984 | 0.913 | 0.949 |
| Hinglish | 221 | **0.960** (0.932–0.978) | 0.944 | 0.959 | 0.992 | 0.923 | 0.909 |
| Tamil (romanised) | 79 | **0.854** (0.818–0.917) | 0.772 | 0.913 | 0.959 | 0.759 | 0.889 |
| Marathi (romanised) | 90 | **0.887** (0.839–0.931) | 0.856 | 0.887 | 0.949 | 0.778 | 0.867 |

### Mean over the 4 official chronological folds (total n = 2,209)

| Language | n (pooled) | Classification score | All 3 correct | High/critical recall |
|---|---|---|---|---|
| English | 991 | 0.938 | 0.877 | 0.921 |
| Hinglish | 691 | 0.931 | 0.882 | 0.903 |
| Tamil | 259 | 0.870 | 0.752 | 0.870 |
| Marathi | 268 | 0.853 | 0.739 | 0.770 |

### Independent AI-reference estimate (420 rows, weeks 14–26; not official ground truth)

| Language | n | Classification (estimate) | All 3 agree | High/critical recall |
|---|---|---|---|---|
| English | 170 | 0.963 | 0.900 | 0.933 |
| Hinglish | 127 | 0.918 | 0.819 | 0.947 |
| Tamil | 58 | 0.826 | 0.724 | 0.875 |
| Marathi | 65 | 0.856 | 0.754 | 0.800 |

**Reading.** English and Hinglish are at about 0.93–0.96. Tamil and Marathi are 0.07–0.10 lower in every view, because
they have 3.6–4.1× fewer training rows (379 Tamil and 328 Marathi labels vs 1,361 English) and use varied romanised
spellings. The hybrid does not close this gap: on the independent sample the hybrid scores 0.826 on Tamil and 0.869 on
Marathi, vs 0.826 and 0.859 for TF-IDF v1.0. **This is the main residual weakness.** The cheapest fix is more labelled Tamil and Marathi data, plus
human review of low-margin rows (see §8).

## 4. Recall of high and critical severity complaints

| | Official main (n=734) | Pooled over 4 folds | Independent estimate (n=420) |
|---|---|---|---|
| High: caught / true | 115 / 125 (**0.920**) | 349 / 389 (0.897) | 58 / 62 (0.935) |
| Critical: caught / true | 9 / 11 (**0.818**) | 26 / 30 (0.867) | 1 / 5 (0.200) |
| High-or-critical recall | **0.919** | **0.900** | 0.910 |
| High-or-critical precision | 0.912 | – | 0.847 |
| v1.0 high-or-critical recall (same data) | 0.875 | 0.864 (fold mean 0.863) | 0.881 |
| Hybrid (v1.0 rules) high-or-critical recall | 0.904 | fold mean 0.900 | – |

**Official main-split confusion** (rows = true, columns = predicted):

| | low | medium | high | critical |
|---|---|---|---|---|
| **low** | 390 | 11 | 8 | 0 |
| **medium** | 3 | 182 | 3 | 1 |
| **high** | 7 | 3 | 115 | 0 |
| **critical** | 1 | 0 | 1 | 9 |

- **Trade-off:** recall went up and high/critical precision went down a little (0.960 → 0.912 on the main split), so more
  rows are escalated. For a safety-oriented triage queue, a false escalation costs less than a missed one.
- **Remaining high/critical misses on the main split (11):** most are *issue-type* errors that carry severity with them.
  Examples: a mouse in the bakery classified as produce quality; abusive staff classified as staff-shortage. A few are
  under-graded IT14/IT24/IT27 rows.
- **The critical estimate on the independent sample (1 / 5) is weak, but it is a small and partly ambiguous sample.** Two
  of the five are Marathi/Tamil "glass in flour/sugar cut my child's mouth" tickets where the engine also gets the issue
  type wrong. One is an undeclared cashew with no reaction, which the labeller marked ambiguous. The hybrid caught **0 / 5**
  of these, so this is not a reason to switch to Hugging Face. These rows are in `independent_eval/human_review_queue.csv`.

## 5. Final model, retrained on all 3,000 labels (`FULL_CODE/train_final.py`)

- Trained in **22.6 s** on 3,000 labels (weeks 1–13), with 45,220 features. Label file sha256 `4fee369d…8ef14` is recorded in the model card.
- **Reload round-trip** gives identical predictions. The process is deterministic (liblinear, `random_state=0`).
- **Saved artefacts** in `FULL_CODE/trained_models/`:

| File | Content |
|---|---|
| `vos_tfidf_v1.joblib` (6.97 MB) + `.sha256` | **The engine**: vectorisers + 3 SVMs + policy config + bundled store master / taxonomy / week calendar + review threshold |
| `model_card.json` | Config, training data hash, label counts, package versions, component sizes |
| `components/word_tfidf_vectorizer.joblib`, `char_tfidf_vectorizer.joblib` | Fitted TF-IDF vectorisers (23,252 word and 21,949 char features) |
| `components/issue_type_svm.joblib`, `severity_svm.joblib`, `actionable_specificity_svm.joblib` | Fitted classifiers |
| `components/preprocessing.json` | Text cleaning, feature blocks and weights, meta-feature names, policy rule list and parameters |
| `components/asset_*.csv` | Bundled reference tables, so the engine runs without the data folder |

The components are for inspection and portability. The single `.joblib` is what the code loads.

## 6. Predictions for all 39,769 records (`submission/R5_predictions.csv`)

- **Columns** match the README format exactly: `feedback_id, issue_type_id, severity, actionable`.
- **Checks:** 39,769 rows, unique ids, every id from `feedback.csv`, valid codes only. This was verified by
  `FULL_CODE/tests/test_engine_offline.py`, which also confirms the file equals a fresh `classify()` of the committed model.
- **Severity mix:** low 23,184 · medium 10,110 · high 6,164 · critical 311. **Actionable:** 22,882 yes / 16,887 no.
- **Rule checks:** no row is below its policy severity floor, all non-issues are low and not actionable, and no
  store-dependent issue without an identifiable store is marked actionable.
- **Flags file:** `submission/R5_emerging_flags.csv` belongs to the emerging-issue detector workstream. That workstream
  replaced `detect.py` (now `FULL_CODE/emerging/`) and rewrote the flags file after this classifier handover. Its detector
  loads this same committed v1.1 model (`emerging/engine.py`). I made no claims about the new flags here; see the
  detector's own report.
- **Earlier detector diff mismatch (resolved, old detector):** the `detect.py --as-of 2026-05-24` vs submission diff that
  failed earlier was a CRLF line-ending difference only. After stripping `\r`, and with `pandas.equals`, the two were identical.

## 7. Reusable classification function (no retraining)

```python
import sys; sys.path.insert(0, "FULL_CODE")
from vos_classifier import classify_feedback, load_engine

preds = classify_feedback(df)                 # DataFrame: `text` required; feedback_id, channel, created_at, store_id, rating optional
preds = classify_feedback(["Bread was mouldy at the Kothrud store", "app payment fail aachu"])   # or a list of texts
eng = load_engine()                           # cached; ~1 s load
eng.classify_text("cashier grabbed my hand", channel="call_centre_ticket")
preds = eng.classify(df, data_dir="data")     # optional: re-read store master / taxonomy from a (possibly disguised) folder
```

**Output columns:**
- `feedback_id, issue_type_id, issue_type_name, severity, actionable, owner_function`
- `issue_margin` (top-1 minus top-2 SVM score; a ranking score, *not* a probability)
- `needs_review` (margin < 0.539, see below)
- `lang`
- `store_id_original, store_id_inferred, store_source, store_evidence_ok`

**`needs_review` threshold.** On official validation (weights from weeks 1–10), the threshold is the 20th percentile of the margin. The flagged 20% of rows held **92% of all issue-type errors**: issue accuracy is 0.69 when flagged vs 0.99 when not.

**Usage.**
- Runnable example: `FULL_CODE/examples/classify_new_feedback.py [--csv new.csv --out preds.csv]`.
- To retrain only when labels change: `python FULL_CODE/train_final.py --data data`.

## 8. CPU performance

**Isolated benchmark** (`evidence/previous_model/cpu_benchmark.json`; laptop Intel 13th-gen CPU, 16 logical CPUs, 16 GB RAM, Windows 11, no GPU):

| Task | Time | Throughput | Peak RAM |
|---|---|---|---|
| Load model | 0.6–1.1 s | – | – |
| Classify 1,000 rows | 1.0 s | ~990 rows/s | 206 MB |
| Classify all 39,769 rows | **38.4 s** (v1.0); v1.1 estimated **37.4 s** | ~1,035 rows/s | **715 MB** |
| Single record (`classify_text`) | median 25 ms, p90 31 ms | – | – |
| Retrain on 3,000 labels | 22.6 s | – | – |
| Weekly detector run (old detector, incl. v1.1 classification) | ≤ 45 s isolated; 71.8 s max under load | – | ≤ 720 MB |

**v1.1 speed.** The rule changes were measured against v1.0 by interleaving both models on the same 10,000 rows (3 reps,
same process). v1.1/v1.0 time ratio = **0.97**, so v1.1 is not slower; only rule candidates are regex-scanned. This run was
on battery with another workload (detector simulations) using 45–57% CPU. In that state the full 39,769 rows took 63 s
(`evidence/previous_model/cpu_benchmark_v1.1.json`). That number is reported but is not the headline.

**Reference: Hugging Face cost.** Indic-E5 INT8 runs at 69–100 rows/s (8–15 min for all rows); FP32 at 32 rows/s. The
TF-IDF engine is about **14–23× faster** and needs no 50–180 MB model download.

## 9. Offline operation (`FULL_CODE/tests/test_engine_offline.py`, 16 / 16 checks passed)

The test disables sockets for the whole process before importing anything, then:
- loads the model and verifies its sha256;
- classifies list, text-only and full-schema inputs, and all 39,769 rows;
- checks rules, determinism and a disguised copy of the data (new ids, dates +5 weeks, separate data folder, all identical);
- checks the submission file;
- asserts that **no** `onnxruntime`, `tokenizers`, `huggingface_hub`, `transformers` or `torch` module was imported.

Runtime dependencies are now split out:
- `FULL_CODE/requirements-runtime.txt`: numpy, pandas, scikit-learn **==1.10.0** (the pickle is pinned to it), scipy, joblib, rapidfuzz, psutil.
- `FULL_CODE/requirements-experiments.txt`: the Hugging Face stack, needed only to reproduce the comparison.

## 10. Hugging Face results preserved for the judges

`presentation/hugging_face_experiments/` holds the raw result files of every E5 / hybrid experiment, copied unchanged
(A/B/C, D/E, prefix and quantisation variants, CPU benchmark, independent evaluation, validation predictions, embedding
run metadata). It also has 5 summary tables and a README with the conclusions.

| | Official main | Fold mean | Independent estimate | Full-run CPU |
|---|---|---|---|---|
| E5 alone (best) | 0.797 | – | 0.786–0.790 | 8–15 min |
| Hybrid + rules (v1.0 rules) | 0.943 | 0.927 | 0.908 | 38 s + 8–15 min |
| **TF-IDF + rules v1.1 (selected)** | **0.943** | **0.923** | **0.909** | **~37 s** |

One more reproducibility finding for the slides: INT8 E5 embeddings of the same text differ slightly depending on batch
composition (0 of 3,000 bit-identical; mean cosine 0.995, min 0.966). The TF-IDF engine is fully deterministic.

## 11. Known limitations and recommended human review

1. **Tamil / Marathi** are 0.07–0.10 below English / Hinglish. Collect more labelled rows; route `needs_review` rows to a reviewer.
2. **Critical severity** is rare (41 of 3,000 labels). Recall is good on official data (0.82–0.87). On the AI-reference
   sample the misses are mostly issue-type errors on child-injury tickets in Tamil / Marathi. Recommended: send every
   `severity in {high, critical}` row and every `needs_review` row from IT14–IT18 to the safety owner.
3. `issue_margin` is not a calibrated probability.
4. scikit-learn is pinned to 1.10.0 for the pickle. `detect.py` and the emerging-issue engine retrain from the labels
   (22 s) if the pickle cannot be loaded.
5. The independent numbers come from **AI-generated reference labels** (98 rows queued for human review in
   `independent_eval/human_review_queue.csv`). They are estimates, not hidden-test accuracy.

## 12. Competition-rule compliance

| Rule | Status |
|---|---|
| Free / open-source only, no paid APIs | ✅ scikit-learn stack only; Hugging Face model (MIT) used only in experiments |
| CPU only, no CUDA assumed | ✅ |
| Trained only on official labels | ✅ `feedback_labels_train.csv` (sha256 in model card) |
| No hard-coded ids or dates (disguised data) | ✅ disguised-data test identical |
| Detector ≤ 600 s per weekly run | ✅ ≤ 72 s for the old detector, even under load (the new detector is measured by its own workstream) |
| Submission format | ✅ README checklist passed |
| Original files untouched | ✅ The official `evaluate.py` used unmodified (0.942998 reproduced) |

## 13. Files to integrate

```
FULL_CODE/vos_classifier/            engine package (pipeline.py = interface, policy.py = rules v1.1)
FULL_CODE/trained_models/            vos_tfidf_v1.joblib (+ .sha256, model_card.json, components/)
FULL_CODE/train_final.py             retrain on all official labels
FULL_CODE/examples/classify_new_feedback.py
FULL_CODE/tests/test_engine_offline.py
FULL_CODE/requirements.txt (and -runtime, -experiments)
submission/R5_predictions.csv        39,769 rows (v1.1)
FINAL_EVALUATION_REPORT.md           this file
presentation/hugging_face_experiments/
evidence/previous_model/handover_checks.json, severity_rule_check.json, severity_recall_tfidf.json, cpu_benchmark_v1.1.json
```

Archived (not shipped): the research workspace holds the v1.0 model, pipeline and predictions for comparison.

## Files not shipped

- cpu_benchmark.json
- human_review_queue.csv
