# Audit — Trained Model Reuse and Dynamic Dataset Processing

**Audit date:** 2026-12-17  
**Repository:** `12swaran/voice-for-inventory` (`HEAD` before audit: `6747e87`)  
**Scope:** Static code/artefact inspection + isolated empirical execution (Tests 1–10 in `/tmp/vos_audit_tests`).  
**Preservation check:** Zero changes were made to the classifier, `H_final` detector, `original/` dataset, or `submission/` files.

---

## 1. Executive Audit Matrix

*(Allowed statuses: `PASS`, `FAIL`, `PARTIAL`, `NOT IMPLEMENTED`, `NOT TESTED`)*

| Requirement | Status | Implementation file | Test evidence | Remaining issue |
|---|---|---|---|---|
| 1.1 Saved trained TF-IDF classifier (`6.97 MB`) | PASS | `FULL_CODE/trained_models/vos_tfidf_v1.joblib`, `FULL_CODE/trained_models/vos_tfidf_v1.sha256` | Unpickled `ClassifierPipeline`; SHA-256 `53e7338707130e00bc5f8fdcb10e0795917e27ec674c09afad7bc3982b6e11e9` (`7,306,651` bytes) unchanged before/after Tests 1–10 | Requires `scikit-learn==1.10.0` (`FULL_CODE/requirements-runtime.txt`) for pickle compatibility |
| 1.2 Saved fitted TF-IDF word & char vectorisers | PASS | `FULL_CODE/trained_models/components/word_tfidf_vectorizer.joblib`, `char_tfidf_vectorizer.joblib` | Embedded in `vos_tfidf_v1.joblib` and exported separately (`23,252` word 1–2 gram terms; `21,949` char_wb 2–5 gram terms; `idf_=True`) | None |
| 1.3 All 3 classification models available (issue, severity, actionable) | PASS | `FULL_CODE/trained_models/components/issue_type_svm.joblib`, `severity_svm.joblib`, `actionable_specificity_svm.joblib` | Verified fitted `LinearSVC` shapes `(33, 45220)`, `(4, 45220)`, `(1, 45220)` in both bundle and `components/` | None |
| 1.4 Preprocessing pipeline & policy rules preserved | PASS | `FULL_CODE/vos_classifier/features.py`, `stores.py`, `langid.py`, `model.py`, `policy.py`, `components/preprocessing.json` | `_prepare()` shared identically between `train` and `classify`; `high_bias=0.2` & 5 policy rules intact (`REVIEW_MARGIN=0.539`) | `policy.py` hard-codes `NON_ISSUE`, `NO_STORE_NEEDED`, `HIGH_FLOOR_TYPES`, and `IT18`/`IT04` regexes |
| 1.5 Trained only on permitted 3,000 official labels | PASS | `FULL_CODE/train_final.py`, `FULL_CODE/vos_classifier/pipeline.py:163-187`, `FULL_CODE/trained_models/model_card.json` | `model_card.json` & `pipe.meta` record `n_train=3000`, `train_weeks=[1,13]`, `label_file=feedback_labels_train.csv`, `label_sha256=4fee369d...` matching `original/feedback_labels_train.csv` | None |
| 2.1 Judges' dataset uses loaded model & fitted vectorisers without retraining | PASS | `FULL_CODE/vos_classifier/pipeline.py:190-214,227-233,284-294`, `FULL_CODE/vos_classifier/model.py:151-192` | Test 10 monkeypatched `TfidfVectorizer.fit`, `fit_transform`, `LinearSVC.fit`, `FeatureBuilder.fit`, `VoSClassifier.fit`, `ClassifierPipeline.train` to raise `RuntimeError`; `detect.py` exited `0` (`7.14s`) | `emerging/engine.py:32-37` and `make_submission.py:42` retain an exception/missing-file fallback to `ClassifierPipeline.train(data_dir)` |
| 2.2 No previously generated predictions reused during inference | PASS | `FULL_CODE/emerging/engine.py:63-84`, `FULL_CODE/voice/backend.py:695-771` | Tests 2, 5, 6 produced fresh predictions (`RND-*` IDs, unseen multilingual rows, synthetic incident) and never read `submission/R5_predictions.csv` | None (except `app.py` UI, which displays prebuilt `FULL_CODE/artifacts/` — see 3.4) |
| 3.1 CLI detector & backend load all 5 reference/input CSVs dynamically from selected dir | PARTIAL | `FULL_CODE/emerging/engine.py:67-68`, `FULL_CODE/emerging/data.py:17-29`, `FULL_CODE/vos_classifier/pipeline.py:134-140`, `FULL_CODE/voice/backend.py:710-718` | Tests 2–6 replaced `feedback_id`, `store_id`, and dates (`+37w`) in isolated `/tmp/vos_audit_tests/ds_*` dirs; `load_refs` strictly reads from `--feedback` dir | `VoSClassifier.predict` (`model.py:190-191`) uses `self.taxonomy` bundled inside `vos_tfidf_v1.joblib` for `policy_severity_floor` rather than `data_dir/issue_taxonomy.csv`; `classify_feedback(df)` with `data_dir=None` falls back to bundled `self.assets` |
| 3.2 Dynamic recognition of store IDs, feedback IDs, and dates (no original paths hard-coded in detector) | PASS | `FULL_CODE/detect.py`, `FULL_CODE/emerging/engine.py`, `FULL_CODE/emerging/data.py`, `FULL_CODE/vos_classifier/stores.py` | Tests 2 (`RND-*`), 3 (`XST-*`), and 4 (`+37w` -> `2027-02-08`, `2027-05-10`) produced exact mapped matches to submission flags | Timezone-aware `created_at` strings would fail naive `cutoff` comparison in `engine.py:73` |
| 3.3 Supplying `feedback_labels_train.csv` does not trigger automatic retraining | PASS | `FULL_CODE/emerging/engine.py:68-80`, `FULL_CODE/voice/backend.py:714-718` | Tests 1–6 & 10 ran with `feedback_labels_train.csv` present in each dataset folder; Test 10 proved zero `fit` / `train` invocations | None |
| 3.4 Website (`app.py` / `dashboard.py`) supports dynamic alternative dataset loading without cache/state leakage | NOT IMPLEMENTED | `FULL_CODE/app.py:40,161-179,233-243,1738-1765`, `FULL_CODE/dashboard.py`, `FULL_CODE/voice/workflow.py:16,100-107` | Inspected `app.py` & `dashboard.py`: no dataset selector, CLI `--data` arg, env override, or uploader; hard-codes `ART = BASE / "artifacts"` | See Section 5: `_load_taxonomy_df()` prefers `asset_taxonomy.csv`/`data/`, `@st.cache_data` has no dataset key, `workflow.db` shares global ID keys, `page_evaluation()` has static official-dataset text |
| 4.1 `H_final` recalculates baselines, normalisation, EWMA/CUSUM/spike, and evidence from new data | PASS | `FULL_CODE/emerging/cube.py`, `detectors.py`, `registry.py`, `select.py`, `evidence.py` | Test 6 injected 12 synthetic complaints at `ST-001JY` in quiet week `2026-09-21`; detected `1` new flag citing `SYNTH-INC-*` (original week had `0` flags); `build()` validated `12/12` flags on `ds_test2` | None |
| 5.1 Independent CLI `detect.py` execution (website stopped, offline, Sunday cutoff, `< 600s`) | PASS | `FULL_CODE/detect.py`, `FULL_CODE/emerging/engine.py:69-73` | Test 1 (`16.815s` max on 39,769 rows), Test 7 (sockets/HTTP blocked, `7.26s`, exit `0`), Test 8 (port `8501` stopped, `6.0s`, byte-identical output) | None |
| 6.1 Website/backend vs CLI result consistency | PARTIAL | `FULL_CODE/voice/backend.py:729-748`, `FULL_CODE/detect.py`, `FULL_CODE/app.py:241,2221-2225` | Test 9: `detect.py` matched `FULL_CODE/artifacts/alerts_detailed.csv` across all 26 weeks (`12/12` flags) on original data and on `ds_test2` via `voice.backend.build()` | Consistent when the website's `FULL_CODE/artifacts/` are rebuilt via `build.py`; website itself cannot process an alternative dataset directly (see 3.4) |

---

## 2. Exact Architecture Locations & Entry Points

### Saved Model Artefacts
- **Primary bundle:** `FULL_CODE/trained_models/vos_tfidf_v1.joblib` (`7,306,651` bytes / `6.97 MB`, SHA-256 `53e7338707130e00bc5f8fdcb10e0795917e27ec674c09afad7bc3982b6e11e9`)
- **Checksum & metadata:**
  - `FULL_CODE/trained_models/vos_tfidf_v1.sha256` (`87` bytes)
  - `FULL_CODE/trained_models/model_card.json` (`1,829` bytes)
- **Split component exports (`FULL_CODE/trained_models/components/`):**
  - `word_tfidf_vectorizer.joblib` (`249,280` bytes, SHA-256 `d21d2090847b934664fe24e2a195f8df6c9c2088aad5473d066bff29b5511685`)
  - `char_tfidf_vectorizer.joblib` (`182,766` bytes, SHA-256 `efa856181fa9676dafcac963905adec914d2b8ee291a1946f5d5a8b9038a2b4d`)
  - `issue_type_svm.joblib` (`5,759,942` bytes, SHA-256 `bd28e1974cf8d6d5f793d7eaece1bc8f8ed1c0f5669c436f6dcb9ef4c1195314`)
  - `severity_svm.joblib` (`910,555` bytes, SHA-256 `926fb6eb2bf163e0801753b7088b0006ad94edb455b6d83d5f46ae2a08e7958d`)
  - `actionable_specificity_svm.joblib` (`193,889` bytes, SHA-256 `5c77fa014512fa7b91bbb97a1b931aba843cd72b3b3ff058782986bef5fcdb73`)
  - `preprocessing.json` (`3,605` bytes), `model_card.json` (`1,332` bytes)
  - Bundled reference snapshots: `asset_store_master.csv` (`5,954` bytes), `asset_taxonomy.csv` (`7,433` bytes), `asset_week_calendar.csv` (`858` bytes)

### Entry Points
- **Training entry point:** `FULL_CODE/train_final.py` -> `ClassifierPipeline.train(data, FINAL_CONFIG)` (`FULL_CODE/vos_classifier/pipeline.py:163-187`) -> `VoSClassifier.fit(...)` (`FULL_CODE/vos_classifier/model.py:114-148`). Reads only `feedback.csv` and `feedback_labels_train.csv` (`3,000` labels, weeks 1–13).
- **Inference entry points:**
  - Official CLI detector: `FULL_CODE/detect.py` (`main()` -> `emerging.engine.run_week()`)
  - Full analytical build CLI: `FULL_CODE/build.py` (`voice.backend.build(data, out)`)
  - Programmatic classifier API: `FULL_CODE/vos_classifier/__init__.py` (`load_engine`, `classify_feedback`) -> `ClassifierPipeline.classify(fb, data_dir)` (`FULL_CODE/vos_classifier/pipeline.py:190-214`) -> `VoSClassifier.predict(...)` (`FULL_CODE/vos_classifier/model.py:151-192`)
- **Dashboard entry points (read-only over `FULL_CODE/artifacts/`):**
  - `FULL_CODE/dashboard.py` (light-theme launcher) -> `FULL_CODE/app.py`

### Dataset Loading, `H_final` Integration & Complete Execution Flow
1. **CLI path (`FULL_CODE/detect.py`):**
   - `run_week(feedback_path, asof, FINAL_CONFIG)` resolves `data_dir = Path(feedback_path).resolve().parent`.
   - `load_refs(data_dir)` (`FULL_CODE/emerging/data.py:17-29`) strictly requires `store_master.csv`, `issue_taxonomy.csv`, `week_calendar.csv` in `data_dir` (no fallback).
   - Computes `cutoff = monday_of(asof) + 7 days` and filters `created_at < cutoff` (Sunday `23:59:59` boundary).
   - `load_classifier(data_dir)` (`FULL_CODE/emerging/engine.py:28-37`) loads `vos_tfidf_v1.joblib` via `ClassifierPipeline.load(MODEL)` (`how="committed_model"`).
   - `pipe.classify(fb, data_dir)` loads `data_dir` assets (`_assets_for`), runs shared `_prepare()` (text cleaning, calendar week index, `StoreResolver`, heuristic `langid`), transforms TF-IDF + metadata features via `self.fb.transform(...)`, scores the 3 frozen SVMs, and applies policy rules.
   - `detect_from_predictions(...)` enriches predictions (`emerging/data.py:55-81`), builds a fresh `Cube` (`emerging/cube.py`), runs `FINAL_CONFIG` (`LamCache` 12-week causal expected baseline with `prior_m=100` chain shrinkage and `chain="both"` scaling, plus `ewma`, `cusum`, and `count` detectors in `emerging/detectors.py` / `registry.py`), walks weeks sequentially for repeat suppression (`suppress_weeks=4`, `k=3`, `min_evidence=2`), and cites `evidence_ok` feedback IDs (`select.py:86-100`) exclusively from the supplied dataset.
2. **Full analytical build (`FULL_CODE/build.py` -> `voice/backend.py:build`):**
   - Runs schema/label validation (`validate`, `validate_labels`), loads `vos_tfidf_v1.joblib`, classifies all rows, enriches, validates enrichment, runs `FINAL_CONFIG` on the full cube, verifies every flag with `EvidenceChecker`, and writes `FULL_CODE/artifacts/` (+ `130` HTML and `130` PDF reports, and `submission/` unless `write_submission=False`).
3. **Website (`FULL_CODE/app.py`):**
   - Reads prebuilt CSVs from `ART = BASE / "artifacts"` (`feedback_enriched.csv`, `alerts_detailed.csv`) and joins local SQLite state from `FULL_CODE/local_state/workflow.db`. Does **not** run classification or `H_final`.

---

## 3. Verification Test Results (Tests 1–10)

All tests ran in `/tmp/vos_audit_tests` using `.venv/bin/python` without modifying repository files, `original/`, `submission/`, or `FULL_CODE/trained_models/`.

| Test | Scenario | Measured runtime / RAM | Result & evidence |
|---|---|---|---|
| **Test 1** | Original dataset (`original/feedback.csv`) across multiple weeks | `2026-05-11`: `6.077s` (`440 MB`)<br>`2026-05-25`: `7.369s` (`491 MB`)<br>`2026-08-24`: `14.785s` (`854 MB`)<br>`2026-09-21`: `16.815s` (`971 MB`) | `1`, `3`, `2`, `0` flags respectively; exact `pd.testing.assert_frame_equal` match against `submission/R5_emerging_flags.csv` |
| **Test 2** | Random `feedback_id` (`RND-*`) across `feedback.csv` & `feedback_labels_train.csv` | `2026-05-25`: `7.02s`<br>`2026-08-24`: `14.85s` | Emitted `3` and `2` flags citing new `RND-*` IDs; 1:1 inverse ID mapping equals `submission/R5_emerging_flags.csv` |
| **Test 3** | Replaced `store_id` (`XST-0001`..`XST-0060`) across `store_master.csv` & `feedback.csv` | `2026-05-25`: `7.02s`<br>`2026-08-24`: `14.55s` | Emitted `3` and `2` flags with `XST-*` store IDs; 1:1 inverse store mapping equals `submission/R5_emerging_flags.csv` |
| **Test 4** | All dates (`created_at`, `week_start`, `week_end`, `opened_date`) shifted `+37` weeks | `2027-02-08`: `7.10s`<br>`2027-05-10`: `14.77s` | Emitted `3` and `2` flags at shifted `as_of_week_start` with identical stores, issues, confidences, and evidence IDs |
| **Test 5** | 4 brand-new unseen multilingual complaints (`en`, `hi`, `ta`, `mr`) | `2026-09-21`: `16.03s` (`39,773` rows) | Classified without retraining (`IT17/high`, `IT04/high`, `IT16/high`, `IT10/high`); resolved `Kothrud` -> `ST-NWRDO` (`text_exact`); `detect.py` exited `0` |
| **Test 6** | 12 synthetic `IT10` complaints injected at `ST-001JY` in quiet week `2026-09-21` | `2026-09-21`: `16.64s` (`39,781` rows) | Detected `1` new flag (`2026-09-21,ST-001JY,IT10,0.332,SYNTH-INC-...`) vs `0` on original dataset |
| **Test 7** | Network disabled (`socket.connect`, `create_connection`, `urllib`, `http.client` blocked; `HF_HUB_OFFLINE=1`) | `2026-05-25`: `7.26s` | Exit code `0`; output CSV byte-identical to Test 2 (`t2_2026-05-25.csv`) |
| **Test 8** | Website stopped (`lsof -i :8501` confirmed `PORT_8501_STOPPED`) + `sys.modules["streamlit"]=None` check | `2026-05-25`: `6.0s` (`489 MB`) | Exit code `0`; output CSV byte-identical (`cmp -s`) to Test 2 |
| **Test 9** | Website/backend vs CLI comparison | `voice.backend.build()` on `ds_test2` (no HTML/PDF): `58.71s` | CLI matched `FULL_CODE/artifacts/alerts_detailed.csv` across all 26 weeks (`12/12` flags) on original data and `ds_test2`. **Gap:** `app.py` itself cannot open an alternative dataset folder without rebuilding `FULL_CODE/artifacts/` |
| **Test 10** | No-fit guard + pre/post model SHA-256 verification | `2026-05-25`: `7.14s` | `NO_FIT_GUARD_PASSED` (zero `.fit()` / `.fit_transform()` / `train()` calls); all 13 files in `FULL_CODE/trained_models/` had identical SHA-256 hashes before and after |

---

## 4. Measured Runtime & Resource Summary

- **Single-week CLI detector (`FULL_CODE/detect.py`):** `6.0s` (`10,233–13,371` rows, `440–491 MB` RAM) up to `16.815s` (`39,769` rows at week 26, `971 MB` peak RSS) — **~35x faster than the 600s competition limit**.
- **Full 26-week analytical build (`FULL_CODE/build.py` / `voice.backend.build`):**
  - `64.044s` with `130` HTML + `130` PDF reports on original dataset (`FULL_CODE/artifacts/build_audit.json`).
  - `58.71s` on `ds_test2` without HTML/PDF generation.
- **Unnecessary retraining:** **None observed** during normal inference (`detect.py`, `build.py`, `classify_feedback`). Only missing/corrupt `vos_tfidf_v1.joblib` triggers `ClassifierPipeline.train(data_dir)` fallback in `emerging/engine.py:37` and `make_submission.py:42`.

---

## 5. Hard-Coded Dependencies, Gaps & Exact Fixes Needed

1. **Website cannot dynamically select or process an alternative dataset (`FULL_CODE/app.py`, `FULL_CODE/dashboard.py`):**
   - `app.py:40` hard-codes `ART = BASE / "artifacts"`, and `load_artifacts()` has no dataset path input, CLI `--data` option, or folder selector.
   - `_load_taxonomy_df()` (`app.py:161-179`) reads `trained_models/components/asset_taxonomy.csv` before `data/issue_taxonomy.csv`, ignoring an alternative dataset's `issue_taxonomy.csv`.
   - `@st.cache_data` on `load_artifacts()` (`app.py:233`) takes zero arguments, risking stale cache if `FULL_CODE/artifacts/` is rebuilt while Streamlit is running.
   - `FULL_CODE/local_state/workflow.db` (`voice/workflow.py`) keys records solely by `feedback_id` and `alert:<week>:<store>:<issue>`, risking cross-dataset annotation leakage.
   - `page_evaluation()` (`app.py:1738-1765`) contains static copy referencing the official `39,769` dataset and `ST-D69EG`.
   - **Exact fix needed:** Add an optional `--data` / `--artifacts` CLI argument or sidebar dataset-folder selector in `app.py` / `dashboard.py` that builds into a dataset-keyed artifacts directory (with `write_submission=False`), pass `(artifacts_dir, mtime)` into `load_artifacts()` so cache invalidates per dataset, load `issue_taxonomy.csv` from the active dataset directory (or persist `policy_reason` and `description` into `feedback_enriched.csv` / `alerts_detailed.csv` during `build()`), and namespace `workflow.db` rows by dataset hash.
2. **`FULL_CODE/build.py` defaults to overwriting `submission/`:**
   - `voice.backend.build()` defaults to `write_submission=True` and `submission_dir=out_dir.parent.parent / 'submission'`. Running `python FULL_CODE/build.py --data <alt_dir>` with default `--out` overwrites official `submission/R5_*.csv`.
   - **Exact fix needed:** Add a `--no-submission` flag (or default `write_submission=False` in `build.py` while keeping `make_submission.py` as the submission writer).
3. **Policy severity floors & category rules in `vos_classifier` (`model.py:190-191`, `policy.py`):**
   - `VoSClassifier.predict()` passes `self.taxonomy` (persisted inside `vos_tfidf_v1.joblib`) to `apply_policy()` instead of `assets["taxonomy"]` loaded from `data_dir`. If judges supply an alternative `issue_taxonomy.csv` with modified `policy_severity_floor` values, `VoSClassifier.predict` uses the training-time floors. (`pipeline.py:196-198` and `emerging/data.py:68-70` *do* load `issue_type`, `owner_function`, and `policy_floor` dynamically from `data_dir`.)
   - **Exact fix needed:** Pass `assets["taxonomy"]` into `self.clf.predict(..., taxonomy=assets["taxonomy"])` when `data_dir` is provided (keeping `self.taxonomy` as default when `data_dir=None`).
4. **Timezone-aware timestamp edge case (`emerging/engine.py:73`):**
   - `pd.to_datetime(fb["created_at"]) < cutoff` will raise `TypeError` if an external CSV uses timezone-aware ISO timestamps (e.g., `+05:30` or `Z`) because `cutoff` is tz-naive.
   - **Exact fix needed:** Normalize parsed timestamps (e.g., strip/convert timezone consistently before comparing with `cutoff`).

---

## 6. Final Questions (Direct Answers)

1. **Is our trained model already saved?**  
   **YES.** `FULL_CODE/trained_models/vos_tfidf_v1.joblib` (`6.97 MB`, SHA-256 `53e73387...`) and its split components in `FULL_CODE/trained_models/components/` are saved and tracked in Git.
2. **Can it directly classify the judges' dataset?**  
   **YES.** `detect.py`, `build.py`, and `classify_feedback()` load the saved `ClassifierPipeline` and classify unseen feedback directly (verified in Tests 2–6; minor caveat that `apply_policy` severity floors come from `self.taxonomy` inside the `.joblib` bundle).
3. **Does it avoid retraining?**  
   **YES.** Test 10 proved zero `.fit()`, `.fit_transform()`, or `ClassifierPipeline.train()` calls occurred during inference, and all model file SHA-256 hashes remained identical.
4. **Does it use the judges' supplied reference files?**  
   **YES** (for CLI `detect.py` and `build.py`, with caveats noted). `load_refs(data_dir)` and `pipe.classify(fb, data_dir)` read `store_master.csv`, `issue_taxonomy.csv`, and `week_calendar.csv` strictly from the supplied feedback folder without falling back to `original/` or `data/` (caveats: `apply_policy` uses bundled `self.taxonomy` for floors, and `app.py` reads `asset_taxonomy.csv` / `data/issue_taxonomy.csv`).
5. **Does `H_final` recalculate emerging issues using the new data?**  
   **YES.** Verified in code (`emerging/cube.py`, `detectors.py`, `registry.py`, `select.py`) and Test 6, where an injected synthetic incident in a zero-flag week (`2026-09-21`) produced a new flag citing the new feedback IDs.
6. **Can judges independently execute the Python detector?**  
   **YES.** `python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}` runs standalone without Streamlit or network access (Tests 7 & 8).
7. **Can the website process the same alternative dataset?**  
   **NO.** `FULL_CODE/app.py` has no dataset folder selector, CLI `--data` option, or file uploader; it reads only prebuilt files in `FULL_CODE/artifacts/` and requires first running `FULL_CODE/build.py --data <dir>` (which also overwrites `submission/` unless `--out` is moved).
8. **Do both execution methods produce consistent results?**  
   **YES** (when comparing the analytical backend `voice.backend.build()` / `FULL_CODE/artifacts/alerts_detailed.csv` that the website displays against `FULL_CODE/detect.py` on the same built dataset — exact parity verified across all 26 weeks on original data and `ds_test2` in Test 9; **NO** for the website directly ingesting an unbuilt alternative folder, per Question 7).
9. **Does everything work offline?**  
   **YES.** Test 7 blocked all network sockets and HTTP clients (`HF_HUB_OFFLINE=1`) and `detect.py` produced byte-identical output in `7.26s`; `FINAL_CONFIG` sets `emb=False` so no Hugging Face model is loaded.
10. **Does the detector satisfy the ten-minute requirement?**  
    **YES.** Single-week `detect.py` execution took `6.0s`–`16.815s` (worst case at week 26 with all `39,769` rows, `971 MB` peak RAM) — well under the `600s` limit.
