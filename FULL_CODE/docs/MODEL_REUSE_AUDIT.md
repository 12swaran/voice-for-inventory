# Audit — Trained Model Reuse and Dynamic Dataset Processing

> **Historical report.** It checks classifier v1.1, before the Phase-0 fixes. Checksums, timings and report counts below are from that version. For the current state see [`README_COMPLIANCE_AUDIT.md`](README_COMPLIANCE_AUDIT.md).

**Initial audit date:** 2026-12-17  
**Post-fix verification date:** 2026-12-17  
**Repository:** `12swaran/voice-for-inventory`  
**Scope:** Targeted implementation of Fixes 1–5 and end-to-end verification (50 pytest checks, offline checks, future-data leakage checks, cold-subprocess runtime benchmarks, and SHA-256 integrity checks).  
**Preservation check:** Zero changes were made to `FULL_CODE/detect.py`, `FULL_CODE/emerging/*.py`, `FULL_CODE/evaluate.py`, `FULL_CODE/trained_models/vos_tfidf_v1.joblib`, the official data, or `submission/`.

---

## 1. Executive Audit Matrix

*(Allowed statuses: `PASS`, `FAIL`, `PARTIAL`, `NOT IMPLEMENTED`, `NOT TESTED`)*

| Requirement | Status | Implementation file | Test evidence | Remaining issue |
|---|---|---|---|---|
| 1.1 Saved trained TF-IDF classifier (`6.97 MB`) | PASS | `FULL_CODE/trained_models/vos_tfidf_v1.joblib`, `FULL_CODE/trained_models/vos_tfidf_v1.sha256` | Unpickled `ClassifierPipeline`; SHA-256 `53e7338707130e00bc5f8fdcb10e0795917e27ec674c09afad7bc3982b6e11e9` (`7,306,651` bytes) unchanged before/after all fixes and tests | Requires `scikit-learn==1.10.0` (`FULL_CODE/requirements-runtime.txt`) for pickle compatibility |
| 1.2 Saved fitted TF-IDF word & char vectorisers | PASS | `FULL_CODE/trained_models/components/word_tfidf_vectorizer.joblib`, `char_tfidf_vectorizer.joblib` | Embedded in `vos_tfidf_v1.joblib` and exported separately (`23,252` word 1–2 gram terms; `21,949` char_wb 2–5 gram terms; `idf_=True`) | None |
| 1.3 All 3 classification models available (issue, severity, actionable) | PASS | `FULL_CODE/trained_models/components/issue_type_svm.joblib`, `severity_svm.joblib`, `actionable_specificity_svm.joblib` | Verified fitted `LinearSVC` shapes `(33, 45220)`, `(4, 45220)`, `(1, 45220)` in both bundle and `components/` | None |
| 1.4 Preprocessing pipeline & policy rules preserved | PASS | `FULL_CODE/vos_classifier/features.py`, `stores.py`, `langid.py`, `model.py`, `policy.py`, `components/preprocessing.json` | `_prepare()` shared identically between `train` and `classify`; `high_bias=0.2`, `apply_policy()`, and `REVIEW_MARGIN=0.539` preserved; `16/16` checks passed in `test_engine_offline.py` | Regex triggers (`HARM`, `UNDECLARED_ALLERGEN`, `PHYSICAL_ASSAULT`) and `NO_STORE_NEEDED` (`IT23`–`IT29`) remain defined in `policy.py` |
| 1.5 Trained only on permitted 3,000 official labels | PASS | `FULL_CODE/train_final.py`, `FULL_CODE/vos_classifier/pipeline.py:163-191`, `FULL_CODE/trained_models/model_card.json` | `model_card.json` & `pipe.meta` record `n_train=3000`, `train_weeks=[1,13]`, `label_file=feedback_labels_train.csv`, `label_sha256=4fee369d...` matching the official labels file | None |
| 2.1 Judges' dataset uses loaded model & fitted vectorisers without retraining | PASS | `FULL_CODE/vos_classifier/pipeline.py`, `FULL_CODE/vos_classifier/model.py` | `test_fix5_detect_offline_no_fit_and_protected_hashes` poisoned `TfidfVectorizer.fit`, `TfidfVectorizer.fit_transform`, `LinearSVC.fit`, `FeatureBuilder.fit`, `VoSClassifier.fit`, and `ClassifierPipeline.train`; `detect.py` exited `0` (`NO_FIT_OFFLINE_OK`) | `emerging/engine.py:35-37` and `make_submission.py:42` retain an exception/missing-file fallback to `ClassifierPipeline.train(data_dir)` if `.joblib` is missing or unloadable |
| 2.2 No previously generated predictions reused during inference | PASS | `FULL_CODE/emerging/engine.py`, `FULL_CODE/voice/backend.py`, `FULL_CODE/voice/datasets.py` | `test_fix1`, `test_fix2`, `test_fix3_fix4` produced fresh predictions across synthetic, disguised, and shifted datasets without reading `submission/R5_predictions.csv` | None |
| 3.1 CLI detector & backend load all 5 reference/input CSVs dynamically from selected dir | PASS | `FULL_CODE/emerging/data.py`, `FULL_CODE/vos_classifier/pipeline.py`, `FULL_CODE/vos_classifier/model.py`, `FULL_CODE/vos_classifier/policy.py`, `FULL_CODE/voice/datasets.py` | Fix 2 resolved: `VoSClassifier.predict(..., taxonomy=...)` and `ClassifierPipeline.classify(..., taxonomy=...)` now validate and apply `data_dir/issue_taxonomy.csv` strictly via `validate_taxonomy()` without falling back when missing/invalid (`test_dynamic_taxonomy_and_datasets.py` + `test_fix2_synthetic_taxonomy_floor_cli_backend_and_ui`) | `classify_feedback(df)` called with `data_dir=None` and `taxonomy=None` still uses bundled `self.assets` / `self.taxonomy` by design for standalone text snippets |
| 3.2 Dynamic recognition of store IDs, feedback IDs, and dates (no original paths hard-coded in detector) | PASS | `FULL_CODE/detect.py`, `FULL_CODE/emerging/engine.py`, `FULL_CODE/emerging/data.py`, `FULL_CODE/vos_classifier/stores.py` | `test_fix3_fix4_disguised_shifted_synthetic_cli_vs_website_parity` replaced `feedback_id` (`RND-*`), replaced `store_id` (`XST-*`), shifted dates (`+37w`), and added a synthetic incident; `detect.py` and `process_dataset()` matched identically | `emerging/engine.py:73` compares `pd.to_datetime(fb["created_at"]) < cutoff` with a tz-naive `Timestamp`, so tz-aware ISO timestamps would raise `TypeError` (untouched to preserve `emerging/*.py` byte identity) |
| 3.3 Supplying `feedback_labels_train.csv` does not trigger automatic retraining | PASS | `FULL_CODE/emerging/engine.py`, `FULL_CODE/voice/backend.py`, `FULL_CODE/voice/datasets.py` | `test_fix5` and `test_fix1`–`test_fix4` ran with `feedback_labels_train.csv` present in every dataset directory; zero `fit` / `train` calls occurred and model SHA-256 stayed identical | None |
| 3.4 Website (`api/workspace.py`, Try it → Use different data) supports dynamic alternative dataset loading without cache/state leakage | PASS | `FULL_CODE/api/workspace.py`, `FULL_CODE/voice/datasets.py`, `FULL_CODE/voice/backend.py`, `FULL_CODE/voice/workflow.py` | Fix 1 resolved: `test_fix1_website_local_dir_zip_isolation_and_reset` (originally `test_fix1_apptest_local_dir_zip_isolation_and_reset` on the Streamlit site) verified local directory preview/validation, ZIP upload extraction, `Process Dataset` build (`write_submission=False`), cache-token invalidation, missing-`taxonomy.csv` strict error, dataset-scoped `workflow.db` isolation across Dataset A / Dataset B / original, regional HTML/PDF regeneration, and `Reset to original dataset` | None |
| 4.1 `H_final` recalculates baselines, normalisation, EWMA/CUSUM/spike, and evidence from new data | PASS | `FULL_CODE/emerging/cube.py`, `detectors.py`, `registry.py`, `select.py`, `evidence.py` | `test_fix3_fix4` injected synthetic `IT10` spike in shifted week 10 and verified fresh flags citing `RND-SYN-*`; `test_detector_leakage.py --quick` passed all 4 leakage checks | None |
| 5.1 Independent CLI `detect.py` execution (website stopped, offline, Sunday cutoff, `< 600s`) | PASS | `FULL_CODE/detect.py`, `FULL_CODE/emerging/engine.py` | Cold-subprocess runs on the official `feedback.csv`: `6.529s`–`17.977s` (well under `600s`); `test_fix5` passed with sockets blocked & no-fit guard; `test_detector_leakage.py` passed Sunday cutoff truncation | None |
| 6.1 Website vs CLI result consistency | PASS | `FULL_CODE/api/workspace.py`, `FULL_CODE/voice/datasets.py`, `FULL_CODE/voice/backend.py`, `FULL_CODE/detect.py` | Fix 4 verified: `test_fix3_fix4_disguised_shifted_synthetic_cli_vs_website_parity` confirmed exact parity (`as_of_week_start`, `store_id`, `issue_type_id`, `confidence` `atol=1e-6`, `evidence_feedback_ids`) across disguised/shifted/synthetic datasets via both Dataset Manager (`process_dataset`) and `detect.py` CLI | None |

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
  - Bundled reference snapshots: `asset_store_master.csv`, `asset_taxonomy.csv`, `asset_week_calendar.csv`

### Entry Points
- **Training entry point:** `FULL_CODE/train_final.py` -> `ClassifierPipeline.train(data, FINAL_CONFIG)` (`FULL_CODE/vos_classifier/pipeline.py:163-191`) -> `VoSClassifier.fit(...)` (`FULL_CODE/vos_classifier/model.py:114-148`). Reads only `feedback.csv` and `feedback_labels_train.csv` (`3,000` labels, weeks 1–13).
- **Inference entry points:**
  - Official CLI detector: `FULL_CODE/detect.py` (`main()` -> `emerging.engine.run_week()`)
  - Full analytical build CLI: `FULL_CODE/build.py` (`--data`, `--out`, `--no-submission` -> `voice.backend.build()`)
  - Dataset Manager backend: `FULL_CODE/voice/datasets.py` (`validate_dataset_dir()`, `extract_dataset_zip()`, `process_dataset()`)
  - Programmatic classifier API: `FULL_CODE/vos_classifier/__init__.py` (`load_engine`, `classify_feedback`) -> `ClassifierPipeline.classify(fb, data_dir, taxonomy=...)` -> `VoSClassifier.predict(..., taxonomy=...)`
- **Website entry points:**
  - `FULL_CODE/dashboard.py` (launcher) -> `FULL_CODE/api/main.py` -> `FULL_CODE/api/workspace.py` (dataset check, upload, process and reset) and `FULL_CODE/voice/dashboard_data.py` (cache-tokened `load_artifacts(artifacts_dir, token)`, `load_taxonomy(artifacts_dir)`, and dataset-scoped `active_db_path()`). The Streamlit `app.py` this audit first checked was replaced by the React website; the same checks now run through the API.

### Dataset Loading, `H_final` Integration & Complete Execution Flow
1. **Official CLI path (`FULL_CODE/detect.py`):**
   - `run_week(feedback_path, asof, FINAL_CONFIG)` resolves `data_dir = Path(feedback_path).resolve().parent`.
   - `load_refs(data_dir)` (`FULL_CODE/emerging/data.py:17-29`) strictly loads `store_master.csv`, `issue_taxonomy.csv`, `week_calendar.csv` from `data_dir`.
   - Filters `created_at < monday_of(asof) + 7 days` (Sunday `23:59:59` cutoff).
   - `load_classifier(data_dir)` loads `FULL_CODE/trained_models/vos_tfidf_v1.joblib`.
   - `pipe.classify(fb, data_dir)` validates `data_dir/issue_taxonomy.csv` via `validate_taxonomy()` against `self.clf.m_issue.classes_`, prepares features/stores/lang, scores the frozen TF-IDF + SVM models, and passes `tax` explicitly to `VoSClassifier.predict(..., taxonomy=tax)` so `apply_policy()` uses the supplied dataset's `policy_severity_floor`, `is_actionable_category`, and `owner_function`.
   - `detect_from_predictions(...)` enriches predictions, builds a fresh `Cube`, executes `FINAL_CONFIG` (`H_final_ewma+cusum+week`), and cites `evidence_ok` feedback IDs exclusively from the supplied dataset.
2. **Website dataset path (`FULL_CODE/api/workspace.py` -> `FULL_CODE/voice/datasets.py` -> `FULL_CODE/voice/backend.py:build`):**
   - User selects `"Original competition dataset"`, `"Alternative local directory"`, or `"Upload dataset ZIP"`.
   - `extract_dataset_zip()` validates ZIP safety (no traversal/absolute paths/symlinks) and verifies all 5 required CSVs (`feedback.csv`, `feedback_labels_train.csv`, `store_master.csv`, `issue_taxonomy.csv`, `week_calendar.csv`).
   - `validate_dataset_dir()` checks file presence, schemas, joins, labels, and taxonomy compatibility with the trained model (never falling back to the official data folder).
   - Clicking **Process Dataset** runs `process_dataset()`, which builds into an isolated directory `FULL_CODE/local_state/datasets/<slug>_<hash>/artifacts` (or `VOS_DATASETS_DIR`), invokes `voice.backend.build(..., write_submission=False, write_html=True, write_pdf=True)` (which saves `taxonomy.csv`, `feedback_enriched.csv`, `alerts_detailed.csv`, `evidence_validation.csv`, `build_audit.json`, and `reports/*.html|pdf`), writes `dataset_meta.json`, updates `st.session_state` with a unique `cache_token`, switches `active_db_path()` to a dataset-scoped `workflow.db`, and calls `st.rerun()` to refresh all dashboard views.
   - Clicking **Reset to original dataset** restores `vos_dataset_key="original"` and `FULL_CODE/artifacts/`.

---

## 3. Verification Test Results (Post-Fix Execution)

### Automated Suites (All Run After Final Edit)
- `.venv/bin/python -m pytest FULL_CODE/tests -q`: **50 passed in 189.36s (0:03:09)**, covering:
  - `FULL_CODE/tests/test_compliance.py` (`test_official_sources_preserved`, `test_submission_contract`, `test_package_determinism_and_exclusions`)
  - `FULL_CODE/tests/test_dynamic_taxonomy_and_datasets.py` (5 tests: `validate_taxonomy` strict rejections, `predict`/`classify`/`classify_feedback` dynamic taxonomy overrides & non-fallback errors, `build` `taxonomy.csv` + `--no-submission`, `dataset_db_path` isolation, `voice/datasets.py` validation/ZIP extraction/`process_dataset`)
  - `FULL_CODE/tests/test_end_to_end_fixes.py` (4 tests: `test_fix1_apptest_local_dir_zip_isolation_and_reset`, `test_fix2_synthetic_taxonomy_floor_cli_backend_and_ui`, `test_fix3_fix4_disguised_shifted_synthetic_cli_vs_website_parity`, `test_fix5_detect_offline_no_fit_and_protected_hashes`)
  - `FULL_CODE/tests/test_integration.py`, `test_backend_extended.py`, `test_dashboard_extended.py`, `test_responsive.py`, `test_package_extended.py`, `test_detector_leakage.py`
- `.venv/bin/python FULL_CODE/tests/test_detector_leakage.py --quick`: **ALL LEAKAGE TESTS PASSED** (`4` checks, `45s`).
- `.venv/bin/python FULL_CODE/tests/test_engine_offline.py`: **16/16 checks passed** (`peak RAM 983 MB; total test time 19.8s`).
- `.venv/bin/python FULL_CODE/package.py --team-id verifyAudit --out /tmp/test_pkg_check.zip` + `--verify-only`: **`ok: true`** (`330` archive files, `329` manifest entries, `15,918,804` uncompressed bytes).

---

## 4. Measured Cold-Subprocess Runtime & Breakdown (Fix 5)

Fresh Python subprocesses (cold start, no pre-warmed `_ENGINE_CACHE` or cached predictions) were benchmarked separately for the official weekly CLI detector and the website Dataset Manager pipeline:

### Official CLI Detector (`FULL_CODE/detect.py` on the official `feedback.csv`)
Does `6.5s`–`18.0s` include fresh classification, model loading, aggregation, `H_final`, evidence citation, and output CSV write?
- **YES** for `read_s`, `model_load_s` (unpickling `vos_tfidf_v1.joblib`), `classify_s` (fresh inference), `enrich_s`, `aggregate_s` (`build_cube`), `detect_s` (`H_final` `run_config`), `evidence_s` (`cite_evidence`), and `csv_write_s`.
- **Note on `EvidenceChecker`:** `detect.py` generates valid evidence directly via `cite_evidence(cube.ev)` and does not invoke the post-hoc `EvidenceChecker` audit class (which `voice.backend.build()` runs); `EvidenceChecker` was benchmarked separately below (`0.048s`–`0.192s` total) and takes `< 0.2s`.

| Week (`--as-of`) | Rows (`<=` Sun) | Flags | CLI subprocess wall (s) | CLI peak RAM | Stage subprocess wall (s) | `read_s` | `model_load_s` | `classify_s` | `enrich_s` | `aggregate_s` | `detect_s` (`H_final`) | `evidence_s` (`cite`) | `csv_write_s` | Separate `EvidenceChecker` (`init + check`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2026-05-11` | 10,233 | 1 | `6.529` | 435 MB | `6.302` | `0.030` | `0.661` | `3.770` | `0.026` | `0.029` | `0.003` | `0.227` | `0.0015` | `0.0474 + 0.0011` |
| `2026-05-25` | 13,371 | 3 | `7.378` | 493 MB | `7.491` | `0.031` | `0.653` | `4.893` | `0.032` | `0.037` | `0.004` | `0.298` | `0.0014` | `0.0632 + 0.0009` |
| `2026-08-24` | 33,540 | 2 | `16.004` | 858 MB | `15.713` | `0.031` | `0.640` | `12.508` | `0.066` | `0.077` | `0.009` | `0.741` | `0.0016` | `0.1479 + 0.0011` |
| `2026-09-21` | 39,769 | 0 | `17.977` | 970 MB | `19.411` | `0.029` | `0.713` | `16.461` | `0.085` | `0.102` | `0.012` | `0.000` | `0.0012` | `0.1910 + 0.0008` |

### Website Dataset Manager (`process_dataset()` Cold Subprocess)
Measured separately from single-week `detect.py` (includes validation, full classification, cube, `H_final`, `EvidenceChecker`, artifact CSVs, and paired HTML + PDF report generation):
- **Full the official data (`39,769` rows, `12` valid flags, `130` HTML + `130` PDF reports):** `subprocess_wall_s = 72.034s`, `wall_s = 69.879s`, `build_seconds = 69.153s` (`validate_s = 0.721s`, `classify_s = 18.197s`, `cube_s = 0.103s`, `detect_s = 0.012s`, `evidence_check_s = 0.0013s`, `reports_s = 47.788s`).
- **6-week alternative subset (`8,751` rows, `0` flags, `30` HTML + `30` PDF reports):** `subprocess_wall_s = 17.312s`, `wall_s = 15.152s`, `build_seconds = 14.754s` (`validate_s = 0.394s`, `classify_s = 3.348s`, `cube_s = 0.028s`, `detect_s = 0.003s`, `evidence_check_s = 0.0006s`, `reports_s = 10.776s`).

### Protected Artefact & Submission Integrity
Unchanged before and after all code edits and tests:
- `FULL_CODE/trained_models/vos_tfidf_v1.joblib`: `53e7338707130e00bc5f8fdcb10e0795917e27ec674c09afad7bc3982b6e11e9`
- `submission/R5_emerging_flags.csv`: `e29a4d1a64e7cd681fcea69522e4a6921b5e0a47d93a47bb8275953968c8b5e3`
- `submission/R5_predictions.csv`: `e6c5db99fba15dcff17904e45b368cb486edc3b0bbd421e33a207312bceff9c8`
- `submission/detector_cmd.txt`: `32d145bbb821b600e23eb147adc0134327c359b816cc6e53700b01a8f39b02a1`
- `FULL_CODE/detect.py`: `c0855a2a3c38e3487b719f2d23b1ca10d2fb170fc739af0eab96f85abc693c17`
- `FULL_CODE/evaluate.py`: `9735dc40de9246fb9c3f7ce99f467de228518d5277f6859b95251a51200aaf1e` (verified unchanged by `test_official_sources_preserved`)

---

## 5. Remaining Dependencies & Minor Caveats

- **Unnecessary retraining:** **None** during normal inference (`detect.py`, `build.py`, `process_dataset()`, `classify_feedback()`). Only missing/corrupt `vos_tfidf_v1.joblib` triggers fallback in `emerging/engine.py:37` / `make_submission.py:42`.
- **Hard-coded dependencies / caveats:**
  - `FULL_CODE/requirements-runtime.txt` pins `scikit-learn==1.10.0` for `.joblib` unpickling.
  - `FULL_CODE/vos_classifier/policy.py` keeps regex triggers (`HARM`, `UNDECLARED_ALLERGEN`, `PHYSICAL_ASSAULT`) and `NO_STORE_NEEDED` (`IT23`–`IT29`) in code, while severity floors, `is_actionable_category`, and `owner_function` now dynamically come from the supplied `issue_taxonomy.csv`.
  - `FULL_CODE/emerging/engine.py:73` expects tz-naive `created_at` strings (preserved byte-for-byte per `test_official_sources_preserved`).
  - `FULL_CODE/build.py` still defaults to `write_submission=True` when run directly without `--no-submission`; Dataset Manager and `--no-submission` explicitly protect `submission/`.

---

## 6. Final Questions (Direct Answers)

1. **Is our trained model already saved?**  
   **YES.** `FULL_CODE/trained_models/vos_tfidf_v1.joblib` (`6.97 MB`, SHA-256 `53e73387...`) and its split components in `FULL_CODE/trained_models/components/` are saved locally and unchanged.
2. **Can it directly classify the judges' dataset?**  
   **YES.** `detect.py`, `build.py`, `process_dataset()`, and `classify_feedback()` load the saved `ClassifierPipeline` and classify unseen feedback directly using the judges' supplied taxonomy and store/calendar files (`test_fix2`, `test_fix3_fix4`).
3. **Does it avoid retraining?**  
   **YES.** `test_fix5_detect_offline_no_fit_and_protected_hashes` proved zero `.fit()`, `.fit_transform()`, or `ClassifierPipeline.train()` invocations occur during inference, and all model hashes remained identical.
4. **Does it use the judges' supplied reference files?**  
   **YES.** Both `detect.py` (`load_refs`, `pipe.classify`) and the website Dataset Manager (`process_dataset`, `load_artifacts`, `_load_taxonomy_df`) strictly validate and load `store_master.csv`, `issue_taxonomy.csv`, and `week_calendar.csv` from the selected dataset without silent fallback.
5. **Does `H_final` recalculate emerging issues using the new data?**  
   **YES.** Verified in `test_fix3_fix4` (synthetic `IT10` spike + disguised/shifted datasets) and `test_detector_leakage.py --quick`.
6. **Can judges independently execute the Python detector?**  
   **YES.** `python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}` executes standalone with the website stopped and network disabled (`6.529s`–`17.977s`).
7. **Can the website process the same alternative dataset?**  
   **YES.** The website's **Try it → Use different data** (`FULL_CODE/api/workspace.py`) lets users select the original dataset, enter an alternative local dataset directory, or upload a dataset ZIP; preview/validate the 5 required CSVs; run `process_dataset()` (`voice.backend.build(..., write_submission=False)`) into an isolated artifact directory with separate `workflow.db` and cache-busting tokens; regenerate regional HTML/PDF briefs; refresh all dashboard views; and reset back to the original dataset (`test_fix1_apptest_local_dir_zip_isolation_and_reset`).
8. **Do both execution methods produce consistent results?**  
   **YES.** `test_fix3_fix4_disguised_shifted_synthetic_cli_vs_website_parity` verified exact agreement (`as_of_week_start`, `store_id`, `issue_type_id`, `confidence` `atol=1e-6`, `evidence_feedback_ids`) between the website's Dataset Manager (`process_dataset()`) and `FULL_CODE/detect.py` CLI across disguised IDs, replaced stores, `+37`-week shifted dates, and a synthetic emerging incident.
9. **Does everything work offline?**  
   **YES.** `test_fix5` and `test_engine_offline.py` (`16/16` checks) verified complete offline execution with network sockets blocked and `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`.
10. **Does the detector satisfy the ten-minute requirement?**  
    **YES.** Cold-subprocess `FULL_CODE/detect.py` execution took `6.529s` (`10,233` rows) up to `17.977s` (`39,769` rows, `970 MB` peak RAM) — over `33x` faster than the `600s` limit; full website dataset processing (`process_dataset()` including 260 HTML/PDF reports) took `72.034s` on the full `39,769`-row dataset and `17.312s` on a 6-week subset.
