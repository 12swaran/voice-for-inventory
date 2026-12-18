# Historical validation and release checks

Team ZE26R32 submits `ZE26R32_RT05.zip`. The numbers below are a historical snapshot. For the current source-only build, use the [root README](../../README.md).

Run on 17 December 2026 in a fresh `git clone` of a temporary copy of this project, with only the six official CSV files in `data/` and a new virtual environment. macOS, Apple M5, 24 GB, Python 3.14.10. **Not tested: Windows and Python 3.12.**

The two independent checkers (predictions and alerts, weekly replay) came with the fix list and import none of our code. The website was restricted to this computer (`localhost`) after the clone was made; that change and the final documents were checked in a second clone.

| Point | Status | Command | Real output | Files |
|---|---|---|---|---|
| **A. What to submit** | | | | |
| A1 Top level and .gitignore | PASS | `ls -A; git check-ignore submission/*` | `.git .gitignore FULL_CODE README.md submission`<br>data/, models/, .env, .venv/ and node_modules/ are ignored; no submission file is; no official CSV is committed | `.gitignore`, `test_repository.py` |
| A2 Predictions file | PASS | `python check_submission.py data submission (independent checker)` | `header ok True`<br>`all ids True rows 39769 dups 0`<br>`bad issue 0 bad sev 0 bad act 0 nulls 0` | `submission/R5_predictions.csv` |
| A3 Alerts file and evidence rule | PASS | `same` | `flags header True`<br>`dup keys 0 conf ok True mondays True`<br>`weeks1-13 4 weeks14-26 8 max/week 2`<br>All 12 alerts are VALID | `submission/R5_emerging_flags.csv` |
| A4 Detector command | PASS | `same` | `cmd ok True` | `submission/detector_cmd.txt` |
| A5 Weekly replay of the literal command | PASS | `python weekly_replay.py . .venv/bin/python` | `EXACT MATCH: True / produced 12 submitted 12`<br>`per-week time max 13.6s mean 8.0s (limit 600s)` | `submission/R5_emerging_flags.csv` |
| A6 No future data | PASS | `python FULL_CODE/tests/test_detector_leakage.py` | `ok  classifier predictions of earlier rows unchanged by later rows (weeks (4, 12, 20))`<br>`ok  all 26 weeks: flags from data truncated at the week's Sunday == flags inside a full-data run`<br>`ok  a 2,400-record future spike in week 14 leaves weeks 1-13 unchanged`<br>`ok  CLI path: week 8 flags identical with a truncated file and with the full file (1 flags)`<br>`ALL LEAKAGE TESTS PASSED` | `test_detector_leakage.py` |
| A7 Disguised copy; disguised copy with a new incident | PASS | `python FULL_CODE/verify.py; python -m pytest FULL_CODE/tests/test_end_to_end_fixes.py -k "fix3 or fix4"` | `"weekly_output_matches_submission": true,`<br>`"changed_ids_shifted_dates_shuffled_rows": true`<br>` 1 passed, 3 deselected in 44.86s ` | `FULL_CODE/verify.py` |
| A8 Offline | PASS | `python FULL_CODE/tests/test_engine_offline.py; import check` | `[PASS] no Hugging Face / ONNX / torch modules imported []`<br>`16/16 checks passed`<br>`loaded: none`<br>`vos_classifier/embed.py` can load an embedding model for old experiments; the product never calls it | `test_engine_offline.py`, `test_api.py` |
| A9 Reads only the --feedback folder; nothing hard-coded | PASS | `data/ renamed, files in another folder: python FULL_CODE/detect.py --feedback ../elsewhere/feedback.csv --as-of 2026-05-18; grep for dates and ids` | `ls: data: No such file or directory`<br>`2026-05-18,ST-D69EG,IT17,0.506`<br>The search found only two comments and no id or date in use | `FULL_CODE/emerging/engine.py` |
| A10 Official evaluator unchanged, and its report | PASS | `cmp with the pack; the evaluator command in README.md` | `identical`<br>`CLASSIFICATION SCORE                : 1.0000`<br>`LEAD SCORE (raw 0.5000 x flood)  : 0.5000`<br>`Precision statement: of 1776 records you marked actionable, 100.0% truly were; of 448 you marked actionable AND high/critical, 100.0% were truly actionable.`<br>`PRIMARY SCORE (0..1, higher is better): 0.8000`<br>These are in-sample | `FULL_CODE/evaluate.py`, `FULL_CODE/artifacts/score.json` |
| A11 Trained only on the 3,000 labels | PASS | `compare the label checksum in the model card` | `feedback_labels_train.csv 3000 True` | `FULL_CODE/trained_models/model_card.json` |
| **B. Deliverables** | | | | |
| B1 One-page briefs: top five, quotes, stores, arrow, chain-wide scope | PASS | `python -m pytest FULL_CODE/tests/test_briefs.py` | 156 PDF briefs, 1 page each; every concern has an arrow that matches its number; weekly sums match, e.g. 808 = 808 in week 1. | `FULL_CODE/artifacts/reports/`, `FULL_CODE/artifacts/reports/reconciliation.csv` |
| B2 Owner, severity, escalation rule in README, brief and website | PASS | `python -m pytest FULL_CODE/tests/test_briefs.py; test_repository.py; test_dashboard_extended.py` | The same text is checked in README, all 312 brief files and the website | `FULL_CODE/voice/escalation.py` |
| B3 Emerging issues | PASS | `A3 to A7` | see above | `FULL_CODE/detect.py` |
| B4 Score, in-sample and out-of-fold | PASS | `python FULL_CODE/experiments/24_out_of_fold_score.py` | in-sample primary 0.800; **out-of-fold primary 0.773**, classification 0.955, lead score 0.500. One of 4 alerts is not counted, because its evidence labels differ out-of-fold | `FULL_CODE/docs/evidence/score_oof.json` |
| B5 Precision statement | PASS | `python -m pytest FULL_CODE/tests/test_dashboard_extended.py` | 98.3% of 417 and 99.0% of 102 on held-out weeks; in README, briefs and website | `FULL_CODE/docs/evidence/validation.json` |
| B6 Stretch goal: one incident from several channels | PASS | `python -m pytest FULL_CODE/tests/test_incidents.py` | 32,394 complaint records become 19,065 incidents; 5,377 incidents came through more than one channel | `FULL_CODE/voice/incidents.py` |
| **C. Label guidelines** | | | | |
| C1 Severity minimums; praise and spam never actionable | PASS | `independent checker` | `below floor 0 NI actionable 0 IT27<medium 0` | `submission/R5_predictions.csv` |
| C2 A store problem is actionable only with a known store | PASS | `count on the enriched data` | `actionable 22784 / store needed 14288 / without a store 0` | `FULL_CODE/vos_classifier/policy.py` |
| **D. Team plan** | | | | |
| D1 Planned features | See matrix |  | Done, deviated or not done, with reasons. The catalog itself was not available | `FULL_CODE/docs/REQUIREMENTS_MATRIX.md` |
| D2 All tests pass | PASS | `python -m pytest FULL_CODE/tests -q` | 124 passed, 0 failed | `FULL_CODE/tests/` |
| D3 Local score of at least 0.80 | **FAIL** | `B4` | 0.773 out-of-fold. 0.800 is reached only in-sample | `FULL_CODE/docs/evidence/score_oof.json` |
| **F. README steps and package** | | | | |
| F1 Install | PASS | `python -m pip install -r FULL_CODE/requirements.txt` | `Python 3.14.10`, `No broken requirements found.` | `FULL_CODE/requirements.txt` |
| F2 Build | PASS | `python FULL_CODE/build.py --data data --no-submission` | `'flags': 12, 'valid_flags': 12, 'build_seconds': 65.686` | `FULL_CODE/artifacts/build_audit.json` |
| F3 Website and API start | PASS | `python FULL_CODE/dashboard.py; python FULL_CODE/api/main.py` | `200` from the health check<br>`2026-12-17 23:14:12,979 GET /weeks 200 2.9 ms`<br>`2026-12-17 23:14:13,029 POST /classify 200 39.7 ms` | `FULL_CODE/web/dist/index.html`, `FULL_CODE/api/main.py` |
| F4 One command | PASS | `python FULL_CODE/run_all.py --data data --workers 3` | `[1/5] submission files, week by week: ok in 91 s`<br>`[2/5] artifacts and briefs: ok in 66 s`<br>`[3/5] reproducibility checks: ok in 9 s`<br>`[4/5] official evaluator, in-sample: ok in 1 s`<br>`[5/5] official evaluator, out-of-fold: ok in 17 s`<br>`R5_predictions.csv: unchanged  sha256 8136076495f9c295`<br>`R5_emerging_flags.csv: unchanged  sha256 418b723666f707d9`<br>`detector_cmd.txt: unchanged  sha256 32d145bbb821b600`<br>`Finished in 185 s` | `FULL_CODE/run_all.py` |
| F5 ZIP | Source archive | `python FULL_CODE/package.py --team-id ZE26R32 --from-git --require-clean; then --verify-only` | `"ok": true`; top level: .gitignore, README.md, submission, FULL_CODE | `FULL_CODE/package.py` |
| F6 Participant Coding Guidelines | Participant guide excerpts | See root README | Setup, tests, architecture, dependencies, AI disclosure and limitations |  |

## E. Before and after

| Measure | Before | After |
|---|---|---|
| Classification, weeks 11-13 | 0.943 | 0.950 |
| Average of four time splits | 0.923 | 0.937 |
| English / Hinglish / Tamil / Marathi | 0.958 / 0.960 / 0.854 / 0.887 | 0.960 / 0.965 / 0.857 / 0.921 |
| High or critical caught | 125 of 136 | 126 of 136 |
| Critical caught as critical | 9 of 11 | 10 of 11 |
| Precision, actionable | 97.4% of 421 | 98.3% of 417 |
| Precision, actionable and high/critical | 97.2% of 107 | 99.0% of 102 |
| Official evaluator, in-sample | 0.800 | 0.800 |
| Official evaluator, out-of-fold | not measured | 0.773 |
| Detector, same 1,440 simulated worlds: lead score / found / false alerts a week | 0.585 / 89.7% / 1.94 | 0.585 / 89.6% / 1.94 |
| Detector, first 240 of those worlds | 0.589 / 90.8% / 1.97 | 0.569 / 88.1% / 2.07 |
| Public incident | 1 week early | 1 week early |
| Alerts, weeks 1-13 / 14-26 | 5 / 7 | 4 / 8 |
| Slowest week, same computer | 14.6 s, 973 MB | 13.6 s, 851 MB |
| Build | 64 s, 260 report files | 66 s, 624 report files |
| Tests | failed in a fresh clone | 124 passed, 0 failed |

The 240-world numbers are lower by about one standard error (0.018). With six times more worlds the two versions are equal, so we read the difference as chance. The detector settings did not change.

**Alerts that changed.** Both are at ST-BWWKH and near the alarm line of 1.0. The number of complaints in the alert week is the same; labels in earlier weeks changed.

| Alert | Score before | Score after | Reason |
|---|---|---|---|
| 25 May, IT30 (removed) | 1.13 | 0.86 | 2 instead of 5 complaints counted the week before, so the running excess is smaller |
| 6 July, IT10 (added) | 0.86 | 1.13 | 1 instead of 0 complaints counted the week before, so the trend signal is stronger |
