# Voice-of-Store Engine (R5)

Offline retail feedback intelligence for **Saffron Retail Group** (`39,769` feedback records across `60` stores, `5` regions, `26` weeks, `4` channels, and `4` Latin-script language varieties). Uses the committed TF-IDF/SVM classifier (`FULL_CODE/trained_models/vos_tfidf_v1.joblib`) and frozen `H_final` emerging-issue detector, paired with an exposure-normalised management analytics layer, regional HTML/PDF briefs, and an 8-page Streamlit triage dashboard.

## Setup and Run

Python 3.11+ recommended (model card built with Python `3.12.13`; verified locally on Python `3.14.10`). From this project root:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r FULL_CODE/requirements.txt
# Place the six official CSV files in data/ (excluded from the competition ZIP).
python FULL_CODE/build.py --data data
python FULL_CODE/dashboard.py
```

- **Zero model download or internet inference:** `FULL_CODE/trained_models/vos_tfidf_v1.joblib` (`6.97 MB`) is committed inside `FULL_CODE/`. No GPU, paid API, database server, or external model download is needed to classify, detect, or run the dashboard. (Initial `pip install` requires internet or locally cached wheels.)
- **Analytical full build (`FULL_CODE/build.py`):** Validates input CSVs, classifies all `39,769` records, resolves stores, builds the 26-week exposure cube, runs frozen `H_final`, writes `submission/` files and `FULL_CODE/artifacts/` (including `130` HTML briefs and `130` native vector PDFs under `FULL_CODE/artifacts/reports/`, each starting with a one-page executive brief and appending a Full Escalation Appendix when `>3` critical/high escalations occur). Observed build time: `64.044s` (`FULL_CODE/artifacts/build_audit.json`).
- **Local review & triage state:** Stored separately in SQLite at `FULL_CODE/local_state/workflow.db` (excluded from the submission ZIP). Optional human corrections and operator workflow statuses never modify `submission/R5_predictions.csv` or classifier training data.

## Competition Detector (Causal Weekly Path)

```sh
python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}
```

Example:

```sh
python FULL_CODE/detect.py --feedback data/feedback.csv --as-of 2026-09-21 --out week.csv
```

- **Strict causality (no future data):** Each weekly flag in `submission/R5_emerging_flags.csv` is computed causally using **only feedback rows with `created_at` on or before that week's Sunday (`23:59:59`)** — never future weeks. Historical repeat-suppression state is re-derived causally from the same truncated prefix.
- **Disguised-data & offline compliance:** Reads all reference CSVs (`store_master.csv`, `issue_taxonomy.csv`, `week_calendar.csv`, `feedback_labels_train.csv`) strictly from the folder containing `--feedback`. No dates, week numbers, store IDs, or feedback IDs are hard-coded. Fuzzy store matches (`text_fuzzy`) are excluded from official flag evidence (`evidence_ok=False`); only explicit `store_id` (`28,770` rows) or exact locality mentions (`text_exact`, `3,650` rows) can support flags.
- **Runtime distinction vs analytical build:** Unlike `FULL_CODE/build.py` (one-time 26-week artifact & 260-file report build), `FULL_CODE/detect.py` does not start Streamlit or write reports; it classifies only rows up to `--as-of` and emits that single week's flags (`4.408s` observed offline with sockets blocked for week `2026-05-11` / `10,233` rows in `FULL_CODE/artifacts/verification.json`; up to `37.3s–39.99s` at week 26 / `39,769` rows on a laptop CPU benchmark, well under the 600s per-week limit).

## Escalation Rules, Evaluation & Precision Statement

- **Official label escalation rules (`vos_classifier/policy.py`):** Severity follows `max(policy_floor, impact)` with word-anchored critical harm rules; safety, allergen, food-safety, hygiene, and staff-misconduct floors are at least `high`. Management priority in `FULL_CODE/voice/backend.py:compute_priority()` uses a severity-dominant score (`100 * max_severity` plus 8 bounded operational terms totaling `<=95`) and never alters `H_final` flags. Suggested review cadences in `FULL_CODE/voice/actions.py` (`SEVERITY_SLA`) are **product-level triage suggestions**, not official retail policies or competition SLAs.
- **Official evaluator run:**

```sh
python FULL_CODE/evaluate.py --submission submission/R5_predictions.csv --truth data/feedback_labels_train.csv --feedback data/feedback.csv --stores data/store_master.csv --out FULL_CODE/artifacts/score.json
```

- **Public training-label diagnostic (`FULL_CODE/artifacts/score.json`):** `primary_score = 0.800` (`classification_score = 1.000` in-sample on the `3,000` training labels; `lead_score = 0.500`, `+1` week on public incident `EX-1`; `5/5` scored-half flags valid; `12/12` flags valid overall; `0.3846` flags/week). In-sample precision statement: `100.0%` (`1,776/1,776`) predicted actionable records and `100.0%` (`448/448`) actionable high/critical records are truly actionable; `flag_precision = 0.4` (`2/5` scored-half flags overlap the single disclosed public incident `EX-1`). **These are in-sample training diagnostics, not held-out or hidden-test performance.**
- **Separate measured validation & simulation results (`research/` handover):** `0.943` classification score on official chronological validation (weeks 11–13 held out, `n=734`, with `97.4%` actionable precision over `421` escalated records and `97.2%` over `107` actionable high/critical records), `0.923` 4-fold chronological mean, `0.909` on an independent AI-labelled sample (weeks 14–26, not official ground truth), and `0.908` (~`91%`) detection coverage (`0.589` lead score; `0.557` on real backgrounds; `1.97` false alerts/week on null simulations) for `H_final`. Hidden-test labels and the 3 planted hidden incidents are unknown.

## Verification Tests

```sh
python -m pytest FULL_CODE/tests -q
python FULL_CODE/tests/test_detector_leakage.py --quick
python FULL_CODE/tests/test_engine_offline.py
python FULL_CODE/verify.py
```

Full architecture, requirements completion matrix, limitations, and demo pitch:
- `FULL_CODE/docs/ARCHITECTURE.md`
- `FULL_CODE/docs/REQUIREMENTS_MATRIX.md`
- `FULL_CODE/docs/DEMO.md`
- `FULL_CODE/docs/PROJECT_STATUS.md`

## Packaging & Clean-Clone Submission

- **Team ID placeholder:** No registered team ID was provided in this workspace, so `FULL_CODE/package.py` defaults to `teamID` and exposes `--team-id <REGISTERED_ID>` to name `<REGISTERED_ID>_R5.zip`.
- **Direct workspace packaging:**

```sh
python FULL_CODE/package.py --team-id YOUR_REGISTERED_ID
```

- **Clean fresh-git-clone packaging (recommended for final submission):** Once the project is committed to a git repository (excluding `data/`, `original/`, `research/`, `models/`, `work/`, `FULL_CODE/local_state/`, `.venv/`, caches, and `feedback_enriched.csv` / `predictions_detailed.csv` via `.gitignore`), build directly from committed `HEAD` only:

```sh
python FULL_CODE/package.py --team-id YOUR_REGISTERED_ID --from-git --require-clean
```

`--from-git` clones `HEAD` into a clean temporary directory before packaging, enforces strict exclusion of prohibited datasets, local SQLite state, caches, and generated enriched CSVs, embeds a deterministic SHA-256 digest manifest (`FULL_CODE/docs/PACKAGE_MANIFEST.json`), and self-verifies the output ZIP (`--verify-only <zip>` is also available).
