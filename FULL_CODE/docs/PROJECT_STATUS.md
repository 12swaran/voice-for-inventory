# Voice-of-Store Implementation Status

**Implemented:**
- Preserved v1.1 TF-IDF + linear SVM + policy classifier (`FULL_CODE/trained_models/vos_tfidf_v1.joblib`) and frozen causal `H_final` detector (`FULL_CODE/emerging/config.py`, `FULL_CODE/detect.py`).
- Schema/join validation and 1:1 original-data preservation (`voice/backend.py`); store resolution with fuzzy matches (`text_fuzzy`, 2 rows) excluded from official flag evidence (`32,420` `evidence_ok` rows).
- Reusable exposure-normalised aggregation (`aggregate`, `rate_comparison` with `NaN` on missing prior exposure), 8-factor severity-first management priority (`compute_priority`), and taxonomy-mapped proposed actions (`voice/actions.py`).
- `130` deterministic regional HTML briefs and `130` native vector PDFs (`26` weeks × `5` regions; Page 1 one-page brief + Page 2+ Full Escalation Appendix in all `130` briefs).
- Eight-page Streamlit dashboard (`FULL_CODE/app.py`, `dashboard.py`) with unified filters, causal alert inspection, separate SQLite human annotations and operator triage state (`FULL_CODE/local_state/workflow.db`), and official submission exports (`39,769` predictions, `12` evidence-valid flags).
- Deterministic submission packager (`FULL_CODE/package.py`) with strict exclusions (raw datasets, `local_state/` SQLite, caches, generated enriched CSVs), SHA-256 digest manifest (`FULL_CODE/docs/PACKAGE_MANIFEST.json`), `--from-git` clean-clone support, and `verify_archive()`.

**Runtime & Verification Distinction:**
- Analytical full build (`FULL_CODE/build.py`): `64.044s` (`FULL_CODE/artifacts/build_audit.json`) for all `39,769` records + `260` reports.
- Weekly competition detector (`FULL_CODE/detect.py`): `4.408s` offline (sockets blocked) for week `2026-05-11` (`10,233` rows, `FULL_CODE/artifacts/verification.json`); scales linearly up to `37.3s–39.99s` at week 26 (`39,769` rows, Windows laptop CPU benchmark, `<600s` limit).
- Responsive agent ran the full pytest suite: 41 passed. Parent reran 37 application/backend/package tests, plus separate offline, leakage and reproducibility checks. Final integrated release results are recorded in FULL_CODE/artifacts/release_validation.json; offline standalone checks and original-code integrity tests are included.

**Operational & Policy Notes:**
- `SEVERITY_SLA` timeframes in `voice/actions.py` (same-day / 24h / 48h / weekly) are suggested product triage cadences, not official Saffron Retail Group policies or competition SLAs.
- Operator workflow status and optional human annotations in `FULL_CODE/local_state/workflow.db` are local operator assertions excluded from submission packaging and never alter `submission/R5_predictions.csv` or model training.
- Regional PDFs map emoji/Unicode to readable WinAnsi ASCII tags; original feedback text remains untouched in CSVs and dashboard views.

**Known Limitations & External Handoff:**
- Tamil/Marathi critical child-injury recall (`1/5` overall critical recall on a small independent AI-labelled sample) and large-store (*Hyper*) emerging-incident detection (`47%` in held-out simulations) remain key technical limitations.
- Stretch-goal record-level cross-channel deduplication is not implemented (aggregation and flag suppression operate at the `(store, issue, week)` cell level).
- Public evaluator `primary_score = 0.800` (`score.json`) is an in-sample training diagnostic; held-out official validation is `0.943` (w11–13), and hidden-test performance is unknown.
- External handoff: a local release commit and clean-clone archive are prepared after final verification; no registered `teamID` was supplied. Run `python FULL_CODE/package.py --team-id <REGISTERED_ID> [--from-git --require-clean]` to produce `<REGISTERED_ID>_R5.zip`.

Responsive verification: live screenshots inspected at 1440, 768 and 390 px. All eight pages audited at tablet/mobile widths with no horizontal overflow or clipped metric values. This is targeted browser verification, not formal accessibility certification.
