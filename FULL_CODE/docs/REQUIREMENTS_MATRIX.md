# Requirements matrix

Commands and outputs for each point are in [`README_COMPLIANCE_AUDIT.md`](README_COMPLIANCE_AUDIT.md).

## Official requirements

| Requirement | Status | Where | Tests |
|---|---|---|---|
| Issue type, severity and actionable for all 39,769 records | Done | `submission/R5_predictions.csv`, `FULL_CODE/vos_classifier/` | `test_integration.py`, `test_engine_offline.py` |
| One-page brief per region per week: top five, quotes, stores, trend arrow | Done | `FULL_CODE/voice/reports.py`, `FULL_CODE/artifacts/reports/` | `test_briefs.py` |
| Routing to an owner, severity, stated escalation rule | Done | `FULL_CODE/voice/escalation.py`, `FULL_CODE/voice/actions.py` | `test_briefs.py`, `test_repository.py` |
| Emerging issues without future data, at least 2 records each, at most 3 a week | Done | `FULL_CODE/detect.py`, `submission/R5_emerging_flags.csv` | `test_detector_leakage.py`, `test_timestamps.py`, `FULL_CODE/verify.py` |
| Official score and precision statement | Done | `FULL_CODE/artifacts/score.json`, `FULL_CODE/docs/evidence/score_oof.json` | `test_repository.py`, `test_dashboard_extended.py` |
| Stretch goal: the same incident from several channels appears once | Done by rule (store, issue, 7 days); not proof that it is one event | `FULL_CODE/voice/incidents.py` | `test_incidents.py` |
| Offline, CPU only, no paid service | Done | whole repository | `test_engine_offline.py`, `test_api.py` |
| ZIP with the allowed layout | ZE26R32_RT05.zip | `FULL_CODE/package.py` | `test_package_extended.py`, `test_compliance.py` |
| Participant Coding Guidelines | See setup, attribution, exclusions and checks in the [README](../../README.md) | | |

## Planned Phase-0 features

The feature catalog itself was not available. Features 2 and 4 are listed by what the team's fix list says about them.

| Feature | Status | Reason and evidence |
|---|---|---|
| 1. Keep only the customer's lines in call transcripts | Done | Better on held-out weeks: 0.943 to 0.950 ([evidence](evidence/text_preparation.json)) |
| 1. Expand staff shorthand | Deviated: built, off | It lowered the score ([evidence](evidence/text_preparation.json)) |
| 2. Multilingual classification with company severity minimums | Done | [evidence](evidence/validation.json) |
| 3. Safety words lock severity to high | Deviated: such records go to Needs review | Only 5 of 34 such labelled records were truly serious ([evidence](evidence/safety_word_audit.json)) |
| 4. Early warning, 3-week repeat limit, footfall normalisation | Deviated: 4 weeks, expected counts | [ARCHITECTURE.md, section 3](ARCHITECTURE.md) |
| 5. Higher score when channels agree | Deviated: built, off | Too many false alerts ([evidence](evidence/channel_boost.json)) |
| 6. Unified incident card | Done | Website, What to fix |
| 7. One-page brief with trend arrows | Done | `FULL_CODE/voice/reports.py` |
| 8. Responsibility view with precision and languages | Done | Website, For judges, "Scores and precision" |
| Settings files, `run_all.py`, API | Done | `FULL_CODE/configs/`, `FULL_CODE/run_all.py`, `FULL_CODE/api/main.py` |
| Gate: local score of at least 0.80 | **Not met honestly** | 0.773 out-of-fold; 0.800 only in-sample |
