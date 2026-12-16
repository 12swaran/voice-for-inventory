# Architecture and Design Decisions

Voice-of-Store separates **competition inference and weekly detection** from **management analytics, reporting, and local operator triage** so interactive exploration never alters submitted predictions or classifier training data.

## 1. System Layers & Separation of Concerns

1. **Competition Classifier (`FULL_CODE/vos_classifier/`, `FULL_CODE/train_final.py`)**
   - Production model: `FULL_CODE/trained_models/vos_tfidf_v1.joblib` (v1.1.0, `6.97 MB`, SHA-256 verified in `vos_tfidf_v1.sha256`).
   - Features (`45,220` dimensions): word TF-IDF (1–2 grams), character-wb TF-IDF (2–5 grams), and bounded metadata indicators (channel, rating, word-length bins, store-known flags). Never reads `feedback_id`, timestamps, raw `store_id` strings, or store attributes.
   - Linear SVMs (`C=3.0`): `issue_type` (`class_weight="balanced"`), `severity` (`class_weight="balanced"`, `high_bias=0.2`), and decomposed `actionable` specificity (`class_weight=None`), followed by deterministic policy rules (`severity_floor`, `non_issue`, `store_routing`, word-anchored `critical_harm` / `critical_harm_ext`).
   - Store resolution (`vos_classifier/stores.py`): explicit `store_id` (`store_id`, `evidence_ok=True`) -> exact locality match from `store_name` (`text_exact`, `evidence_ok=True`) -> conservative fuzzy match (`text_fuzzy`, `evidence_ok=False`, never cited as official evidence) -> `ambiguous` / `unresolved`.
   - Language tags (`en`, `hi`, `ta`, `mr`) are heuristic estimates from `vos_classifier/langid.py` for diagnostic breakdown and review surfacing.
   - `needs_review`: deterministic margin flag (`issue_margin < 0.539`, the 20th percentile on weeks 11–13 official validation); it is a triage margin signal, not a calibrated probability.

2. **Frozen Emerging-Issue Detector (`FULL_CODE/emerging/`, `FULL_CODE/detect.py`)**
   - Preserved `FINAL_CONFIG` (`H_final_ewma+cusum+week` in `FULL_CODE/emerging/config.py`):
     - Expected count `lambda`: store's preceding `12`-week issue rate shrunk toward leave-one-store-out chain rate (`prior_m=100.0`) times current-week store feedback volume, multiplied by leave-one-store-out regional/chain excess (`>= 1.0`).
     - Three causal signals (warm-up `min_week=4`): EWMA (`alpha=0.3`, `L=6.0`), Poisson CUSUM (`rho=3.0`, `h=7.0`), and single-week Poisson tail (`P(X >= count) <= 1e-6`, threshold `6.0` on scaled statistic).
     - Selection: cell score `max(part / threshold) >= 1.0`, at least `2` same-week same-store citable records (`evidence_ok=True`), at most `3` flags per week (tie-broken by `store_name`, `issue_type_id`), and `4`-week repeat suppression unless weekly count doubles (`worsen=2.0`).
   - `confidence` (`1 - exp(-score / 6.0)`) is a monotonic ranking squash in `[0, 1]`, not a calibrated probability.

3. **Analytical Build & Management Layer (`FULL_CODE/build.py`, `FULL_CODE/voice/`)**
   - `voice/backend.py`: validates `feedback.csv`, `store_master.csv`, `issue_taxonomy.csv`, `week_calendar.csv`, `feedback_labels_train.csv`, and 1:1 enriched preservation (`validate`, `validate_refs`, `validate_labels`, `validate_enriched`).
   - `aggregate()` and `rate_comparison()`: reusable exposure-normalised rollups (`complaint_rate_pct` over scoped feedback exposure; observed-only `complaints_per_10k_footfall`). Missing prior-week exposure yields `NaN` (`Unavailable`) rather than fabricated `0`.
   - `compute_priority()`: management triage score = `100 * SEVERITY[max_severity]` (`100`/`200`/`300`/`400`) + 8 bounded terms totaling at most `95` extra points (severity intensity `<=10`, actionability `<=15`, log-volume `<=15`, complaint rate `<=15`, positive rate trend `<=10`, affected stores `<=10`, emerging status `+10`, valid evidence `<=10`). Severity bands therefore strictly dominate (`min critical 400.0 > max high 395.0`). This formula is a dashboard/report ranking choice and never affects `H_final` or `submission/`. The dashboard Evaluation tab documents this same formula.
   - `voice/actions.py`: taxonomy-mapped proposed investigation steps and verification checklists. **Product-policy note:** `SEVERITY_SLA` labels (immediate same-day, 24h, 48h, weekly cadence) are **suggested product triage timeframes**, not official Saffron Retail Group policies or competition SLAs, and generated action strings represent proposed next steps rather than completed executions.
   - `voice/reports.py`: deterministic HTML + native vector PDF-1.4 weekly regional briefs (`130` HTML + `130` PDF across `26` weeks × `5` regions). Page 1 holds KPIs, uncertainty/unresolved counts, top 5 operational concerns (with 2 evidence quotes, affected stores, signed `pp` trend delta vs previous week, and proposed actions), emerging alerts, and up to `3` immediate escalations; Page 2+ holds a Full Escalation Appendix whenever a region-week has `>3` critical/high records (all `130` region-weeks in the full 26-week build include this appendix). PDFs map emoji/Unicode to readable ASCII tags for Helvetica WinAnsi safety; raw text remains intact in CSVs and the dashboard.

4. **Local Operator State & Dashboard (`FULL_CODE/voice/workflow.py`, `FULL_CODE/app.py`, `FULL_CODE/dashboard.py`)**
   - 8-page Streamlit application reading generated `FULL_CODE/artifacts/` and persisting operator workflow statuses and optional human annotations in `FULL_CODE/local_state/workflow.db` (SQLite, WAL mode, honouring `VOS_WORKFLOW_DB` for isolated tests).
   - Human annotations and workflow statuses are stored strictly separately and excluded from submission packaging; official `submission/R5_predictions.csv`, `feedback_enriched.csv`, and model training inputs are never modified.

## 2. Runtime Distinction: Analytical Build vs Weekly Detector

| Path | Command | Scope & Behaviour | Observed Timing |
|---|---|---|---|
| **Analytical full build** | `python FULL_CODE/build.py --data data` | Validates all CSVs, classifies all `39,769` rows, enriches, builds 26-week cube, runs `H_final`, writes `FULL_CODE/artifacts/*` (incl. 130 HTML + 130 PDF reports) and `submission/*`. | `64.044s` (`FULL_CODE/artifacts/build_audit.json`) |
| **Weekly competition detector** | `python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}` | Reads references solely from `--feedback`'s folder, truncates strictly before next Monday (`created_at <= Sunday 23:59:59`), re-classifies cumulative rows up to `--as-of`, derives prior suppression state causally, writes only the target week's flags. | `4.408s` for week `2026-05-11` (`10,233` rows, `verification.json`); scales linearly to `37.3s–39.99s` at week 26 (`39,769` rows, Windows laptop CPU benchmark, `<600s` limit). |

## 3. Observed Local Verification & Evaluation Boundaries

- **Dataset & enrichment counts (`FULL_CODE/artifacts/build_audit.json`, `feedback_enriched.csv`)**: `39,769` records (`13,340` in-app, `9,602` online reviews, `8,480` call-centre tickets, `8,347` staff shift notes), `0` schema/join errors, `28,770` explicit `store_id`, `3,650` `text_exact` (`32,420` `evidence_ok`), `2` `text_fuzzy` (not evidence-eligible), `7,347` `unresolved`. `12` total `H_final` flags (`5` in weeks 1–13, `7` in weeks 14–26), `12/12` valid under `EvidenceChecker`.
- **Official evaluator on public training labels (`FULL_CODE/artifacts/score.json`)**:
  - `primary_score = 0.800` (`classification_score = 1.000` **in-sample** on the 3,000 public training labels; `lead_score = 0.500`, `+1` week on `EX-1` `IT17` at `ST-D69EG`; `5/5` scored-half flags evidence-valid; `avg_flags_per_week = 0.3846`, `flood_factor = 1.0`).
  - Precision statement (in-sample): `100.0%` (`1,776/1,776`) predicted actionable records truly actionable; `100.0%` (`448/448`) actionable high/critical truly actionable. `flag_precision = 0.4` reflects `2/5` scored-half flags overlapping the single disclosed public incident `EX-1` (the other 3 flags in `2026-05-25` cannot be checked without hidden incident truth).
- **Separate validation & simulation measurements (`research/` handover records)**:
  - Official chronological validation (train weeks 1–10 -> score weeks 11–13, `n=734`, `research/classifier/results/handover_checks.json`): `0.943` (`0.942998`) classification score; `91.9%` (`0.9191`) high/critical recall; `81.8%` (`9/11`) critical recall; precision statement `97.4%` (`421` escalated) and `97.2%` (`107` high/critical escalated).
  - 4-fold chronological mean (`n=2,209`): `0.923` (`0.9227`). Independent AI-reference estimate (weeks 14–26, `n=420`, not official truth): `0.909` (`0.9087`).
  - Held-out `H_final` detector simulations: `0.908` (~`91%`) detection coverage, `0.589` lead score (`0.557` on real-data backgrounds), `1.97` (~`2.0`) false alerts/week on incident-free null worlds.
- **Reproducibility & leakage (`FULL_CODE/artifacts/verification.json`, `FULL_CODE/tests/`)**:
  - Offline sockets-blocked weekly execution matches `submission/R5_emerging_flags.csv`.
  - Disguised input check (`SHOP-###` store IDs, `ROW-######` feedback IDs, `+37` week shift, shuffled row order) reproduces identical flags.
  - Leakage suite covers classifier row independence, all 26 weekly prefixes, a 2,400-record future spike, and CLI Sunday truncation.

## 4. Known Limitations & External Handoff Items

- **Hidden-test uncertainty:** Hidden weeks 14–26 labels and the 3 planted hidden emerging incidents are unknown; in-sample (`1.000`), validation (`0.943`), AI-reference (`0.909`), and simulation (`0.908` / `0.589`) numbers do not guarantee hidden-test scores.
- **Multilingual critical recall:** Tamil and Marathi score `0.07–0.10` below English/Hinglish (`0.854` / `0.887` vs `0.958` / `0.960` on weeks 11–13 validation), and Tamil/Marathi critical child-injury narratives showed `1/5` overall critical recall on the small independent AI-labelled sample (`n=420`). Dashboard `Needs Review` surfaces non-English high/critical records for human review.
- **Large-store emerging detection:** High-volume *Saffron Hyper* stores (~49 feedback/week) achieved `47%` detection (`0.26` incident score) in held-out simulations vs `91%` (`0.69`) on small stores, because small spikes blend into large-store baseline noise and compete for the 3-flag/week budget.
- **Cross-channel incident de-duplication (stretch goal):** `H_final` and `summary()` aggregate across all 4 channels per `(store, issue, week)` cell, but record-level semantic deduplication across channels is not implemented.
- **Unverified feedback & unresolved stores:** `7,347` records lack a resolvable store and cannot support official emerging-flag evidence or regional attribution.
- **External packaging & guidelines:** A local release repository is initialized and committed after final verification and no registered `teamID` was supplied (keep `--team-id` placeholder until final registration). Complete official *Participant Coding Guidelines* were not supplied; packaging follows `original/README.md` and `FULL_CODE/package.py --from-git` provides clean-clone packaging once committed.
