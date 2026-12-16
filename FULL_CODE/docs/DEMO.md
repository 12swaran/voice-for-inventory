# Hackathon Pitch & Five-Minute Demo Flow

## 1. The Pitch (Problem -> Approach -> Proof -> Guardrails)

- **The Problem:** Saffron Retail Group receives `39,769` feedback records across `60` stores, `5` regions, `4` channels (`in_app`, `online_review`, `call_centre_ticket`, `staff_shift_note`), and `4` Latin-script language varieties (English, Hinglish, transliterated Tamil, transliterated Marathi). `10,999` records omit an explicit `store_id`, store volumes vary sharply between *Express* and *Hyper* formats, and real operational crises (broken cold chain, allergen mislabelling, safety hazards) hide inside noisy, code-mixed chatter.
- **Our Approach (Two-Stage Offline Engine + Management Layer):**
  1. **Offline Multilingual Triage Classifier (`vos_tfidf_v1.joblib`, `6.97 MB`, CPU-only):** Word + character-wb TF-IDF + metadata linear SVMs paired with deterministic policy rules (`max(policy_floor, impact)`, word-anchored critical harm cues, store-routing actionability, and exact-locality store resolution). Runs 100% offline with zero GPU, API, or internet calls (`0.943` classification score on official weeks 11–13 validation; `0.909` on an independent AI-labelled estimate).
  2. **Causal Exposure-Normalised Emerging-Issue Detector (`H_final`):** Estimates each store's expected complaint count from its `12`-week history shrunk toward the leave-one-store-out chain rate (`prior_m=100`) and adjusted for chain/region surges, then combines EWMA (gradual drift), Poisson CUSUM (persistent shifts), and a 1-week Poisson tail (sudden spikes). Caps output at `3` flags/week, suppresses 4-week repeats unless counts double, and cites `>=2` same-week same-store valid evidence IDs (`0.908` detection coverage and `0.589` lead score in held-out simulations; `+1` week lead on public worked example `EX-1`).
  3. **Operator Product (`8`-page Streamlit Dashboard + `130` Regional HTML/PDF Briefs):** Connects each weekly cluster and individual critical/high record to its owning department (`Store Ops`, `Supply Chain`, `Merchandising`, `Digital`, `HR`), ranks concerns with a severity-first 8-factor priority, exports deterministic one-page regional briefs (plus full escalation appendices), and isolates human annotations/triage status in SQLite (`FULL_CODE/local_state/workflow.db`) without touching official predictions.

## 2. Five-Minute Live Demo Flow

1. **Executive overview (1 min):**
   - Start at `Executive overview` (`python FULL_CODE/dashboard.py`). Show the weekly feedback volume vs actionable vs high/critical trend and regional complaint rates. Explain why raw complaint counts mislead across *Express* vs *Hyper* stores (`complaint_rate_pct` uses scoped feedback exposure; missing prior week shows `Unavailable` rather than `0`).
2. **Emerging intelligence — Public Example `EX-1` (1 min):**
   - Switch week to `11 May 2026` (`2026-05-11`) and open `Emerging intelligence`.
   - Show the `IT17` alert at `Saffron Market Kankarbagh (ST-D69EG)`: `5` observed vs `0.60` expected (`ewma, cusum`), `1` week ahead of the naive chain-wide detector (`2026-05-18`). Inspect the causal history chart (strictly truncated at the selected week's Sunday) and drill into the 5 original cited feedback quotes.
3. **Regional intelligence & Printable One-Page Briefs (1 min):**
   - Open `Regional intelligence`, select `East` for `2026-05-11` (or `2026-05-18`), preview the HTML brief, and download the native vector PDF (`FULL_CODE/artifacts/reports/2026-05-11_East.pdf`).
   - Point out Page 1 (top 5 concerns, 2 quotes each, affected stores, signed `pp` trend delta, emerging alerts, immediate escalations) and Page 2+ (Full Escalation Appendix ensuring zero critical/high rows are silently dropped).
4. **Store intelligence & Department action centre (1 min):**
   - Open `Store intelligence` for `ST-D69EG` to compare store operational rate vs regional average.
   - Open `Department action centre`: contrast statistical 2-evidence emerging alerts with individual `CRITICAL`/`HIGH` escalations (which escalate immediately regardless of volume). Show suggested category investigation steps and update a local workflow status (noting suggested timeframes are product guidance, not official retail SLAs, and recorded statuses are operator assertions).
5. **Needs Review & Evaluation transparency (1 min):**
   - Open `Needs Review`, filter to `Serious multilingual (non-en high/critical)`, explain `issue_margin < 0.539` (a margin triage signal, not a probability), heuristic language tags, and fuzzy store handling (`text_fuzzy` excluded from official evidence). Show how an optional human correction logs to `FULL_CODE/local_state/workflow.db` without altering `submission/R5_predictions.csv`.
   - End on `Evaluation & transparency`: state measured validation (`0.943` official w11–13, `0.909` independent AI estimate, `0.800` in-sample diagnostic on `score.json`), honest precision statement (`97.4%` actionable / `97.2%` high-critical actionable on w11–13 validation; `100%` in-sample on training labels), unknown hidden-test performance, and the Tamil/Marathi critical recall + large-store detection limitations.
