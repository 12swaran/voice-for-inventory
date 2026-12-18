# Hackathon Pitch & Five-Minute Demo Flow

## 1. The Pitch (Problem -> Approach -> Proof -> Guardrails)

- **The Problem:** Saffron Retail Group receives `39,769` feedback records across `60` stores, `5` regions, `4` channels (`in_app`, `online_review`, `call_centre_ticket`, `staff_shift_note`), and `4` Latin-script language varieties (English, Hinglish, transliterated Tamil, transliterated Marathi). `10,999` records omit an explicit `store_id`, store volumes vary sharply between *Express* and *Hyper* formats, and real operational crises (broken cold chain, allergen mislabelling, safety hazards) hide inside noisy, code-mixed chatter.
- **Our Approach (Two-Stage Offline Engine + Management Layer):**
  1. **Offline Multilingual Triage Classifier (`vos_tfidf_v1.joblib`, `8 MB`, CPU-only):** Word + character-wb TF-IDF + metadata linear SVMs paired with deterministic policy rules (`max(policy_floor, impact)`, word-anchored critical harm cues, store-routing actionability, and exact-locality store resolution). Runs 100% offline with zero GPU, API, or internet calls (`0.950` classification score on held-out weeks 11–13; only the customer side of call transcripts is read).
  2. **Causal Exposure-Normalised Emerging-Issue Detector (`H_final`):** Estimates each store's expected complaint count from its `12`-week history shrunk toward the leave-one-store-out chain rate (`prior_m=100`) and adjusted for chain/region surges, then combines EWMA (gradual drift), Poisson CUSUM (persistent shifts), and a 1-week Poisson tail (sudden spikes). Caps output at `3` flags/week, suppresses 4-week repeats unless counts double, and cites `>=2` same-week same-store valid evidence IDs (90% of planted incidents found in 1,440 simulated worlds, about 2 false alerts a week).
  3. **Management website (`8` pages + `156` one-page briefs):** Connects each weekly cluster and individual critical/high record to its owning department (`Store Ops`, `Supply Chain`, `Merchandising`, `Digital`, `HR`), ranks concerns with a severity-first 8-factor priority, exports deterministic one-page regional briefs (plus appendices with every escalation), and isolates human annotations/triage status in SQLite (`FULL_CODE/local_state/workflow.db`) without touching official predictions.

## 2. Five-Minute Live Demo Flow

Follow the [setup instructions](../../README.md) first. Then start with `python FULL_CODE/dashboard.py`. Process any alternative dataset before the demo (about 90 s), then switch to it live.

1. **Home (45 s).** Keep Every region and the latest week selected. Read the sentence at the top, then **Fix these first**: each problem with its team, next step and change since last week. Open **Warnings → Replay a store over time**, pick Kankarbagh and press **Replay**. The six-week window stops at the first warning on 11 May. Select **East region** to show that five of six regional reports came from one store. Choose **Next week** to see 25 at Kankarbagh, then open the original reports.
2. **Warnings (75 s).** Choose the week of `11 May 2026`: 5 complaints at Saffron Market Kankarbagh when fewer than 1 was expected, one week before the naive detector. Open "How the system decided" for the EWMA, CUSUM and spike values. Move to `18 May` (25 complaints) to show it was real.
3. **What to fix and Reports (60 s).** Show the warning above the problems, most urgent first. Open a problem to show its team and the messages behind it. Open the East brief: one page, trend arrows, and an appendix with every escalation. Mention the chain-wide brief for online orders.
4. **Try it (60 s).** Test a complaint the judges invent. Then switch to the alternative dataset and show the alerts, taxonomy and reports change without retraining.
5. **For judges (60 s).** Choose **Use a week that has a warning**. Run the official detector live for 11 May and show "Matches what the dashboard shows: Yes, exactly". In **Find a store → Search all messages**, choose **All weeks** and find `FB-3VUO4DET`. Close on **Scores and precision**.

### Emailing the teams

Open **Reports → Email the teams**. Each team (Store Ops, Supply Chain, Merchandising, Digital, HR) has its own email for the week, from every region. Press **Preview** on Store Ops to show the plain list and the attached one-page team report. Put your own address on a team, tick it and press **Send 1 email**; the confirm step names every recipient before anything goes out.

### Ghost Manager demo

Open **Reports → Ghost Manager** and press **Start a practice incident**. Zenvo chooses a store with no refrigeration complaints in the latest week of the active dataset. The detector checks the week before and after adding six reviews and six shift notes in memory. Watch the live results, then open a cited ID in the report. If no eligible store produces a warning, the demo explains why it stopped. Press **Reset** to clear it.

For a real example choose **6–12 July 2026 → Reports → Ghost Manager → Saffron Market RS Puram**. Three customer calls and one shift note mention refrigeration. Open `FB-QCLDQEMR` to check the shift note. Staff reported soft curd in freezer 3. Maintenance records would be needed to establish a mechanical cause.

Point out the mode badge. Gemini chooses checks and supporting evidence when the dedicated key is available. Offline mode follows the local checklist. Both use the same detector, original records and verification rules.

## 3. What to say honestly

- The hidden-test score is unknown. Our honest estimate on the public labels is **0.773** primary (out-of-fold classification 0.955, lead score 0.500). The evaluator prints 0.800 only because the model was trained on those labels.
- Precision on held-out weeks 11-13: 98.3% of 417 records we marked actionable truly were; 99.0% of 102 actionable high/critical records.
- Confidence and alarm strength rank results. They are not probabilities.
- Known weak spots: Tamil and Marathi critical complaints, and small incidents in large Hyper stores (69% found in simulations). Critical items always go to a person.
- If a judge's Marathi or Tamil complaint gets the wrong category, show the human review flag and say so.
