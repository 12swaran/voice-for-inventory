# Hackathon Pitch & Five-Minute Demo Flow

## 1. The Pitch (Problem -> Approach -> Proof -> Guardrails)

- **The Problem:** Saffron Retail Group receives `39,769` feedback records across `60` stores, `5` regions, `4` channels (`in_app`, `online_review`, `call_centre_ticket`, `staff_shift_note`), and `4` Latin-script language varieties (English, Hinglish, transliterated Tamil, transliterated Marathi). `10,999` records omit an explicit `store_id`, store volumes vary sharply between *Express* and *Hyper* formats, and real operational crises (broken cold chain, allergen mislabelling, safety hazards) hide inside noisy, code-mixed chatter.
- **Our Approach (Two-Stage Offline Engine + Management Layer):**
  1. **Offline Multilingual Triage Classifier (`vos_tfidf_v1.joblib`, `8 MB`, CPU-only):** Word + character-wb TF-IDF + metadata linear SVMs paired with deterministic policy rules (`max(policy_floor, impact)`, word-anchored critical harm cues, store-routing actionability, and exact-locality store resolution). Runs 100% offline with zero GPU, API, or internet calls (`0.950` classification score on held-out weeks 11–13; only the customer side of call transcripts is read).
  2. **Causal Exposure-Normalised Emerging-Issue Detector (`H_final`):** Estimates each store's expected complaint count from its `12`-week history shrunk toward the leave-one-store-out chain rate (`prior_m=100`) and adjusted for chain/region surges, then combines EWMA (gradual drift), Poisson CUSUM (persistent shifts), and a 1-week Poisson tail (sudden spikes). Caps output at `3` flags/week, suppresses 4-week repeats unless counts double, and cites `>=2` same-week same-store valid evidence IDs (90% of planted incidents found in 1,440 simulated worlds, about 2 false alerts a week).
  3. **Management website (`7` workspaces + `156` one-page briefs):** Connects each weekly cluster and individual critical/high record to its owning department (`Store Ops`, `Supply Chain`, `Merchandising`, `Digital`, `HR`), ranks concerns with a severity-first 8-factor priority, exports deterministic one-page regional briefs (plus appendices with every escalation), and isolates human annotations/triage status in SQLite (`FULL_CODE/local_state/workflow.db`) without touching official predictions.

## 2. Five-Minute Live Demo Flow

Start with `python FULL_CODE/dashboard.py`. Process any alternative dataset before the demo (about 90 s), then switch to it live.

1. **Overview (45 s).** Keep All regions and the latest reporting week selected. Read the top issue, six-week change and owner. Expand the first priority to show its original feedback. Choose **Store replay**, then Kankarbagh and press **Replay**. The six-week window stops at the first alert on 11 May. Select **East region** to show that five of six regional reports came from one store. Choose **Next week** to see 25 at Kankarbagh. Open **View evidence** for the original reports. Replay controls are local. To investigate the alert in the workspace, expand **Open evidence from a replay week**, choose 11 May and press **View evidence and routing**.
2. **Emerging issues (75 s).** Choose the week of `11 May 2026`: 5 complaints at Saffron Market Kankarbagh when fewer than 1 was expected, one week before the naive detector. Open "How the system decided" for the EWMA, CUSUM and spike values. Move to `18 May` (25 complaints) to show it was real.
3. **Action centre and Weekly reports (60 s).** Show the store alert queue above the ranked incidents. Open an incident card to show its owner and linked reports. Open the East brief: one page, trend arrows, and an appendix with every escalation. Mention the chain-wide brief for online orders.
4. **Data workspace (60 s).** Classify a complaint the judges invent. Then switch to the alternative dataset and show the alerts, taxonomy and reports change without retraining.
5. **Evaluation lab (60 s).** Choose **Try an alert week**. Run the official detector live for 11 May and show "Matches the dashboard exactly". In **Explore → Search feedback**, find `FB-3VUO4DET` across all weeks. Close on the scores page.

### Ghost Manager demo

Open **For judges → Ghost Manager** and press **Simulate new incident**. The classifier and warning finder run on a copy of the original week of 21 September. Six simulated reviews and six simulated shift notes change the Gariahat case. Watch the store indicator and live results, then open a cited ID under **Evidence**. Reset the simulation to clear it.

For a real example choose **6–12 July 2026 → Warnings → Saffron Market RS Puram**. Three customer calls and one shift note mention refrigeration. Open `FB-QCLDQEMR` to check the shift note. Staff reported soft curd in freezer 3. Maintenance records would be needed to establish a mechanical cause.

Point out the mode badge. Gemini chooses checks and supporting evidence when the dedicated key is available. Offline mode follows the local checklist. Both use the same detector, original records and verification rules.

## 3. What to say honestly

- The hidden-test score is unknown. Our honest estimate on the public labels is **0.773** primary (out-of-fold classification 0.955, lead score 0.500). The evaluator prints 0.800 only because the model was trained on those labels.
- Precision on held-out weeks 11-13: 98.3% of 417 records we marked actionable truly were; 99.0% of 102 actionable high/critical records.
- Confidence and alarm strength rank results. They are not probabilities.
- Known weak spots: Tamil and Marathi critical complaints, and small incidents in large Hyper stores (69% found in simulations). Critical items always go to a person.
- If a judge's Marathi or Tamil complaint gets the wrong category, show the human review flag and say so.
