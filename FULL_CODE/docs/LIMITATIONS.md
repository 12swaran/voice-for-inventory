# Known limitations of the frozen engine (classifier v1.1 + detector H_final)

> **Historical report, kept as evidence.** It describes classifier v1.1 and the first detector study. The current classifier (v1.2) reads only the customer's side of call transcripts, so its numbers differ: see [`evidence/validation.json`](evidence/validation.json) and [`evidence/detector_simulation.json`](evidence/detector_simulation.json). The detector settings did not change. Measurement files named below are in [`evidence/previous_model/`](evidence/previous_model/). Files listed under "not shipped" at the end exist only in the research workspace.

**Status: frozen.** The classifier (`FULL_CODE/trained_models/vos_tfidf_v1.joblib`, engine 1.1.0) and the detector (`FULL_CODE/emerging/config.py`: `FINAL_CONFIG` = H_final, `FALLBACK_CONFIG` = EWMA) are not to be changed unless an integration bug is found. Checksums are in `FROZEN_MANIFEST.txt`.

Every number below is measured and comes from the file named next to it. Nothing here is a hidden-test score.

---

## 1. Tamil and Marathi complaints, especially critical ones

**What we measured** (`FINAL_EVALUATION_REPORT.md` §3–4, `evidence/previous_model/handover_checks.json`):

| Language | Official validation score (w11–13) | 4-fold mean | Independent estimate (w14–26) | High/critical recall (official / folds / independent) |
|---|---|---|---|---|
| English | 0.958 | 0.938 | 0.963 | 0.949 / 0.921 / 0.933 |
| Hinglish | 0.960 | 0.931 | 0.918 | 0.909 / 0.903 / 0.947 |
| **Tamil** | **0.854** | **0.870** | **0.826** | 0.889 / 0.870 / 0.875 |
| **Marathi** | **0.887** | **0.853** | **0.856** | 0.867 / **0.770** / 0.800 |

- Tamil and Marathi score **0.07–0.10 below** English and Hinglish in every view.
- Marathi high-or-critical recall is the weakest number we have (0.77 on the fold mean): roughly 1 in 4 serious Marathi complaints is graded too low.
- **Critical** complaints are very rare in the labels:

  | Language | Critical labels (of 3,000) |
  |---|---|
  | English | 14 |
  | Hinglish | 16 |
  | Marathi | 8 |
  | Tamil | 3 |

  Tamil and Marathi critical recall therefore **cannot be measured reliably**:
  - Official validation has 0 Marathi critical rows and only a handful of Tamil ones.
  - On the independent AI-labelled sample, 0 of the Tamil and Marathi critical rows were caught. Two of the 5 missed criticals there are Tamil/Marathi "glass in food injured my child" tickets, where the issue type is also wrong.

**Why:** Tamil and Marathi have 3.6–4.1× fewer training rows than English (379 and 328 vs 1,361 labels) and very varied romanised spellings. The Hugging Face hybrid did not close the gap, so it was not selected.

**What to do in the product (no model change needed):**
- Send every Tamil or Marathi row predicted `high`/`critical`, or flagged `needs_review`, to a human reviewer.
- Send every `needs_review` row in the safety issues IT14–IT18 to the safety owner, whatever the language.
- Show the language on dashboard and regional-report cards, so readers know Tamil/Marathi labels are less certain.
- The real fix, after the competition, is more labelled Tamil and Marathi data, especially critical cases.

**Effect on emerging-issue detection:** an incident whose complaints are mostly Tamil or Marathi is detected later. Some records get another issue type, so the count in the right cell grows more slowly. In the noisy-label simulations (`evidence/previous_model/heldout_by_kind.csv`, kind `noise`), H_final's incident score fell from ~0.66 (clean sudden spikes) to 0.54.

## 2. Large-store anomaly detection

**What we measured** (held-out simulations, 45 planted incidents at Hyper stores; `evidence/previous_model/heldout_simulation_incidents.csv`):

| Method | Detected | Incident score | Mean delay from onset (detected only) |
|---|---|---|---|
| **H_final** | **47%** | **0.26** | 3.4 weeks |
| EWMA (fallback) | 18% | 0.10 | 3.8 weeks |
| H_final on small stores, for comparison | 91% | 0.69 | 2.7 weeks |

**Why:** a Hyper store receives ~49 feedback records a week (Express ~6, Market ~17). A few extra complaints are a large jump for a small store but ordinary noise for a large one. The detector also allows only 3 flags a week chain-wide, so a weak large-store signal loses to clearer ones.

**What to do in the product:** large-store incidents will often surface no earlier than the naive chain-wide rule. Weekly regional reports should still show a per-store trend table for Hyper stores, so a slow rise there is visible even when it is not an official flag. That is a reporting view only; it does not change the detector.

## 3. Simulated performance vs hidden-test performance

| What | Number | What it is |
|---|---|---|
| Public incident (EX-1) lead | +1 week, incident score 0.500 | **Measured with the official scorer**, but only **one** incident |
| Held-out simulations, lead score | 0.589 (real backgrounds 0.557) | **Simulation**: incidents we designed |
| End-to-end simulations, official scorer | 0.600, 0 rejected flags | **Simulation** with real texts; planted incidents were fairly easy |
| Classification, official validation (w11–13) | 0.943 | **Measured** on official labels the model was not trained on |
| Classification, independent estimate (w14–26) | 0.909 | **Estimate** from AI reference labels, not ground truth |
| Classification on weeks 1–13 with the final model | 1.000 | **In-sample** (trained on these labels); not an estimate of anything |
| Primary score | ≈0.75–0.81 | **Projection** only |

Why the hidden result can differ:
1. **We do not know the hidden incidents.** Their number, size, store type and shape are unknown. Each incident moves the lead score in steps of 1/6, so with a few incidents one early or late flag shifts the score a lot. On the public incident's pattern, +2 weeks was not reachable without over-tuning.
2. **The simulations embody our assumptions.** The held-out set used a different generator than tuning (more noise, store effects, volume jitter, real backgrounds). But if hidden incidents look like something we didn't simulate (for example a slow rise across many large stores), performance could be lower. The weak large-store result above is the clearest known case.
3. **The organisers check evidence with the true labels.** All our flags pass with our labels. The chance that ≥2 cited records are truly the flagged issue is **estimated** at ≥0.98 per flag, but that is not verified. A rejected flag would count as no flag.
4. **Weeks 14–26 have no labels.** The classification estimate for that half rests on AI reference labels (0.909) and may differ from the organisers' labels.
5. **Flood factor is safe but not guaranteed.** H_final sent 0.38 flags/week in weeks 1–13 and 0.54 in weeks 14–26, far below the 3/week limit, so a penalty is very unlikely.

## 4. Other limitations

- **Records without a store.** 7,347 records have no `store_id` and name no store locality. They cannot be cited as evidence, and they can't be attributed to a store in routing or regional reports either.
- **Runtime grows with the history.** The weekly command re-classifies all feedback up to the as-of date: week 26 took 40–63 s and 719 MB on our laptop. That is far inside the 10-minute limit, but a much longer history would need caching of past predictions (not needed for the competition).
- **One frozen threshold set.** H_final was tuned for this chain's volume (~1,500 records/week). A very different volume would need re-tuning on development simulations first, following the same freeze-then-test procedure.

## Files not shipped

- FROZEN_MANIFEST.txt
- heldout_simulation_incidents.csv
