# R5 emerging-issue detector: experiments and recommendation

> **Historical report, kept as evidence.** It describes classifier v1.1 and the first detector study. The current classifier (v1.2) reads only the customer's side of call transcripts, so its numbers differ: see [`evidence/validation.json`](evidence/validation.json) and [`evidence/detector_simulation.json`](evidence/detector_simulation.json). The detector settings did not change. Measurement files named below are in [`evidence/previous_model/`](evidence/previous_model/). Files listed under "not shipped" at the end exist only in the research workspace.

> **Status: FROZEN (team decision).** H_final is the primary detector and EWMA (`FALLBACK_CONFIG`) the fallback. Neither changes unless an integration bug is found. Checksums: `FROZEN_MANIFEST.txt`. Known limitations: [`LIMITATIONS.md`](LIMITATIONS.md).

**Use `H_final`: an accumulating hybrid detector.** Each store × issue × week is compared with a learned expected count. A flag is raised when any of three signals crosses its own threshold: a smoothed trend (EWMA), a running excess (CUSUM) or this week's spike (Poisson tail). At most 3 flags are raised per week, every flag cites at least 2 checked feedback records, and a flag is not repeated for 4 weeks unless the incident gets twice as bad. It is frozen in [`FULL_CODE/emerging/config.py`](../emerging/config.py) (`FINAL_CONFIG`) and runs with:

```
python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}
```

It is deterministic, CPU-only and offline. It uses no LLMs, no Hugging Face models and no network, and it reuses the committed TF-IDF classifier unchanged.

Every number below was measured by a script in `FULL_CODE/experiments/detector/` and is stored in `results/detector/` under the folder described in `experiments/README.md`. Simulation numbers come from simulated incidents, not from the hidden test set.

---

## 1. Plain-language summary of what we did

1. **Built one clean table** of all 39,769 feedback records, with our classifier's labels, the store, the region, the store size and the week.
2. **Found the store for every record we could.**
   - 28,770 records carry a `store_id`.
   - 3,650 more name a store's locality exactly in the text (for example "Kothrud"). The official evidence check accepts exactly these.
   - We also tried fuzzy text matching (2 records). We never use those as evidence because the official check would reject them.
3. **Counted complaints** per store, per issue and per week, including the weeks with zero complaints.
4. **Asked "is this more than normal?"** in 8 different ways (experiments A–H in section 3). "Normal" ranged from simple averages to a statistical expected count that allows for:
   - the store's own history
   - how busy the store is this week
   - what the whole chain is seeing this week
5. **Tested every method on things we know the answer to:**
   - the one public incident (IT17 at one store)
   - thousands of simulated incidents planted in simulated or real backgrounds (14 scenario types)
   - "null" worlds with no incident at all, to count false alarms
6. **Tuned only on development simulations, then froze the settings,** and measured everything again on a separate held-out set of simulations built differently (more noise, different store effects, different seeds).
7. **Checked the rules:**
   - every flag passes the official evidence check
   - no future data is ever used
   - disguised data (new ids, shifted dates) gives the same flags
   - each weekly run stays well inside 10 minutes on a laptop CPU

## 2. The official scoring, in one paragraph

Primary score = 0.6 × classification + 0.4 × lead score.

For each incident, lead = (week the naive rule first fires) − (our first valid flag week), clipped to −2…+4. The incident score is (lead + 2)/6. Flagging at the same week as the naive rule scores 0.333, and 1 week earlier scores 0.5.

The lead score is multiplied by a flood factor, min(1, 3 / flags per week), so more than 3 flags a week is penalised. A flag only counts if it cites ≥2 feedback ids from that store, that week and that issue type (scored with the organisers' true labels).

So the goal is: **flag real incidents 1–4 weeks before the naive chain-wide rule, with ≤3 trustworthy flags a week.**

## 3. Methods compared (each tuned to one frozen representative)

| ID | Method | How it decides "abnormal" |
|---|---|---|
| A1 | Original baseline (pack `baseline.py`, keyword classifier) | count > mean + 3·sd of the store's previous weeks |
| A2/A3 | Same rule, our classifier (A2: rows with store_id only; A3: all citable rows) | same |
| B | Growth ratio | this week ≥ 4× expected, with chain adjustment |
| C | z-score on feedback rate × footfall | z ≥ 3 |
| D | EWMA (α 0.3, L 5.5) | smoothed standardised excess over expected count |
| E | Poisson CUSUM (ρ 4, h 7, chain adjusted) | cumulative excess over expected count |
| F/G | Poisson tail on this week (thr 4; G with chain adjustment) | P(count ≥ observed) is tiny |
| **H_final** | **Hybrid: EWMA (L 6) + CUSUM (ρ 3, h 7) + Poisson week (thr 6), chain adjusted** | **max of each part's score / its own threshold ≥ 2** |
| H_max | Same hybrid, lower thresholds + rolling budget up to 5/week | more sensitive, more alerts |

"Expected count" (all of B, D–H) = the store's 12-week share of this issue, shrunk toward the chain average (prior = 100 records), × this week's feedback volume at that store. It is then divided by a chain-wide factor so that a chain-wide surge (for example an app outage) is not blamed on one store. This "expected" normalisation beat raw counts, feedback rate, footfall and smoothed rates in development (`tuning_2b.csv`).

## 4. Results

### 4.1 Public incident (EX-1: IT17, onset 2026-04-27, naive rule fires 2026-05-18)

Official `evaluate.py`, weeks 1–13 (`final_public_results.json`, `official_score_final_submission.json`):

| Method | First valid flag | Lead | Incident score | Flags/week (wk 1–13) | Flood | Rejected flags |
|---|---|---|---|---|---|---|
| A1 original baseline | 2026-05-18 | 0 | 0.333 | 2.08 | 1.0 | 0 |
| A3 baseline rule, our labels | 2026-05-18 | 0 | 0.333 | 2.08 | 1.0 | 0 |
| B growth, C z-score, F/G Poisson | 2026-05-18 | 0 | 0.333 | 0.3–2.1 | 1.0 | 0 |
| D EWMA, E CUSUM | 2026-05-11 | +1 | 0.500 | ≤1 | 1.0 | 0 |
| **H_final** | **2026-05-11** | **+1** | **0.500** | **0.38** | **1.0** | **0** |
| H_max | 2026-05-11 | +1 | 0.500 | 1.6 | 1.0 | 0 |

Why not +2? In week 6 the store had only 3 IT17 complaints. That cell ranked between 7th and 49th of ~5,000 store × issue cells across the methods, the same as ordinary noise. Flagging it would have meant flooding the budget or fitting the settings to this one incident, which the brief forbids. We did not tune for it.

### 4.2 Held-out simulations (settings frozen before these were run)

`heldout_simulation_results.csv`, `heldout_real_background_results.csv`. The worlds were built with a different generator than development: more noise, store effects and volume jitter, plus real-data backgrounds with planted incidents. There are 11 incident types and 4 null types.

| Method | Lead score | Lead score, real backgrounds | Detection rate | Flags/week | False alerts/week (null worlds) | Alert precision |
|---|---|---|---|---|---|---|
| A3 baseline rule | 0.448 | 0.438 | 0.706 | 3.00 | 3.00 | 0.05 |
| B growth | 0.486 | 0.435 | 0.760 | 1.18 | 1.27 | 0.13 |
| C z-score footfall | 0.495 | 0.434 | 0.750 | 3.00 | 3.00 | 0.06 |
| F Poisson | 0.513 | 0.478 | 0.800 | 1.95 | 2.24 | 0.08 |
| G Poisson + chain | 0.498 | 0.457 | 0.773 | 1.60 | 1.78 | 0.10 |
| D EWMA (fallback) | 0.566 | 0.538 | 0.856 | 1.21 | 1.32 | 0.15 |
| E CUSUM | 0.570 | 0.535 | 0.890 | 1.50 | 1.87 | 0.10 |
| **H_final** | **0.589** | **0.557** | **0.908** | **1.58** | **1.97** | **0.10** |
| H_max | 0.625 | 0.602 | 0.930 | 2.66 | 2.88 | 0.08 |

Incident score by scenario (held-out, `heldout_by_kind.csv`):

| Scenario | A3 baseline | D EWMA | E CUSUM | **H_final** | H_max |
|---|---|---|---|---|---|
| sudden spike | 0.63 | 0.64 | 0.66 | **0.66** | 0.67 |
| ramp then spike | 0.66 | 0.66 | 0.66 | **0.66** | 0.67 |
| gradual rise | 0.27 | 0.55 | 0.58 | **0.59** | 0.67 |
| persistent low level | 0.27 | 0.52 | 0.53 | **0.51** | 0.61 |
| small store | 0.24 | 0.72 | 0.60 | **0.69** | 0.73 |
| large store | 0.20 | 0.10 | 0.22 | **0.26** | 0.36 |
| unseen issue at store | 0.48 | 0.75 | 0.68 | **0.73** | 0.77 |
| spreading to stores | 0.54 | 0.59 | 0.58 | **0.58** | 0.59 |
| noisy labels | 0.48 | 0.51 | 0.55 | **0.54** | 0.56 |
| missing store ids | 0.45 | 0.47 | 0.45 | **0.48** | 0.49 |
| competing incidents | 0.54 | 0.60 | 0.64 | **0.65** | 0.66 |

What this says:
- On sudden spikes every method is about equal (~0.65). The gain from H_final comes from **gradual, persistent and small-store incidents**: it scores roughly twice the baseline on these.
- **Large stores** are hard for every method, because a few extra complaints are lost in a big store's volume. Expect weak lead on those.

### 4.3 End-to-end held-out simulations (real texts → our classifier → detector CLI logic → official `evaluate.py`)

`e2e_heldout_summary.csv`. Ten worlds with real feedback texts copied into planted incidents, re-classified by our model, and scored by the unmodified official scorer with the true labels:

| Method | Lead score (official) | Detection rate | Flags/week | Rejected flags |
|---|---|---|---|---|
| A2 baseline rule | 0.561 | 0.933 | 3.00 | 0 |
| D EWMA | 0.583 | 0.967 | 1.00 | 0 |
| E CUSUM | 0.600 | 0.967 | 0.77 | 0 |
| **H_final** | **0.600** | **0.967** | **0.85** | **0** |
| H_max | 0.611 | 0.967 | 2.25 | 0 |

These planted incidents were fairly easy (all methods find most of them). Read this table as a check that classification errors do not break evidence validity: **0 flags rejected by the official scorer in any world.** It does not separate the methods.

### 4.4 Evidence validation of the submitted flags

`evidence_validation_report.json`, `evidence_per_flag.csv`:
- 12 flags over 26 weeks (5 in the public half, 7 in the hidden half). All 12 pass our replica of the official check, and the official scorer accepts all 5 public-half flags (0 rejected).
- 70 cited ids: 66 have a matching `store_id` and 4 name the store's locality exactly. No fuzzy matches are used.
- Each flag cites 2 to 10 records (mean 5.8). Every flag has at least 2 records whose classifier margin is above the review threshold.
- 11 of 12 flags have records from ≥2 channels. No flag's evidence all falls on one day, which argues against one customer reporting the same thing repeatedly.
- **Estimated** chance that ≥2 cited records really are the flagged issue (the organisers check with true labels): mean 0.996, minimum 0.980. This uses the per-class precision from validation weeks 11–13. It is an estimate, not a measurement.

### 4.5 Rules and robustness tests

| Test | Result | File |
|---|---|---|
| **No future data** (4 tests) | **All passed.** (1) The classifier's labels for earlier rows are identical with or without later rows (weeks 4, 12, 20). (2) For **every** one of the 26 weeks, flags computed from data cut at that week's Sunday equal that week's flags in a full-data run. (3) Adding 2,400 fake complaints in week 14 changes no flag in weeks 1–13. (4) The CLI gives identical week-8 flags from a truncated file and from the full file. | `log_leakage_tests.txt`, `FULL_CODE/tests/test_detector_leakage.py` |
| **Disguised data** (through the real CLI) | **Identical.** New random feedback ids and store ids in every file, all dates and the calendar shifted by 37 weeks, rows shuffled. Mapped back, all 26 weeks gave the same 12 flags, confidences and evidence ids (0 mismatched weeks). | `disguise_test_shift37.json` |
| **Unseen planted incident** (disguised, 11-week shift) | A new IT10 refrigeration ramp at a Market store: 2, 4, 7, 20 records in weeks 17–20, new texts and ids. **Flagged in week 19, one week before the 20-record spike**, citing 7 planted records. The original data gave no flags in weeks 15–20, so these flags come only from the planted incident. | `disguise_test_shift11_unseen.json` |
| **No hard-coded dates / ids** | Passed implicitly by the two disguise tests: every id and date was replaced, and results were unchanged or correct. All reference files are read from the feedback file's folder. | — |
| **Offline** | The full late-week command with every socket call blocked gives byte-identical flags. No downloads or models other than the committed 7 MB TF-IDF file. | `detector_cpu_benchmark.json` |
| **CPU / RAM** (whole command: read, load model, classify, resolve stores, aggregate, detect, cite evidence, write CSV; a fresh process each time) | Week 3: 11 s, 242 MB. Week 13: 22 s, 443 MB. **Week 26 (all 39,769 rows): 40 s, 719 MB.** Disguised late week: 40 s. The first benchmark run measured up to 63 s for week 26 on the same laptop, so expect 40–65 s. **Limit 600 s → ≥9× headroom.** Classification is ~95% of the time. Detection itself takes ~0.02 s for all 26 weeks and <4 MB. | `detector_cpu_benchmark.json`, `detector_experiment_results.csv` |
| **Submission integrity** | `R5_predictions.csv` is verified unchanged (39,769 rows, same as the classifier output). `R5_emerging_flags.csv` was written by running the CLI once per week, exactly as the organisers will. No synthetic data is in the submission. | `log_make_submission.txt` |

Machine: Intel laptop CPU (16 logical cores), 15.6 GB RAM, Windows 11, Python 3.12.13. No GPU.

## 5. Recommendations

| Need | Use | Why (measured) |
|---|---|---|
| **Best overall / competition submission** | **H_final** | Best lead score among methods that stay under ~2 alerts/week: 0.589 held-out, 0.557 on real backgrounds, 0.600 end to end. Lead +1 on the public incident, 0.38 flags/week there, 0 rejected flags. |
| Competition-compliant | H_final | Meets every rule above: evidence check, no future data, offline, ≤10 minutes per run, ≤3 flags/week, no hard-coded ids or dates. |
| CPU-efficient | D EWMA or E CUSUM | Detection takes ~3.5 ms per simulated 26-week world vs ~11 ms for the hybrid. In practice all methods cost almost nothing; classification dominates the run time. |
| Small stores | D EWMA (H_final close behind) | Small-store incident score 0.72 vs 0.69 for H_final and 0.24 for the baseline. |
| Gradual / persistent incidents | H_final, or H_max if more alerts are acceptable | gradual 0.59 / persistent 0.51, vs 0.27 for the baseline. |
| Sudden spikes | Any; H_final already includes the single-week Poisson part | All methods ~0.63–0.67. |
| Fallback if anything misbehaves | D EWMA (`FALLBACK_CONFIG`) | Simplest accumulating method. Second-best held-out score with the fewest false alerts (1.32/week on null worlds). |
| Maximum lead, more alerts tolerated | H_max | +0.036 held-out lead score, but 2.7 flags/week. That is close to the flood limit and gives more false alarms to store managers, so we do not submit it. |

**Why H_final and not H_max:**
- H_max gains 0.036 lead score in simulation but sends about 1.7× as many flags (precision 0.08 vs 0.10).
- At ~2.7 flags/week a busier hidden half could exceed 3/week and trigger the flood penalty.
- The brief also asks us not to pick weak alerts just to fill the budget. H_final leaves headroom.

**What to expect on the hidden test (projection, not a verified score):**
- Classification was validated at 0.943 on official weeks 11–13 (engine v1.1, see README) and 0.909 on the independent estimate. The in-sample 1.000 is not an estimate, because the model was trained on those labels.
- Lead score: 0.50 on the public incident, 0.56–0.60 in held-out simulations.
- Projected primary score: 0.6 × 0.91–0.94 + 0.4 × 0.50–0.60 ≈ **0.75–0.81**, against 0.48 measured for the original pack baseline on the public half (in-sample). This is a projection.

## 6. Known limitations

Full write-up, with numbers: [`LIMITATIONS.md`](LIMITATIONS.md). Summary:


- Only one public incident exists, so the lead estimate leans on simulations. The held-out simulations were built differently from the tuning ones, but they are still our assumptions about what incidents look like.
- Large-store incidents are detected late by every method.
- If an incident's records mostly lack `store_id` and do not name the locality, they cannot be cited, and the flag is weaker or impossible. This is a rule of the competition, not a detector choice.
- The detector inherits classifier errors. Precision is high for the classes cited so far, but a rare-class incident would rest on less certain labels.

## 7. Files

| File | What it is |
|---|---|
| `FULL_CODE/detect.py` | Competition CLI (thin wrapper) |
| `FULL_CODE/emerging/` | Detector package: data, cube, detectors, select, evidence, engine, frozen config |
| `FULL_CODE/make_submission.py` | Writes `submission/R5_emerging_flags.csv` (one CLI run per week) and `detector_cmd.txt`; `--flags-only` verifies `R5_predictions.csv` is unchanged |
| `FULL_CODE/tests/test_detector_leakage.py` | Future-data leakage tests |
| `FULL_CODE/experiments/detector/`, scripts 20-30 | Experiments: store/aggregation, public incident, dev sims, tuning, disguise, end-to-end, CPU, held-out, charts, evidence, compile |
| `evidence/previous_model/detector_experiment_results.csv` | Final comparison table (all columns in one place) |
| `evidence/previous_model/charts/*.png` | Charts |

Reproduce, in this order (each writes to `results/detector/` under the folder described in `experiments/README.md` or the matching `work` folder):
```
cd FULL_CODE/experiments/detector
python 20_store_and_aggregation.py
python 21_public_incident.py
python 22_simulation_dev.py
python 23_tuning_dev.py
python 27_heldout.py
python 25_e2e_simulation.py --split dev
python 25_e2e_simulation.py --split heldout --worlds 10
cd ../../..
python FULL_CODE/make_submission.py --data data --flags-only --workers 3
python FULL_CODE/tests/test_detector_leakage.py
cd FULL_CODE/experiments/detector
python 24_disguise_test.py --weeks all --shift 37 --workers 2
python 24_disguise_test.py --unseen --weeks 16,17,18,19,20 --shift 11
python 26_cpu_benchmark.py
python 29_evidence_report.py
python 30_compile_results.py
python 28_charts.py
```

## Files not shipped

- FROZEN_MANIFEST.txt
