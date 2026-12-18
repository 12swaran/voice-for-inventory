# Architecture and design decisions

The competition path (classifier, detector, submission) is separate from the product (briefs, website, API). The product reads results. It never changes predictions, alerts or training data.

```
feedback.csv -> classifier -> store resolution -> weekly counts -> H_final detector -> submission/
                                   |                                    |
                                   +--> incidents, priorities, briefs <-+--> website, API
```

## 1. Parts

| Part | Where | What it does |
|---|---|---|
| Classifier | `FULL_CODE/vos_classifier/`, model in `FULL_CODE/trained_models/` | TF-IDF of words (1-2) and characters (2-5) plus a few metadata features, three linear SVMs, then policy rules. Trained only on the 3,000 official labels |
| Store resolution | `FULL_CODE/vos_classifier/stores.py` | Store id, else the exact place name in the text, else a cautious misspelling match. Misspelling matches never support an official alert |
| Detector | `FULL_CODE/emerging/`, command `FULL_CODE/detect.py` | Compares each store and issue with its expected weekly count |
| Settings | `FULL_CODE/configs/`, checked by `FULL_CODE/settings.py` | Thresholds, escalation rule, trend band, incident window, brief limits |
| Escalation | `FULL_CODE/voice/escalation.py` | The single rule used everywhere, and the wording that is printed |
| Incidents | `FULL_CODE/voice/incidents.py` | Joins reports of the same problem across channels |
| Briefs | `FULL_CODE/voice/reports.py` | One-page HTML and PDF, appendices, weekly reconciliation |
| Website | `FULL_CODE/web/` (React, Tailwind CSS and shadcn/ui), built into `FULL_CODE/web/dist/`, started by `FULL_CODE/dashboard.py` | Eight pages in plain words; corrections go to a local SQLite file. The built pages are committed, so running it needs only Python |
| API | `FULL_CODE/api/main.py`, with `FULL_CODE/api/dashboard.py`, `FULL_CODE/api/workspace.py`, `FULL_CODE/api/team_mail.py` (team emails) and `FULL_CODE/api/dispatch.py` (WhatsApp) | Serves the website and the JSON it shows under `/api`, plus the original read-only results and `POST /classify`; answers only to this computer |
| WhatsApp agent (optional) | `FULL_CODE/whatsapp_agent/`, webhook server `whatsapp_agent/webhook_server.py` on 127.0.0.1:8000 | Sends briefings through the Meta WhatsApp Cloud API and handles the manager's replies; reads the same data as the website; off until set up (`docs/WHATSAPP_SETUP.md`) |

## 2. Classifier decisions

- **TF-IDF and linear SVM, not embeddings.** In the first study embeddings added about 0.004 and cost far more CPU time ([`FINAL_EVALUATION_REPORT.md`](FINAL_EVALUATION_REPORT.md)).
- **Call transcripts: only the customer's lines are read.** The agent's greetings are noise. On weeks 11-13 the score rose from 0.943 to 0.950 and the four-fold mean from 0.923 to 0.937; no language got worse ([`text_preparation.json`](evidence/text_preparation.json)).
- **Staff shorthand is not expanded.** On its own it lowered the score (0.941) and high/critical recall. The map is in `FULL_CODE/configs/classifier.json`, switched off.
- **A safety word alone does not raise severity.** Of 34 labelled records that mention a safety, hygiene, allergen or misconduct word but were rated low or medium, 5 were truly high or critical. Many of the others ask about ingredients. Raising them all lowered the score from 0.950 to 0.948, so they go to **Needs review** instead: 330 records in the full data ([`safety_word_audit.json`](evidence/safety_word_audit.json)).
- **Needs review** = the two best categories are close (margin below 0.618, the lowest 20% on weeks 11-13), or the safety-word case above. On those weeks it held 98% of all issue-type errors. The margin ranks records; it is not a probability.

## 3. Detector decisions

`H_final` raises an alert when one of three signals passes its threshold: a smoothed excess (EWMA, 6.0), a running excess (CUSUM, 7.0) or this week's spike (Poisson, 6.0). An alert needs at least 2 citable records. There are at most 3 alerts a week, and an alert is not repeated for 4 weeks unless the weekly count doubles. The expected count is the store's 12-week share of the issue, pulled toward the chain average, times the store's feedback volume this week, adjusted for chain-wide surges. `confidence` ranks alerts; it is not a probability.

**Where this differs from the team plan**

| Plan | Built | Evidence |
|---|---|---|
| Do not repeat an alert for 3 weeks | 4 weeks | No measurable difference in 480 development worlds: lead score 0.590 and 90% found with both ([`cooldown.csv`](evidence/cooldown.csv)). 4 gives slightly fewer alerts |
| Normalise by footfall | Expected count from feedback volume | With the same EWMA signal, footfall gave a lead score of 0.526 and 82% found; expected counts gave 0.547 and 86% ([`tuning_2b.csv`](evidence/previous_model/tuning_2b.csv)). Footfall gave fewer false alerts (0.52 against 0.75 a week) |
| Multiply the score by 2.5 or 1.6 when several channels agree | Built, switched off | On held-out worlds the best variant found 88.6% instead of 88.1%, but false alerts rose from 2.1 to 2.8 a week, over the limit of 2 set beforehand. Lowering the thresholds without any channel information did better ([`channel_boost.json`](evidence/channel_boost.json)) |
| `src/` folder | Modules stay where they are | Moving them would break the detector command and the saved model. See the table below |

| Name in the plan | Actual file |
|---|---|
| `run_all.py` | `FULL_CODE/run_all.py` |
| `api/main.py`, `/api/sandbox/classify` | `FULL_CODE/api/main.py`, `POST /classify` |
| `configs/*.yaml` | `FULL_CODE/configs/` (JSON, so no extra package is needed) |
| Classifier, policy rules | `FULL_CODE/vos_classifier/` |
| Emerging detector | `FULL_CODE/emerging/` |
| Incident card | `FULL_CODE/voice/incidents.py` |
| Regional briefs | `FULL_CODE/voice/reports.py` |
| Dashboard | `FULL_CODE/web/src/pages/`, data from `FULL_CODE/voice/dashboard_data.py` |

The plan documents were not available while this was written. The comparison uses the parts quoted in the team's fix list.

## 4. Product decisions

- **Priority** decides the order of the top five issues: severity first, then volume, growth, spread, alerts and evidence. It never affects alerts or the submission.
- **Trend** uses the issue's share of feedback, judged at the 0.1 pp precision that is printed, so arrow and number always agree.
- **Incidents** use store, issue and a 7-day window from the first report. The window does not slide, so steady complaints cannot join into one incident that lasts for months. Text similarity is available but off, because channels describe the same event in different languages. An incident is likely, not proven, to be one event.
- **Suggested cadence** (same day, 24 h, 48 h, weekly) is our proposal, not company policy.
- **Timestamps** with a time zone are converted to Indian time in `FULL_CODE/timestamps.py`.

## 5. Runtimes

Apple M5, 10 cores, 24 GB, macOS, Python 3.14, nothing else running:

| Task | Time |
|---|---|
| `build.py`, all 26 weeks and 156 briefs | about 85 s |
| `detect.py`, slowest week (39,769 rows) | 16 s, about 860 MB of memory |

An earlier version needed 40-63 s for the slowest week on a Windows laptop (Intel, 16 GB), and up to 242 s for the build on a loaded one. The official limit is 600 s per week.

## 6. Known limits

- The hidden-test score is unknown.
- Tamil and Marathi are weaker, with small samples (79 and 90 records).
- Incidents in large Hyper stores are found less often: 69% in simulations, against 97% in Express stores.
- 7,347 records name no store. They cannot support an alert.
- Simulated incidents are our own design. Real ones may behave differently.
