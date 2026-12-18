# Voice-of-Store Engine (RT-05 / R5, team Zenvo)

Turns 39,769 unverified feedback records (four channels; English, Hinglish, Tamil and Marathi in Latin script) into:

- an issue type, a severity and an "actionable" decision for every record;
- early warnings when one problem grows unusually fast at one store;
- a one-page brief per region per week, plus one for online orders;
- a website for store operations, and a small read-only API.

It runs offline on a normal laptop CPU. The trained model (8 MB) is in the repository, so **no model download, GPU or paid service is needed**. Only `pip install` needs the internet.

## Quick start

Needs Python 3.11 or newer. Run every command from this folder, in this order.

**1. Data.** Make a folder named `data/` here and put the six official CSV files in it: `feedback.csv`, `feedback_labels_train.csv`, `store_master.csv`, `issue_taxonomy.csv`, `week_calendar.csv`, `emerging_incidents_train.csv`. The folder is never committed or packaged.

**2. Install.**

Windows (Command Prompt):

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
set PYTHONIOENCODING=utf-8
python -m pip install -r FULL_CODE/requirements.txt
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r FULL_CODE/requirements.txt
```

**3. Build, test and open.**

| Step | Command | What you get | Time* |
|---|---|---|---|
| Build | `python FULL_CODE/build.py --data data --no-submission` | `FULL_CODE/artifacts/`: results, 156 briefs (HTML and PDF), appendices | 1.5 min |
| Test | `python -m pytest FULL_CODE/tests -q` | `0 failed` | 5 min |
| Website | `python FULL_CODE/dashboard.py` | opens http://127.0.0.1:8600 in the browser, on this computer only; stop with Ctrl+C. Needs only Python: the pages are built in advance | seconds |
| Detector, one week | `python FULL_CODE/detect.py --feedback data/feedback.csv --as-of 2026-05-24 --out week.csv` | `week.csv` with 1 alert | 5 s |
| Server only (optional) | `python FULL_CODE/api/main.py` | the same website and its JSON API at http://127.0.0.1:8600, without opening a browser | seconds |

*Apple M5, 24 GB, nothing else running. An earlier version took up to 4 times longer on a busy Windows laptop. If you skip the build, the tests run it for you the first time.

**Explore the dashboard.** Home shows the selected week’s priorities. One mention counts one feedback entry. Use **Reports** for the weekly regional brief, **Find a store** for feedback search and **For judges** to run the warning finder across all regions.

**Ghost Manager** investigates warnings as the app processes new datasets, opens warning weeks or verifies matching detector results. Select the week of 6 July 2026 and open **Warnings** to see the RS Puram investigation. Open a feedback ID to check the original message, then download the report as HTML or JSON. Investigations are saved locally in the dataset’s workflow database. The simulation under **For judges → Ghost Manager** runs separately in memory and uses the original competition data.

**Optional Gemini setup.** Put `GHOST_MANAGER_API_KEY=your_key_here` in the private `FULL_CODE/.env` file or set the environment variable. Use a separate key from Ask Zenvo. Ghost Manager uses Gemini Flash-Lite to select checks, supporting references and a possible explanation. Only aggregate findings, issue codes, topic labels and anonymous evidence references go to Gemini. Python verifies references and supplies the final wording, owner and next step. With no key, a failed request or an unsupported response, local checks complete the report. A report shows which mode produced it. Use **Retry with Gemini** on an offline report after service recovers. The official command-line detector runs offline.

**Emailing the teams.** **Reports → Email the teams** sends each team (Store Ops, Supply Chain, Merchandising, Digital, HR) the problems it handles that week, from every region, with a one-page team report attached. Type each team's addresses once under **Who gets each team's email**; they are saved in `FULL_CODE/local_state/` on this computer only. Press **Preview** to read an email, tick the teams and press **Send**: nothing goes out until you confirm. Emails are sent with [EmailJS](https://www.emailjs.com/) from your own account. Put its three IDs in the private `FULL_CODE/.env` file:

```
EMAILJS_PUBLIC_KEY=...
EMAILJS_SERVICE_ID=...
EMAILJS_TEMPLATE_ID=...
```

Then set up the template once in the EmailJS dashboard, as described in `FULL_CODE/web/README.md`.

**WhatsApp briefings (optional).** **Reports → Send on WhatsApp** (SAFFRON Dispatch) sends a store manager this week's briefing on WhatsApp through the official Meta Cloud API. The manager answers with buttons (Acknowledge, View Evidence, Report Fixed, Need Help) or typed commands, and the answers show up on the same page. It is off until you add the Meta settings to `FULL_CODE/.env`. In demo mode, it only ever messages the one number you set there. Setup steps are in `FULL_CODE/docs/WHATSAPP_SETUP.md`.

**Warnings → Store replay** covers store and regional mentions through the selected reporting week. It opens a current alert when possible. Otherwise, it starts at the first alert for the store and issue with the largest observed count on an alert week. When there are no alerts, it shows a priority issue or the escalation rate. Moving the replay leaves the dashboard filters unchanged. Use **Open evidence from a replay week** to switch the workspace to an alert date. The dashboard loads the local files in `FULL_CODE/ui/` and needs no external graphics service.

**4. Official evaluator.**

```bash
python FULL_CODE/evaluate.py --submission submission/R5_predictions.csv --truth data/feedback_labels_train.csv --flags submission/R5_emerging_flags.csv --feedback data/feedback.csv --stores data/store_master.csv --incidents data/emerging_incidents_train.csv --out FULL_CODE/artifacts/score.json
```

**Everything in one command** (submission files week by week, briefs, checks, both scores; about 5 minutes, or 3 with `--workers 3`):

```bash
python FULL_CODE/run_all.py --data data
```

The commands were run on macOS with Python 3.14. The Windows commands follow the standard Python instructions but were not tested on a Windows computer for this version.

## Results

The hidden-test score is **unknown**. These are our own measurements.

| Official evaluator on the 3,000 public labels | Classification | Lead score | Primary |
|---|---|---|---|
| **out-of-fold** (each record predicted by a model that had not seen it) | 0.955 | 0.500 | **0.773** |
| in-sample (the model was trained on these labels; not an estimate of real performance) | 1.000 | 0.500 | 0.800 |

The honest estimate is therefore **below 0.80**. The lead score comes from a single public incident, which the detector found one week before the naive rule.

**Precision statement.** Precision on held-out weeks 11-13: 98.3% of 417 records we marked actionable truly were; 99.0% of 102 actionable high/critical records.

| Trained on weeks 1-10, tested on weeks 11-13 | Records | Classification score | High/critical caught |
|---|---|---|---|
| English | 344 | 0.960 | 56 of 59 |
| Hinglish | 221 | 0.965 | 41 of 44 |
| Tamil | 79 | 0.857 | 16 of 18 |
| Marathi | 90 | 0.921 | 13 of 15 |
| All | 734 | 0.950 | 126 of 136 |

Tamil and Marathi are weaker and their samples are small. Serious complaints that are not in English always go to a person.

**Detector in 1,440 simulated worlds:** 90% of planted incidents found, lead score 0.585, 1.9 false alerts a week when nothing happened. Large Hyper stores are the weak spot (69% found).

Sources: [`score_oof.json`](FULL_CODE/docs/evidence/score_oof.json), [`score.json`](FULL_CODE/artifacts/score.json), [`validation.json`](FULL_CODE/docs/evidence/validation.json), [`detector_simulation.json`](FULL_CODE/docs/evidence/detector_simulation.json). The website and the briefs read the same files.

## Escalation rule

Escalate a record when it is actionable and rated high or critical (critical: immediate same-day escalation; high: priority 24h owner review). Escalate a store and issue when the H_final detector raises an alert. Records rated high or critical that are not actionable go to a watch list that needs verification: they are always listed but never counted as escalations. The times are a suggested cadence, not company policy.

## Reading a brief

- Trend = change in the issue's share of feedback against last week, in percentage points (pp): up = worse, down = better, flat = less than 0.5 pp either way.
- A brief is always one page. Its **appendix** lists every escalation and every watch-list record.
- Records that name no store are in the **Chain-wide: Digital & Online Orders** brief. Every actionable record is in exactly one brief; `FULL_CODE/artifacts/reports/reconciliation.csv` shows the weekly sums.
- An **incident** joins reports about the same store and issue within 7 days of the first report, from any channel: 32,394 complaint records become 19,065 incidents. Reports without a store stay separate.

## Competition files

| File | Content |
|---|---|
| `submission/R5_predictions.csv` | 39,769 rows |
| `submission/R5_emerging_flags.csv` | 12 alerts over 26 weeks, never more than 3 a week, each with at least 2 supporting records |
| `submission/detector_cmd.txt` | `python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}` |

The detector uses only feedback up to that Sunday, 23:59:59. It reads the other files from the folder that contains `feedback.csv`. No date or id is hard-coded. The slowest week takes 16 s here; the limit is 600 s.

## Changing a rule on site

Thresholds, the escalation rule, the trend band, the incident window and the brief limits are in `FULL_CODE/configs/`. A wrong value stops the program with a message that names the file and key. After a change to `detector.json`, run `run_all.py`. After a change to `classifier.json`, run `python FULL_CODE/train_final.py --data data` first. Both make `test_compliance.py` fail until you accept the change with `python FULL_CODE/freeze_hashes.py --write`.

## More checks

```bash
python FULL_CODE/tests/test_engine_offline.py
python FULL_CODE/tests/test_detector_leakage.py --quick
python FULL_CODE/verify.py
```

## Build the ZIP

> **TODO before submitting: replace `TEAMID_PLACEHOLDER` with the registered team ID.**

```bash
python FULL_CODE/package.py --team-id TEAMID_PLACEHOLDER --from-git --require-clean
```

This packages the committed files only and leaves out the data, local notes and large tables.

## Documents

- [Compliance audit](FULL_CODE/docs/README_COMPLIANCE_AUDIT.md): each official requirement with its command and output
- [Requirements matrix](FULL_CODE/docs/REQUIREMENTS_MATRIX.md), including the planned features
- [Architecture and design decisions](FULL_CODE/docs/ARCHITECTURE.md)
- [Project status](FULL_CODE/docs/PROJECT_STATUS.md) and [known limits](FULL_CODE/docs/LIMITATIONS.md)
- [Five-minute demo](FULL_CODE/docs/DEMO.md)
- [Experiments](FULL_CODE/experiments/README.md)

The official *Participant Coding Guidelines* were not available to us, so compliance with them is unverified.
