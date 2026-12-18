# Zenvo · Voice-of-Store Engine

**Team ID ZE26R32** · **Use case RT05** · [ZENITH ’26 Retail · RT-05](https://www.zenith2k26.tech/problem-statements/?id=RT-05)

Zenvo turns customer reviews, app ratings, call transcripts and staff notes into a weekly list of problems for store teams. For each priority, a manager can see **what changed, which store is affected, who should act and which messages justify the action**.

**A case you can replay.** In the week of 11 May 2026, five messages at Saffron Market Kankarbagh mentioned possible product contamination. Zenvo flagged the store that week. The count reached 25 the following week, when the benchmark first raised an alert. The proposed action for Merchandising is to preserve the product details and investigate. The feedback alone cannot confirm contamination.

The competition dataset contains 39,769 synthetic records across 60 stores, five regions and 26 weeks. The classifier, detector, reports and Ghost Manager's local investigation run on a laptop CPU without an API key.

## Run from the project root

Use **Python 3.12–3.14** and, for the dashboard, **Node.js 22.22+ with npm**. The release was tested on macOS with Python 3.14 and Node 26. Use the directory containing this README as the working directory.

**1. Create an isolated environment.** On macOS or Linux run

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows Command Prompt run

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
set PYTHONIOENCODING=utf-8
```

**2. Install and launch.** The following commands work from the activated environment.

```bash
python -m pip install -r FULL_CODE/requirements.txt
python FULL_CODE/prepare.py --download
python FULL_CODE/dashboard.py
```

Open [127.0.0.1:8600](http://127.0.0.1:8600). Press Ctrl+C to stop. Use `python FULL_CODE/dashboard.py --no-browser` for a headless launch.

On a clean checkout, setup verifies the [official R5 pack](https://www.zenith2k26.tech/packs/R5_Voice_of_Store_Engine.zip) by SHA-256, copies only its six CSVs into `data/`, runs the public evaluator, installs the locked frontend dependencies with `npm ci`, builds the React site and generates the reports. Allow several minutes on the first run. Setup leaves `submission/` intact. Internet access is needed for dependency installation and the optional pack download. Subsequent launches only need the last command.

| If you already have the data | Use this instead of the download step |
|---|---|
| Original organizer ZIP | `python FULL_CODE/prepare.py --pack "/path/to/R5_Voice_of_Store_Engine.zip"` |
| Five evaluator CSVs or an extracted pack in `data/` beside this README | `python FULL_CODE/prepare.py` |
| Evaluator files in a separate folder | `python FULL_CODE/prepare.py --data "/path/to/evaluator/data"` |
| Evaluation only, no Node.js | `python FULL_CODE/prepare.py --download --score-only` or omit `--download` with existing data |
| Reports and evaluation without the website | `python FULL_CODE/prepare.py --no-web` with existing data |

### Using the evaluator's dataset

The dashboard and detector use **five files in the same folder**. Supply `feedback.csv`, `feedback_labels_train.csv`, `store_master.csv`, `issue_taxonomy.csv` and `week_calendar.csv` with the RT-05 schemas. Even with `--download`, setup uses these files when all five are present in `data/`. It leaves the source records and the three submitted files unchanged.

After setup, launch `python FULL_CODE/dashboard.py`. To switch later, use **Try it → Load new data** and select a folder or ZIP. The website also accepts a dataset on first launch if the front end has already been built. Keep the input folder available for live detector runs and practice investigations. Rerun setup after replacing files on disk.

**Scoring is separate.** Only the original six-file public pack in `data/`, including `emerging_incidents_train.csv`, triggers automatic scoring of the submitted predictions. Zenvo skips this comparison for changed IDs, dates or messages. The Scores and precision page labels the saved public results. To check a new dataset, run **For judges → Run the detector** on a week from that dataset and compare the warning IDs with its feedback.

For a frontend-only build, run `npm --prefix FULL_CODE/web ci` followed by `npm --prefix FULL_CODE/web run build`.

## A two-minute review with the public pack

1. **Warnings** · Choose **East** and **11–17 May 2026**. Open Kankarbagh, inspect the cited messages and replay the change into the following week. Search for `FB-3VUO4DET` in **Find a store** with all weeks selected.
2. **What to fix** · Open a priority to see its severity, owner and recommended response. Review uncertain classifications and record corrections locally. Corrections never edit the competition files.
3. **Reports** · Download the East brief for that week. Its top five issues include quotes, affected stores and trend arrows. The appendix lists every escalation and watch-list item. Each week has five regional briefs and one for records without a store, giving 156 one-page briefs in both HTML and PDF.
4. **Reports → Ghost Manager** · Inspect a real warning or start a practice incident. Zenvo selects a quiet store in the latest week of the active dataset and tests 12 simulated messages in memory. It shows a warning only if the detector raises one. Open the evidence IDs and download the investigation. **This week's report** also offers a weekly action list.
5. **For judges** · Run the detector for the same week and compare its flags with the dashboard. **Try it** supports a single new complaint, a CSV or a separate dataset.

## Competition interface

The organizer's use-case ID determines the outer filename `ZE26R32_RT05.zip`. The [RT-05 technical specification](https://www.zenith2k26.tech/problem-statements/R5.md) uses **R5** for the three machine-readable files.

| Required file | Contents |
|---|---|
| `submission/R5_predictions.csv` | One issue type, severity and actionable bit for each of 39,769 unique feedback IDs |
| `submission/R5_emerging_flags.csv` | 12 store and issue warnings over 26 weeks, with confidence and supporting IDs |
| `submission/detector_cmd.txt` | `python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}` |

**Test one week offline.** With the CSVs in place and Python dependencies installed, this command writes one IT17 warning for the week beginning 11 May.

```bash
python FULL_CODE/detect.py --feedback data/feedback.csv --as-of 2026-05-17 --out week.csv
```

The detector reads reference CSVs from the folder containing the supplied feedback file. **Each week's flags use only feedback through that week's Sunday at 23:59:59.** The classifier uses the permitted public training sample. Each warning cites at least two distinct same-week messages matching the issue and store. When a store ID is missing, its locality must appear in the text to count as evidence. The detector emits up to three flags per week and suppresses repeats for four weeks unless the count doubles. The time limit is 600 seconds per week. No GPU, network, web server or model download is required for this command.

## How the decision is made

```text
Reviews + ratings + calls + shift notes
                  |
    Classify issue, severity and actionability
                  |
         Resolve store and owner
            /                  \
  Group related reports     Compare weekly volume with expectations
           |                         |
  Rank regional issues        Cite evidence for warnings
            \                       /
          Briefs, actions and investigations
```

- **Classification.** Word and character TF-IDF features plus metadata feed three linear support vector machines trained on 3,000 public labels. Policy rules apply severity floors and routing requirements. The engine reads the customer side of call transcripts. Ambiguous cases and safety cues go to human review.
- **Early warnings.** A store's recent history and the chain rate estimate its expected complaint count at the current feedback volume. The detector combines a moving average for gradual changes, a cumulative test for persistent increases and a Poisson test for sudden spikes. Confidence ranks alerts and is not a calibrated probability.
- **Priorities and duplicates.** One mention is one feedback entry. Related complaints at the same store about the same issue within seven days of the first are grouped as a possible incident across channels. This turns 32,394 operational records into 19,065 groups. Unresolved stores remain separate. Priority considers severity, spread, growth, volume, warnings and evidence. Every original prediction remains available.

**Escalation and trend rules** as printed by the application

> Escalate a record when it is actionable and rated high or critical (critical: immediate same-day escalation; high: priority 24h owner review). Escalate a store and issue when the H_final detector raises an alert. Records rated high or critical that are not actionable go to a watch list that needs verification: they are always listed but never counted as escalations. The times are a suggested cadence, not company policy.

> Trend = change in the issue's share of feedback against last week, in percentage points (pp): up = worse, down = better, flat = less than 0.5 pp either way.

## Results and limitations

| Public evaluation | Classification | Lead | Primary |
|---|---:|---:|---:|
| [Grouped out-of-fold](FULL_CODE/docs/evidence/score_oof.json), identical texts held together across five folds | 0.955 | 0.500 | **0.773** |
| Submitted predictions, in-sample on the 3,000 training labels | 1.000 | 0.500 | 0.800 |

The official evaluator weights classification at 60% and lead time at 40%. Both rows use the submitted flags. Only one incident is publicly labelled. The public evaluator accepts the evidence for all four warnings in the labelled half. Two match the public incident, giving flag precision of 0.50. The other eight warnings fall outside the public scoring period. The hidden score and true labels for the other half are unknown.

**Precision statement** from the [chronological holdout](FULL_CODE/docs/evidence/validation.json), trained on weeks 1–10 and evaluated on 734 entries from weeks 11–13

> Precision on held-out weeks 11-13: 98.3% of 417 records we marked actionable truly were; 99.0% of 102 actionable high/critical records.

That means **101 of 102 escalated records** were truly actionable. The classifier caught 126 of 136 high or critical cases. The score on this time split was 0.950. Tamil and Marathi had smaller samples and weaker scores (0.857 and 0.921). Large Hyper stores were harder to monitor in [simulations](FULL_CODE/docs/evidence/detector_simulation.json). Grouping can merge unrelated complaints and 7,347 records lack a resolved store. A person must verify the cause before acting.

## Tests and reproduction

After setup with the original public pack, run these from the project root. With an evaluator dataset, run `python -m pytest FULL_CODE/tests/test_evaluator_dataset.py -q` to check the active data. The full reference suite and the reproduction commands below use the original public IDs and dates.

```bash
python -m pytest FULL_CODE/tests -q
npm --prefix FULL_CODE/web run lint
python FULL_CODE/verify.py
```

The suite covers classification, future-data isolation, evidence, reports, API routes, offline investigations and packaging. Python code passes ruff's safe automatic fixes and the web code passes `oxlint`. The 17 detector and evaluator files listed in [FROZEN_HASHES.json](FULL_CODE/docs/FROZEN_HASHES.json) are left byte-for-byte unchanged so the submitted flags stay reproducible, and the remaining ruff suggestions are style choices such as broad fallbacks around optional services. In a ZIP, the packaging tests inspect the included file manifest. The verification script reruns an alert with networking blocked, shuffled rows, renamed IDs and shifted dates. To invoke the organizer's unchanged evaluator directly, run

```bash
python FULL_CODE/evaluate.py --submission submission/R5_predictions.csv --truth data/feedback_labels_train.csv --flags submission/R5_emerging_flags.csv --feedback data/feedback.csv --stores data/store_master.csv --incidents data/emerging_incidents_train.csv --out score.json
```

To **regenerate** all three submitted files in a disposable copy, run `python FULL_CODE/run_all.py --data data --workers 3`. This runs the literal detector command for each week, rebuilds reports and computes both scores. It prints whether any output hash changed. To retrain separately, use `python FULL_CODE/train_final.py --data data --out FULL_CODE/local_state/retrained`. The small team-trained model and its checksum are included under `FULL_CODE/trained_models/` as permitted by R5.

## Code map

| Location | Responsibility |
|---|---|
| [vos_classifier](FULL_CODE/vos_classifier/) · [emerging](FULL_CODE/emerging/) | Text features, policy, store resolution, weekly detection and evidence selection |
| [voice](FULL_CODE/voice/) · [configs](FULL_CODE/configs/) | Incidents, actions, reports, investigation tools and thresholds |
| [api](FULL_CODE/api/) · [web](FULL_CODE/web/) · [ui](FULL_CODE/ui/) | FastAPI, React/TypeScript, charts and animated replay |
| [tests](FULL_CODE/tests/) · [experiments](FULL_CODE/experiments/README.md) | Automated checks and model comparisons |
| [Architecture](FULL_CODE/docs/ARCHITECTURE.md) · [Demo](FULL_CODE/docs/DEMO.md) | Design choices and a longer walkthrough |

## AI, privacy and attribution

No cloud service participates in official scoring. Copy [the blank template](FULL_CODE/.env.example) to `FULL_CODE/.env` only for optional services. Keep this local dashboard on loopback. Local workflow state lives in `FULL_CODE/local_state/`. Use only trusted datasets and the supplied model.

- **Ghost Manager** uses a local checklist by default. With its own `GHOST_MANAGER_API_KEY`, Gemini Flash-Lite (`gemini-3.5-flash-lite`) selects checks using aggregate results and anonymous references. Python validates citations. A failed request falls back to local analysis.
- **Ask Zenvo** supports Gemini (`GEMINI_API_KEY`), Claude (`ANTHROPIC_API_KEY`) or local Ollama. A configured cloud provider receives the question and relevant lookup results. **EmailJS** and **Meta WhatsApp Cloud API** require separate accounts and recipient configuration. See [email setup](FULL_CODE/web/README.md) and [WhatsApp setup](FULL_CODE/docs/WHATSAPP_SETUP.md).
- **Project work and reuse.** Zenvo's classification, detection, routing, reporting and application code form team ZE26R32's RT-05 solution. The organizers supplied the synthetic data, taxonomy, task format and unchanged `evaluate.py`. OpenAI ChatGPT/Codex and Claude Code assisted with design, implementation, tests and documentation. Historical experiments also used an AI-labelled comparison sample, excluded from training and submission. The web client uses Vite, adapted shadcn/ui components and spring animation guidance from d3motion-pro. See [third-party credits and licenses](FULL_CODE/docs/THIRD_PARTY.md).

## Rebuild the archive

From a clean Git checkout run `python FULL_CODE/package.py --team-id ZE26R32 --from-git --require-clean`. Verify the resulting file with `python FULL_CODE/package.py --verify-only ZE26R32_RT05.zip`. The archive contains exactly the files of a fresh clone, including the committed SHA-256 manifest `FULL_CODE/docs/PACKAGE_MANIFEST.json`. There are four root entries — `README.md`, `.gitignore`, `FULL_CODE/` and `submission/`. Data, credentials, local state, dependency folders and generated web and report files stay outside the archive.
