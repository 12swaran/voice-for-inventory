# Feature parity checklist

Everything the Streamlit site does today, taken from `FULL_CODE/app.py`, and where it goes in the new site. An item is ticked only when the named test passes. **Nothing is ticked yet: the new site is not built.**

The redesign brief describes an older version with eight pages. The current site already groups them into seven. Both sets of names are listed, so nothing from either is lost.

## Pages

| Done | Current page and view | Name in the brief | New page | Test |
|---|---|---|---|---|
| [ ] | Overview | Executive overview | This week | |
| [ ] | Action centre, Incidents | (new since the brief) | This week and Owners | |
| [ ] | Action centre, All complaints | Department action centre | Owners | |
| [ ] | Action centre, Needs review | Needs Review | Review queue | |
| [ ] | Emerging issues | Emerging intelligence | Early warnings | |
| [ ] | Explore, One store | Store intelligence | Stores | |
| [ ] | Explore, Search feedback | Feedback explorer | Search | |
| [ ] | Weekly reports | Regional intelligence | Regions | |
| [ ] | Data workspace, Test a complaint | Try it | Try it | |
| [ ] | Data workspace, Classify a file | (new since the brief) | Try it | |
| [ ] | Data workspace, Switch dataset | Dataset Manager | Data | |
| [ ] | Evaluation lab, Run the detector | (new since the brief) | Trust | |
| [ ] | Evaluation lab, Scores and precision | Evaluation and transparency | Trust | |
| [ ] | Evaluation lab, Run it yourself | (new since the brief) | Trust | |
| [ ] | Evaluation lab, Method and records | Evaluation and transparency | Trust | |

## Controls and data

| Done | Feature | Test |
|---|---|---|
| [ ] | Week selector with the alert count for each week | |
| [ ] | Region selector: all, five regions, and chain-wide (no store) | |
| [ ] | Note that records without a store belong to no region | |
| [ ] | Filters: store, issue, severity, actionable, channel, language, review flag, status | |
| [ ] | Records table with CSV download | |
| [ ] | Incident list with CSV download | |
| [ ] | Evidence for one record, with the reason for its severity and escalation | |
| [ ] | Status form: open, acknowledged, in progress, resolved, dismissed; owner, notes, updated by; saved in SQLite | |
| [ ] | Human correction: issue, severity, actionable, store, reason, reviewer; can be removed; never changes the submission | |
| [ ] | Alert status form | |
| [ ] | Alerts and history use only weeks up to the selected one | |
| [ ] | Week each alert was first detected | |
| [ ] | Detector arithmetic for one alert | |
| [ ] | Alarms held back, with the reason | |
| [ ] | Brief preview; PDF and HTML downloads; appendix | |
| [ ] | Store view: details, trend, severity | |
| [ ] | Charts: severity by owner, status counts, review reasons, languages, channels | |
| [ ] | Official score, out-of-fold score, precision statement, results by language | |
| [ ] | Priority formula, corrections and audit log | |
| [ ] | Run the official detector for a week and download the flags | |
| [ ] | Classify one complaint, and a CSV file of complaints | |
| [ ] | Dataset Manager: source, folder path, ZIP upload, name, validate, preview, process, switch, reset, build time | |
| [ ] | First-run screen when the data has not been built | |
| [ ] | Severity order; suggested times are labelled as suggestions, not policy | |
