"""Deterministic emerging-issue detection for the R5 Voice-of-Store engine.

Modules
  data.py       read reference files from the --feedback folder, week arithmetic, master (enriched) dataset
  cube.py       weekly aggregation into store x issue x week arrays + evidence table
  detectors.py  expected-count models (normalisation) and the statistical detectors A-H
  select.py     candidate ranking, repeat suppression, alert budget, evidence citation
  evidence.py   the official evidence rule, re-implemented exactly as evaluate.py checks it
  scoring.py    lead-time scoring identical to evaluate.py + the organisers' naive detector
  simulate.py   synthetic incident framework (statistical and end-to-end)
  engine.py     classify -> resolve stores -> enrich -> aggregate -> detect -> flags (used by FULL_CODE/detect.py)

Nothing in this package hard-codes dates, week numbers, store ids or feedback ids.
"""
