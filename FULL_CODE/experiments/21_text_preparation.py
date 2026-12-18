"""Does removing call-centre agent text or expanding staff shorthand help the classifier? (Phase-0 feature 1)

    python FULL_CODE/experiments/21_text_preparation.py      ->  FULL_CODE/docs/evidence/text_preparation.json

Official labels only. The adoption rule (validation.gate) was fixed before the runs. Store resolution always reads the full text.
"""
from __future__ import annotations

from validation import chronological, config_with, gate, labelled_frame, save  # isort: skip  (adds FULL_CODE to the path)
from settings import load_settings

shorthand = load_settings("classifier")["shorthand"]
df, tax = labelled_frame()
base = chronological(df, tax, config_with())
runs = {}
for transcripts in ("full", "customer_only", "customer_double"):
    for expand in (False, True):
        if transcripts == "full" and not expand:
            continue
        name = f"{transcripts}{' + shorthand' if expand else ''}"
        r = chronological(df, tax, config_with({"transcripts": transcripts, "expand_shorthand": expand, "shorthand": shorthand}))
        runs[name] = {**r, "gate": gate(r, base)}
        print(name, r["main"]["classification_score"], r["fold_mean"], r["language"], r["main"]["high_or_critical_recall"], runs[name]["gate"]["passed"], flush=True)
print("baseline", base["main"]["classification_score"], base["fold_mean"], base["language"], base["main"]["high_or_critical_recall"])
save("text_preparation.json", {"protocol": "train weeks 1-10, score weeks 11-13 (n=734), plus three expanding-window folds; official labels only",
                               "labelled_call_transcripts": int(df.channel.eq("call_centre_ticket").sum()),
                               "baseline (full text)": base, "options": runs})
