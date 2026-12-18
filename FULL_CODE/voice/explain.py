"""Read-only explanations of the frozen H_final detector and of single classifier decisions.

Nothing here changes a decision. `detector_trace` re-reads the same arrays that H_final scores (same functions, same
configuration) and writes them down next to the decision that select_flags made, so the dashboard can show real values.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from emerging import detectors as D
from emerging.cube import Cube
from emerging.registry import THRESH_KEY, LamCache, run_config, score_config
from vos_classifier.policy import (
    HARM,
    NO_STORE_NEEDED,
    PHYSICAL_ASSAULT,
    SEV_RANK,
    UNDECLARED_ALLERGEN,
)

WATCH_SCORE = 0.6      # store/issue pairs that ever reach 60% of the alarm line are kept for display only
PART_NAMES = {"ewma": "ewma", "cusum": "cusum", "count": "spike"}
TRACE_COLS = [
    "week_start", "store_id", "store_name", "region", "issue_type_id", "observed", "store_feedback", "history_complaints",
    "history_feedback", "expected_store_only", "chain_factor", "region_factor", "expected",
    "ewma", "ewma_threshold", "cusum", "cusum_threshold", "spike", "spike_threshold",
    "score", "rank_in_week", "channels", "decision", "decision_reason",
]


def detector_trace(cube: Cube, config: dict, selected: pd.DataFrame | None = None, watch: float = WATCH_SCORE) -> pd.DataFrame:
    """One row per week for every store/issue pair whose score ever reached `watch` (alarm line = 1.0)."""
    cache = LamCache(cube)
    if selected is None:
        selected, _ = run_config(cube, config, cache)
    score, alarm = score_config(cube, config, cache)
    lam_args = {k: config["parts"][0][k] for k in ("norm", "window", "guard", "prior_m")}
    window = lam_args["window"]
    own, _ = cache.get(**lam_args)
    final, ok = cache.get(**lam_args, chain=config["parts"][0]["chain"])
    chain = D.chain_factor(cube, own, cube.C, "chain")
    region = D.chain_factor(cube, own, cube.C, "region")
    parts = {PART_NAMES[p["det"]]: (score_config(cube, p, cache)[0], p[THRESH_KEY[p["det"]]]) for p in config["parts"]}
    other = np.clip(cube.V[:, None, :] - cube.C, 0, None)

    sel = config["select"]
    chosen = {(int(r.s), int(r.i), int(r.w)) for r in selected.itertuples()}
    per_week = selected.groupby("w").size().to_dict() if len(selected) else {}
    last: dict[tuple[int, int], tuple[int, float]] = {}
    rows: list[dict[str, Any]] = []
    pairs = np.argwhere((score >= watch).any(axis=-1))
    for s, i in pairs:
        for w in range(cube.W):
            count, sc = float(cube.C[s, i, w]), float(score[s, i, w])
            if (s, i, w) in chosen:
                decision, reason = "flagged", "Score passed the alarm line, evidence was sufficient and the weekly limit was not used up."
                last[(s, i)] = (w, count)
            elif alarm[s, i, w]:
                lw, lc = last.get((s, i), (-10_000, 0.0))
                if w - lw <= sel["suppress_weeks"] and count < np.ceil(sel["worsen"] * lc):
                    decision = "suppressed_repeat"
                    reason = (f"Already flagged in the week of {cube.week_starts[lw]:%Y-%m-%d} with {lc:.0f} complaints; repeats within "
                              f"{sel['suppress_weeks']} weeks are held back unless the count reaches {sel['worsen']:.0f}x that number.")
                else:
                    decision = "over_weekly_limit"
                    reason = (f"Passed the alarm line, but {per_week.get(w, 0)} stronger alerts already used the limit of "
                              f"{sel['k']} alerts for this week.")
            else:
                decision = "below_alarm_line"
                reason = ("Not enough history yet." if w < config["min_week"] or not ok[w]
                          else "The rise is not unusual enough for this store to raise an alert.")
            h0 = max(0, w - window)
            rows.append({
                "week_start": cube.week_starts[w].strftime("%Y-%m-%d"), "store_id": cube.stores[s], "store_name": cube.store_names[s],
                "region": cube.regions[s], "issue_type_id": cube.issues[i], "observed": int(count),
                "store_feedback": int(cube.V[s, w]), "history_complaints": int(cube.C[s, i, h0:w].sum()),
                "history_feedback": int(other[s, i, h0:w].sum()),
                "expected_store_only": round(float(own[s, i, w]), 4) if ok[w] else np.nan,
                "chain_factor": round(float(chain[s, i, w]), 3), "region_factor": round(float(region[s, i, w]), 3),
                "expected": round(float(final[s, i, w]), 4) if ok[w] else np.nan,
                **{k: round(float(a[s, i, w]), 3) for k, (a, _) in parts.items()},
                **{f"{k}_threshold": t for k, (_, t) in parts.items()},
                "score": round(sc, 4),
                "rank_in_week": int((np.where(alarm[:, :, w], score[:, :, w], -1.0) > sc).sum()) + 1 if alarm[s, i, w] else 0,
                "channels": int(cube.NCH[s, i, w]), "decision": decision, "decision_reason": reason,
            })
    return pd.DataFrame(rows, columns=TRACE_COLS)


def explain_prediction(engine, text: str, pred: dict[str, Any], taxonomy: pd.DataFrame, channel=None, rating=None) -> dict[str, Any]:
    """Why one record got its labels, read from the saved model and the active taxonomy (no training, no guessing)."""
    tax = taxonomy.set_index("issue_type_id")
    issue = str(pred["issue_type_id"])
    floor = str(tax.at[issue, "policy_severity_floor"])
    store_known = pred["store_source"] in ("store_id", "text_exact", "text_fuzzy")
    row = pd.DataFrame([{
        "text": text, "channel": channel, "rating": rating,
        "store_id": pred["store_id_original"] if pd.notna(pred["store_id_original"]) else None, "store_known": store_known,
    }])
    clf = engine.clf
    raw = clf.predict(row, rules=["severity_floor"], taxonomy=taxonomy.assign(policy_severity_floor="low")).iloc[0]
    X = clf.fb.transform(row)
    classes = list(clf.m_issue.classes_)
    margins = clf.m_issue.decision_function(X)[0]
    order = np.argsort(-margins)[:3]
    candidates = [{"issue_type_id": classes[k], "issue_type": str(tax.at[classes[k], "issue_type"]), "score": round(float(margins[k]), 3)}
                  for k in order]

    names = list(clf.fb.word.get_feature_names_out())
    contrib = X[0].multiply(clf.m_issue.coef_[classes.index(issue)]).tocsr()
    words = sorted(((names[j], float(v)) for j, v in zip(contrib.indices, contrib.data) if j < len(names) and v > 0), key=lambda t: -t[1])[:6]

    harm = None
    if SEV_RANK.get(floor, 0) >= SEV_RANK["high"]:
        harm = HARM.search(text)
    if harm is None and issue == "IT18":
        harm = UNDECLARED_ALLERGEN.search(text)
    if harm is None and issue == "IT04":
        harm = PHYSICAL_ASSAULT.search(text)

    if not issue.startswith("IT"):
        sev_why = "This is not an operational problem, so severity is always low."
    elif pred["severity"] == "critical" and harm is not None:
        sev_why = f"Raised to critical because the text mentions actual harm or imminent danger (“{harm.group(0)}”)."
    elif SEV_RANK[str(pred["severity"])] > SEV_RANK[str(raw["severity"])]:
        sev_why = f"The wording alone suggested {raw['severity']}; company policy sets at least {floor} for this issue type."
    else:
        sev_why = f"Based on the wording. The policy minimum for this issue type is {floor}."

    if int(pred["actionable"]) == 1:
        act_why = ("It describes a specific problem and the store is known." if store_known
                   else "It describes a specific problem that can be handled without knowing the store.")
    elif not issue.startswith("IT"):
        act_why = "Praise, general chatter and spam need no operational follow-up."
    elif not store_known and issue not in NO_STORE_NEEDED:
        act_why = "The store could not be identified, so nobody can be sent to fix it."
    else:
        act_why = "It lacks specific details (what, where or when)."
    return {"severity_reason": sev_why, "actionable_reason": act_why, "candidates": candidates,
            "influential_words": [w for w, _ in words], "model_severity": str(raw["severity"]), "policy_floor": floor}

