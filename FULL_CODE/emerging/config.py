"""Frozen configuration of the competition detector.

Selected on DEVELOPMENT simulations only (experiments 22-23: stage 1 method comparison, stage 2a threshold sweeps,
2b model settings, 2c selection policy); frozen BEFORE the held-out simulations (27), the held-out end-to-end
simulations (25 --split heldout) and the final submission run. Not tuned on the public incident.

Hybrid "EWMA + CUSUM + single-week tail" on an expected-count model:
  expected count   = store's own complaint rate for the issue over the previous 12 weeks, shrunk toward the chain rate
                     (prior worth 100 feedback records, leave-one-store-out), times THIS week's other feedback at the store;
                     then multiplied by the leave-one-store-out chain-wide / region-wide excess for that issue (never < 1)
  part 1  EWMA     alpha 0.3 of Poisson-standardised residuals, alarm at 6.0 sigma_EWMA   -> gradual / small-store rises
  part 2  CUSUM    Poisson CUSUM for a 3x rate, alarm at 7.0 (reset after alarm)           -> persistent step increases
  part 3  1-week   P(X >= count) <= 1e-6                                                    -> sudden spikes
  score = max(part / its threshold); a cell alarms when score >= 1 and it has >= 2 citable records this week
  selection: highest score first (ties: store name, issue id), at most 3 per week; a (store, issue) flagged in the last
  4 weeks is not re-flagged unless its weekly count has at least doubled
Warm-up: no flags until 4 weeks of history exist (as in the organisers' baseline).
"""

MAX_EVIDENCE_IDS = 10
_LAM = {"norm": "expected", "window": 12, "guard": 0, "prior_m": 100.0, "chain": "both"}
_T = 2.0

FINAL_CONFIG = {
    "name": "H_final_ewma+cusum+week",
    "count_mode": "all",
    "det": "hybrid",
    "parts": [
        {"det": "ewma", **_LAM, "alpha": 0.3, "L": 3.0 * _T, "min_week": 4},
        {"det": "cusum", **_LAM, "rho": 3.0, "h": 3.5 * _T, "min_week": 4},
        {"det": "count", "dist": "poisson", **_LAM, "thr": 3.0 * _T, "min_week": 4},
    ],
    "min_week": 4, "min_count": 2,
    "select": {"k": 3, "min_evidence": 2, "suppress_weeks": 4, "worsen": 2.0},
}

# Reliable fallback: one statistic (EWMA) on the same expected-count model and the same selection policy.
FALLBACK_CONFIG = {
    "name": "D_fallback_ewma", "count_mode": "all", "det": "ewma", **_LAM, "alpha": 0.3, "L": 5.5, "min_week": 4, "min_count": 2,
    "select": {"k": 3, "min_evidence": 2, "suppress_weeks": 4, "worsen": 2.0},
}
