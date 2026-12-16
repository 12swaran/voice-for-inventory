"""CPU benchmark for the handover (selected engine v1.1), robust to a busy machine.

Absolute timings on this laptop are affected by whatever else is running. To still give a fair number, this script:
* interleaves the v1.0 model (archived; detect/submission build of 2026-12-16 morning, isolated benchmark 38 s for 39,769 rows)
  and the v1.1 model on the SAME rows, in the SAME process, alternating A-B-A-B, so both see the same background load;
* reports the v1.1 / v1.0 time ratio. Combined with the isolated v1.0 benchmark (results/cpu_benchmark.json), this gives a
  load-independent estimate for v1.1;
* records CPU load (psutil, sampled before and after) and the power state so that the conditions are disclosed;
* checks that the speed-patched policy (only rule candidates are regex-scanned) gives byte-identical predictions to
  submission/R5_predictions.csv.

    python FULL_CODE/experiments/20_cpu_benchmark_v11.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import psutil

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from vos_classifier.pipeline import ClassifierPipeline  # noqa: E402

N = 10_000
REPS = 3


def main() -> None:
    data = ROOT / "data"
    fb = pd.read_csv(data / "feedback.csv", dtype={"store_id": str})
    rows = fb.head(N)
    cpu_before = psutil.cpu_percent(interval=2.0)
    bat = psutil.sensors_battery()
    t = time.perf_counter()
    v11 = ClassifierPipeline.load()
    load_v11 = time.perf_counter() - t
    t = time.perf_counter()
    v10 = ClassifierPipeline.load(ROOT / "work" / "archive" / "vos_tfidf_v1.0.joblib")   # assets passed per classify() call
    load_v10 = time.perf_counter() - t
    v11.classify(rows.head(200))           # warm-up (imports, regex compile caches)
    v10.classify(rows.head(200), data)
    times = {"v1.0": [], "v1.1": []}
    for _ in range(REPS):
        t = time.perf_counter(); v10.classify(rows, data); times["v1.0"].append(time.perf_counter() - t)
        t = time.perf_counter(); v11.classify(rows); times["v1.1"].append(time.perf_counter() - t)
    med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
    ratio = med["v1.1"] / med["v1.0"]

    t = time.perf_counter()
    full = v11.classify(fb)
    full_s = time.perf_counter() - t
    sub = pd.read_csv(ROOT / "submission" / "R5_predictions.csv")
    identical = full[["feedback_id", "issue_type_id", "severity", "actionable"]].reset_index(drop=True).equals(sub)
    cpu_after = psutil.cpu_percent(interval=2.0)
    mi = psutil.Process().memory_info()
    iso = json.loads((ROOT / "results" / "cpu_benchmark.json").read_text())
    iso_full = [r for r in iso["runs"] if r.get("scenario") == "tfidf_pipeline_load_classify" and r.get("n_rows") == len(fb)]
    iso_s = min(r["classify_s"] for r in iso_full) if iso_full else None
    out = {
        "conditions": {"machine_cpu_percent_before": cpu_before, "machine_cpu_percent_after": cpu_after,
                       "on_battery": (not bat.power_plugged) if bat else None, "battery_percent": bat.percent if bat else None,
                       "note": "another workload (emerging-issue detector simulations) was running concurrently; absolute times are inflated"},
        "rows_interleaved": N, "reps": REPS, "times_s": {k: [round(x, 2) for x in v] for k, v in times.items()},
        "median_s": {k: round(v, 2) for k, v in med.items()}, "ratio_v11_over_v10": round(ratio, 3),
        "model_load_s": {"v1.1": round(load_v11, 2), "v1.0": round(load_v10, 2)},
        "full_39769_rows_s_under_load": round(full_s, 1), "full_rows_per_s_under_load": round(len(fb) / full_s, 0),
        "isolated_v1.0_full_classify_s": iso_s,
        "estimated_isolated_v1.1_full_classify_s": round(iso_s * ratio, 1) if iso_s else None,
        "peak_ram_mb": round(getattr(mi, "peak_wset", mi.rss) / 2**20, 0),
        "predictions_identical_to_submission": bool(identical),
        "model_file_mb": round((HERE / "trained_models" / "vos_tfidf_v1.joblib").stat().st_size / 2**20, 2),
    }
    (ROOT / "results" / "cpu_benchmark_v1.1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
