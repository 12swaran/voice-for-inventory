"""Phase 7 - CPU benchmark (cold start, training, embedding, inference, RAM, model size).

Each scenario runs in a FRESH subprocess so model-loading and peak-RAM numbers are honest cold-start values.

Run: python FULL_CODE/experiments/07_cpu_benchmark.py            (all scenarios)
     python FULL_CODE/experiments/07_cpu_benchmark.py --one <scenario> --n <rows> [--threads T --batch B --maxlen L]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FULL_CODE"))


def peak_mb() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)


def one(scenario: str, n: int, threads: int, batch: int, maxlen: int) -> dict:
    t_start = time.perf_counter()
    import numpy as np
    import pandas as pd
    t_imp = time.perf_counter() - t_start
    data = ROOT / "data"
    fb = pd.read_csv(data / "feedback.csv", dtype={"store_id": str})
    if n == -1:      # "late-week historical prefix": everything up to the Sunday of week 26 minus 0 (= full) / week 20
        pass
    rows = fb if n == 0 else fb.iloc[:n] if n > 0 else fb[pd.to_datetime(fb.created_at) < pd.Timestamp(pd.read_csv(data / "week_calendar.csv").week_start.iloc[20])]
    r = {"scenario": scenario, "n_rows": int(len(rows)), "threads": threads, "batch": batch, "max_len": maxlen, "import_s": round(t_imp, 2)}

    if scenario in ("e5_onnx_int8", "e5_onnx_fp32", "e5_torch"):
        from vos_classifier.embed import E5Embedder
        be = {"e5_onnx_int8": "onnx-int8", "e5_onnx_fp32": "onnx-fp32", "e5_torch": "st"}[scenario]
        e = E5Embedder(backend=be, threads=threads, batch_size=batch, max_len=maxlen)
        r["model_load_s"] = round(e.load_seconds, 2)
        t = time.perf_counter()
        X = e.encode(rows.text.tolist())
        r["embed_s"] = round(time.perf_counter() - t, 2)
        r["records_per_s"] = round(len(rows) / r["embed_s"], 1)
        f = {"onnx-int8": "onnx/model_quantized.onnx", "onnx-fp32": "onnx/model.onnx", "st": "model.safetensors"}[be]
        r["model_file_mb"] = round((ROOT / "models" / "indic-e5-small" / f).stat().st_size / 2**20, 1)
    elif scenario in ("tfidf_pipeline_train", "hybrid_pipeline_train"):
        from vos_classifier.pipeline import FINAL_CONFIG, ClassifierPipeline
        cfg = json.loads(json.dumps(FINAL_CONFIG))
        if scenario == "hybrid_pipeline_train":
            cfg["features"].update(emb=True, w_emb=1.0)
        t = time.perf_counter()
        pipe = ClassifierPipeline.train(data, cfg)
        r["train_s"] = round(time.perf_counter() - t, 2)
        t = time.perf_counter()
        out = pipe.classify(rows, data)
        r["classify_s"] = round(time.perf_counter() - t, 2)
        r["records_per_s"] = round(len(rows) / r["classify_s"], 1)
        p = ROOT / "work" / f"bench_{scenario}.joblib"
        pipe.save(p)
        r["saved_model_mb"] = round(p.stat().st_size / 2**20, 2)
    elif scenario == "tfidf_pipeline_load_classify":
        from vos_classifier.pipeline import ClassifierPipeline
        t = time.perf_counter()
        pipe = ClassifierPipeline.load(ROOT / "FULL_CODE" / "trained_models" / "vos_tfidf_v1.joblib")
        r["model_load_s"] = round(time.perf_counter() - t, 2)
        t = time.perf_counter()
        out = pipe.classify(rows, data)
        r["classify_s"] = round(time.perf_counter() - t, 2)
        r["records_per_s"] = round(len(rows) / r["classify_s"], 1)
    r["peak_ram_mb"] = peak_mb()
    r["total_wall_s"] = round(time.perf_counter() - t_start, 2)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", default=None)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--maxlen", type=int, default=128)
    ap.add_argument("--out", default=str(ROOT / "results" / "cpu_benchmark.json"))
    a = ap.parse_args()
    if a.one:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        print("RESULT " + json.dumps(one(a.one, a.n, a.threads, a.batch, a.maxlen)))
        return

    plan = []
    for n in (100, 1000, 5000, -1, 0):
        plan.append(("tfidf_pipeline_load_classify", n, 8, 64, 128))
    plan.append(("tfidf_pipeline_train", 0, 8, 64, 128))
    for n in (100, 1000, 5000):
        plan.append(("e5_onnx_int8", n, 8, 64, 128))
    # full 39,769-row INT8 embedding was measured by 03_embed.py (6 threads): see work/emb_onnx-int8_query_all.json
    for n in (1000,):
        plan.append(("e5_onnx_fp32", n, 8, 64, 128))
        plan.append(("e5_torch", n, 8, 64, 128))
    for th in (4, 12):
        plan.append(("e5_onnx_int8", 1000, th, 64, 128))
    for b in (16, 128):
        plan.append(("e5_onnx_int8", 1000, 8, b, 128))
    for L in (64, 256):
        plan.append(("e5_onnx_int8", 1000, 8, 64, L))
    results = []
    outp = Path(a.out)
    if outp.exists():
        results = json.loads(outp.read_text()).get("runs", [])
    done = {(r["scenario"], r["n_req"], r["threads"], r["batch"], r["max_len"]) for r in results}
    for sc, n, th, b, L in plan:
        if (sc, n, th, b, L) in done:
            continue
        cmd = [sys.executable, __file__, "--one", sc, "--n", str(n), "--threads", str(th), "--batch", str(b), "--maxlen", str(L)]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
        if not line:
            print("FAILED", sc, n, p.stderr[-2000:])
            results.append({"scenario": sc, "n_req": n, "threads": th, "batch": b, "max_len": L, "error": p.stderr[-500:]})
        else:
            r = json.loads(line[0][7:])
            r["n_req"] = n
            results.append(r)
            print(json.dumps(r), flush=True)
        import platform

        import psutil
        outp.write_text(json.dumps({"hardware": {"cpu": platform.processor(), "logical_cpus": os.cpu_count(),
                                                 "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "os": platform.platform(),
                                                 "python": platform.python_version(), "gpu": "Intel Iris Xe (not used; no CUDA)"},
                                    "runs": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
