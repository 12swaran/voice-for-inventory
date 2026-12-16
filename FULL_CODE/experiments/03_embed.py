"""Experiment B prep - compute frozen Indic-E5-small embeddings and cache them (experiment use only).

The production classifier never relies on this cache: it re-embeds whatever records it is given
(jury runs use disguised ids, so cached embeddings keyed by feedback_id would be useless).

Run:
  python FULL_CODE/experiments/03_embed.py --work work --backend onnx-int8 --prefix "query: "  --rows all
  python FULL_CODE/experiments/03_embed.py --work work --backend onnx-fp32 --prefix "query: "  --rows all
  python FULL_CODE/experiments/03_embed.py --work work --backend onnx-int8 --prefix "passage: " --rows labelled
  python FULL_CODE/experiments/03_embed.py --work work --backend onnx-int8 --prefix ""          --rows labelled
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vos_classifier.embed import MODEL_REVISION, E5Embedder  # noqa: E402


def tag(backend: str, prefix: str) -> str:
    p = prefix.strip().rstrip(":") or "noprefix"
    return f"{backend}_{p}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--backend", default="onnx-int8")
    ap.add_argument("--prefix", default="query: ")
    ap.add_argument("--rows", default="all", choices=["all", "labelled"])
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    W = Path(a.work)
    df = pd.read_pickle(W / "prepared.pkl")
    if a.rows == "labelled":
        df = df[df.labelled]
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    emb = E5Embedder(backend=a.backend, prefix=a.prefix, threads=a.threads, batch_size=a.batch)
    t0 = time.perf_counter()
    X = emb.encode(df.text.tolist(), show_progress=True)
    dt = time.perf_counter() - t0
    t = tag(a.backend, a.prefix)
    np.save(W / f"emb_{t}_{a.rows}.npy", X)
    df[["feedback_id"]].to_csv(W / f"emb_{t}_{a.rows}_ids.csv", index=False)
    info = dict(model=f"cidcodes/indic-e5-small@{MODEL_REVISION}", backend=a.backend, prefix=a.prefix, rows=int(len(df)),
                threads=emb.threads, batch=a.batch, load_seconds=round(emb.load_seconds, 2), embed_seconds=round(dt, 2),
                records_per_second=round(len(df) / dt, 1), rss_delta_mb=round((proc.memory_info().rss - rss0) / 2**20, 1),
                peak_rss_mb=round(proc.memory_info().peak_wset / 2**20, 1) if hasattr(proc.memory_info(), "peak_wset") else None)
    (W / f"emb_{t}_{a.rows}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
