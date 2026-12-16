"""Indic-E5-small embedding backends (frozen encoder).

Model:    cidcodes/indic-e5-small, pinned revision MODEL_REVISION (see below)
Pooling:  attention-masked mean pooling over last_hidden_state, then L2 normalisation
          (1_Pooling/config.json: pooling_mode_mean_tokens=true; modules.json has Normalize)
Prefix:   "query: " (model card: "query:" for queries and symmetric tasks). "passage: " and
          no-prefix are evaluated as ablations.
Max len:  128 tokens (tokenizer.json default truncation, and the model was trained at 128;
          99.2% of records are <= 128 tokens).

Backends:
  * "onnx-int8"  onnx/model_quantized.onnx via onnxruntime (no torch needed at inference)
  * "onnx-fp32"  onnx/model.onnx via onnxruntime
  * "st"         sentence-transformers / PyTorch (reference implementation)

The model must be downloaded beforehand (FULL_CODE/download_model.py); everything runs offline.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

MODEL_ID = "cidcodes/indic-e5-small"
MODEL_REVISION = "ffd733c5a6bf7176ac423d683da51a1fae3462a8"   # v2, HF main as of 2026-11-29
DEFAULT_PREFIX = "query: "
DEFAULT_MAX_LEN = 128


def default_model_dir() -> Path:
    env = os.environ.get("VOS_E5_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "models" / "indic-e5-small"


class E5Embedder:
    def __init__(self, model_dir: str | Path | None = None, backend: str = "onnx-int8", prefix: str = DEFAULT_PREFIX,
                 max_len: int = DEFAULT_MAX_LEN, threads: int | None = None, batch_size: int = 64):
        self.model_dir = Path(model_dir) if model_dir else default_model_dir()
        if not (self.model_dir / "tokenizer.json").exists():
            raise FileNotFoundError(f"Indic-E5 model not found in {self.model_dir}. Run FULL_CODE/download_model.py first "
                                    f"(or set VOS_E5_DIR).")
        self.backend, self.prefix, self.max_len, self.batch_size = backend, prefix, max_len, batch_size
        self.threads = threads or max(1, (os.cpu_count() or 4) // 2)
        t0 = time.perf_counter()
        if backend.startswith("onnx"):
            import onnxruntime as ort
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
            self.tok.enable_truncation(max_length=max_len)
            self.tok.no_padding()
            so = ort.SessionOptions()
            so.intra_op_num_threads = self.threads
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            f = "model_quantized.onnx" if backend == "onnx-int8" else "model.onnx"
            self.sess = ort.InferenceSession(str(self.model_dir / "onnx" / f), so, providers=["CPUExecutionProvider"])
            self.pad_id = self.tok.token_to_id("<pad>")
            if self.pad_id is None:
                self.pad_id = 1
        elif backend == "st":
            import torch
            from sentence_transformers import SentenceTransformer
            torch.set_num_threads(self.threads)
            self.st = SentenceTransformer(str(self.model_dir), device="cpu", local_files_only=True)
            self.st.max_seq_length = max_len
        else:
            raise ValueError(backend)
        self.load_seconds = time.perf_counter() - t0

    # -------------------------------------------------------------------------------------------------
    def _encode_onnx(self, texts: list[str]) -> np.ndarray:
        encs = self.tok.encode_batch([self.prefix + t for t in texts])
        # sort by length to minimise padding, restore order afterwards
        order = np.argsort([len(e.ids) for e in encs])
        out = np.zeros((len(texts), 384), np.float32)
        for s in range(0, len(order), self.batch_size):
            idx = order[s:s + self.batch_size]
            L = max(len(encs[i].ids) for i in idx)
            ids = np.full((len(idx), L), self.pad_id, np.int64)
            mask = np.zeros((len(idx), L), np.int64)
            for r, i in enumerate(idx):
                e = encs[i].ids
                ids[r, :len(e)] = e
                mask[r, :len(e)] = 1
            h = self.sess.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
            m = mask[..., None].astype(np.float32)
            v = (h * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            out[idx] = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)
        return out

    def encode(self, texts, show_progress: bool = False) -> np.ndarray:
        texts = [str(t) for t in texts]
        if self.backend == "st":
            return self.st.encode([self.prefix + t for t in texts], batch_size=self.batch_size, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=show_progress).astype(np.float32)
        chunk = 4096
        parts = []
        for s in range(0, len(texts), chunk):
            parts.append(self._encode_onnx(texts[s:s + chunk]))
            if show_progress:
                print(f"  embedded {min(s + chunk, len(texts))}/{len(texts)}", flush=True)
        return np.vstack(parts) if parts else np.zeros((0, 384), np.float32)
