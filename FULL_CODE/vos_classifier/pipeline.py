"""Production / integration interface for the Voice-of-Store classifier (selected engine: TF-IDF + linear SVM + policy rules).

Classify new feedback WITHOUT retraining:

    import sys; sys.path.insert(0, "FULL_CODE")
    from vos_classifier import classify_feedback, load_engine

    preds = classify_feedback(df)                                         # DataFrame with at least a `text` column
    preds = classify_feedback(["Bread was mouldy at the Kothrud store"])  # or a list of texts

    engine = load_engine()                       # cached ClassifierPipeline (same as ClassifierPipeline.load())
    preds = engine.classify(df)                  # uses store master / taxonomy / calendar bundled in the model file
    preds = engine.classify(df, data_dir)        # or re-read them from a (possibly disguised) data folder
    engine.classify_text("cashier was rude at counter 3", channel="in_app", store_id="S01")

Retrain from the official labels (only when the labelled data changes):

    python FULL_CODE/train_final.py --data data          (writes FULL_CODE/trained_models/vos_tfidf_v1.joblib + components)

Input:
* `text` is required.
* Optional (used when present): feedback_id, channel, created_at, store_id, rating.
* Missing optional columns get neutral values.

Output columns:
* feedback_id, issue_type_id, severity, actionable
* issue_type_name, owner_function, issue_margin (top-1 minus top-2 SVM score)
* needs_review (issue_margin < review threshold, or a safety word in a record rated low/medium under a low-floor issue)
* safety_word (hygiene / safety / allergen / misconduct when that second reason applies, else empty)
* lang, store_id_original, store_id_inferred, store_source, store_evidence_ok

Everything runs offline on CPU. The selected engine never imports onnxruntime, tokenizers, huggingface_hub or torch.
Nothing is hard-coded (no ids, dates or paths), so a disguised copy of the data works unchanged.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from settings import load_settings

from .features import add_basic_columns
from .langid import detect_language
from .model import VoSClassifier
from .policy import SEV_RANK, safety_word_family, validate_taxonomy
from .stores import StoreResolver

ENGINE_VERSION = "1.2.0"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "trained_models" / "vos_tfidf_v1.joblib"

# Final selected configuration (see FINAL_EVALUATION_REPORT.md):
# * TF-IDF word + char + meta features, linear SVMs.
# * Direct severity (+ policy floors), decomposed actionable (specificity model + routing rule).
# * Official policy rules, plus the word-anchored harm rules (v1.1) that recover critical severity.
# Issue/actionable C values: chosen by 3-fold GroupKFold inner CV on weeks 1-10 only (experiment A, A_word+char+meta|svm).
# Severity class_weight="balanced" + high_bias=0.2: chosen by nested GroupKFold CV
# (experiments 18 / 18b, official labels only) to raise recall of high/critical complaints without lowering the
# classification score.
FINAL_CONFIG = {
    "features": {"word": True, "char": True, "emb": False, "meta": True, "w_meta": 0.5},
    "issue": {"model": "svm", "C": 3.0, "class_weight": "balanced"},
    "severity": {"strategy": "direct", "model": "svm", "C": 3.0, "class_weight": "balanced", "high_bias": 0.2},
    "actionable": {"strategy": "decomposed", "model": "svm", "C": 3.0, "class_weight": None},
    "policy": ["severity_floor", "non_issue", "store_routing", "critical_harm", "critical_harm_ext"],
    "calibrate": False,
}


def _text_options() -> dict | None:
    """Text preparation from configs/classifier.json. It is stored inside the trained model, so changing the file has an
    effect only after `train_final.py` runs again. Evidence: docs/evidence/text_preparation.json."""
    s = load_settings("classifier")
    if s["transcripts"] == "full" and not s["expand_shorthand"]:
        return None
    return s if s["expand_shorthand"] else {"transcripts": s["transcripts"], "expand_shorthand": False}


if _text_options():
    FINAL_CONFIG["features"]["text"] = _text_options()

# Evaluated alternative, NOT selected. Adds frozen Indic-E5-small INT8 embeddings: about +0.004 classification score on
# official folds, tied on the independent sample. Needs the 113 MB ONNX model and roughly 10-15 min to embed 39,769 rows
# on this CPU. Kept only so the judges' comparison can be reproduced (needs requirements-experiments.txt).
HYBRID_CONFIG = {
    "features": {"word": True, "char": True, "emb": True, "meta": True, "w_meta": 0.5, "w_emb": 1.0},
    "issue": {"model": "svm", "C": 1.0, "class_weight": "balanced"},
    "severity": {"strategy": "direct", "model": "svm", "C": 3.0, "class_weight": None},
    "actionable": {"strategy": "decomposed", "model": "svm", "C": 3.0, "class_weight": None},
    "policy": ["severity_floor", "non_issue", "store_routing", "critical_harm", "critical_harm_ext"],
    "calibrate": False,
}

# needs_review threshold on issue_margin (top-1 minus top-2 SVM score) = 20th percentile of the margin on the official
# weeks 11-13 validation predictions of a weeks 1-10 model (docs/evidence/validation.json, "review_threshold"). On that
# validation the flagged 20% held 98% of all issue-type errors (issue accuracy 0.71 flagged vs 0.998 not flagged).
REVIEW_MARGIN = 0.618

REQUIRED = ["text"]
OPTIONAL_DEFAULTS = {"channel": None, "created_at": pd.NaT, "store_id": None, "rating": np.nan}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_assets(data_dir: Path) -> dict:
    d = Path(data_dir)
    return {
        "store_master": pd.read_csv(d / "store_master.csv", dtype={"store_id": str}),
        "week_calendar": pd.read_csv(d / "week_calendar.csv"),
        "taxonomy": pd.read_csv(d / "issue_taxonomy.csv"),
    }


class ClassifierPipeline:
    def __init__(self, clf: VoSClassifier, meta: dict | None = None, assets: dict | None = None):
        self.clf = clf
        self.meta = meta or {}
        self.assets = assets or {}   # store_master / week_calendar / taxonomy DataFrames bundled at training time
        self.embedder = None

    # ------------------------------------------------------------------------------------------------ inputs
    @staticmethod
    def _coerce_input(fb) -> pd.DataFrame:
        if isinstance(fb, str):
            fb = [fb]
        if isinstance(fb, (list, tuple, pd.Series)):
            fb = pd.DataFrame({"text": list(fb)})
        if not isinstance(fb, pd.DataFrame):
            raise TypeError("feedback must be a DataFrame, a list of texts or a single text")
        missing = [c for c in REQUIRED if c not in fb.columns]
        if missing:
            raise ValueError(f"feedback is missing required column(s): {missing}")
        fb = fb.copy()
        if "feedback_id" not in fb.columns:
            fb["feedback_id"] = [f"NEW-{i:06d}" for i in range(len(fb))]
        for c, v in OPTIONAL_DEFAULTS.items():
            if c not in fb.columns:
                fb[c] = v
        sid = fb["store_id"].astype(object).where(fb["store_id"].notna(), None)
        fb["store_id"] = [s.strip() if isinstance(s, str) and s.strip() else None for s in sid]
        return fb.reset_index(drop=True)

    def _assets_for(self, data_dir) -> dict:
        if data_dir is not None:
            return _read_assets(Path(data_dir))
        if not self.assets:
            raise ValueError("this model file has no bundled assets; pass data_dir=<folder with store_master.csv, "
                             "week_calendar.csv, issue_taxonomy.csv>")
        return self.assets

    @staticmethod
    def _prepare(fb: pd.DataFrame, assets: dict) -> pd.DataFrame:
        """Shared preprocessing (identical for training and inference): basic columns, store resolution, language tag."""
        df = add_basic_columns(fb, assets["week_calendar"])
        df["store_id"] = df["store_id"].where(df["store_id"].notna() & (df["store_id"].astype(str).str.strip() != ""), None)
        res = StoreResolver(assets["store_master"]).resolve(df)
        df = pd.concat([df, res], axis=1)
        df["store_known"] = df.store_source.isin(["store_id", "text_exact", "text_fuzzy"])
        df["lang"] = df.text.map(detect_language)
        return df

    def _emb(self, df):
        if not self.clf.config["features"].get("emb"):
            return None
        if self.embedder is None:   # HYBRID_CONFIG only; the selected TF-IDF engine never reaches this line
            from .embed import E5Embedder
            self.embedder = E5Embedder(backend=self.meta.get("e5_backend", "onnx-int8"))
        return self.embedder.encode(df.text.tolist())

    # ------------------------------------------------------------------------------------------------ training
    @classmethod
    def train(cls, data_dir: str | Path, config: dict | None = None, review_margin: float = REVIEW_MARGIN) -> "ClassifierPipeline":
        """Fit on ALL official labels in data_dir/feedback_labels_train.csv (weeks 1-13). Reads no other label file."""
        import sklearn
        data_dir = Path(data_dir)
        t0 = time.perf_counter()
        fb = pd.read_csv(data_dir / "feedback.csv", dtype={"store_id": str})
        lab_path = data_dir / "feedback_labels_train.csv"
        lab = pd.read_csv(lab_path)
        assets = _read_assets(data_dir)
        tr = fb.merge(lab, on="feedback_id", how="inner")
        if len(tr) != len(lab):
            raise ValueError(f"{len(lab) - len(tr)} labelled ids not found in feedback.csv")
        tr = cls._prepare(tr, assets)
        pipe = cls(VoSClassifier(json.loads(json.dumps(config or FINAL_CONFIG))), assets=assets)
        pipe.clf.fit(tr, assets["taxonomy"], pipe._emb(tr))
        pipe.meta.update(
            engine_version=ENGINE_VERSION, n_train=int(len(tr)), train_seconds=round(time.perf_counter() - t0, 2),
            train_weeks=[int(tr.week.min()), int(tr.week.max())], label_file=lab_path.name, label_sha256=_sha256(lab_path),
            label_counts={"issue_types": int(tr.issue_type_id.nunique()),
                          **{f"severity_{k}": int(v) for k, v in tr.severity.value_counts().items()},
                          "actionable_1": int(tr.actionable.sum())},
            n_features=int(pipe.clf.n_features), config=pipe.clf.config, review_margin=float(review_margin),
            trained_at=time.strftime("%Y-%m-%d %H:%M:%S"), python=platform.python_version(), sklearn=sklearn.__version__,
            numpy=np.__version__, pandas=pd.__version__)
        return pipe

    # ------------------------------------------------------------------------------------------------ inference
    def classify(
        self,
        fb,
        data_dir: str | Path | None = None,
        review_margin: float | None = None,
        taxonomy: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Classify new or existing feedback without retraining. `fb`: DataFrame (needs `text`), list of texts or a text."""
        fb = self._coerce_input(fb)
        assets = self._assets_for(data_dir)
        expected_ids = getattr(getattr(self.clf, "m_issue", None), "classes_", None)
        raw_tax = taxonomy if taxonomy is not None else assets.get("taxonomy")
        tax = validate_taxonomy(
            raw_tax,
            expected_issue_ids=expected_ids,
            required_cols={"owner_function"},
        )
        df = self._prepare(fb, assets)
        pred = self.clf.predict(df, self._emb(df), taxonomy=tax)
        owner = dict(zip(tax["issue_type_id"], tax["owner_function"]))
        name = dict(zip(tax["issue_type_id"], tax["issue_type"])) if "issue_type" in tax.columns else {}
        thr = self.meta.get("review_margin", REVIEW_MARGIN) if review_margin is None else review_margin
        floor = tax.set_index("issue_type_id")["policy_severity_floor"].map(SEV_RANK)
        low = pred.issue_type_id.map(floor).lt(2) & pred.severity.map(SEV_RANK).lt(2)
        safety = safety_word_family(df.text.where(low, ""))          # labels stay as predicted; a person checks these
        return pd.DataFrame({
            "feedback_id": df.feedback_id.values,
            "issue_type_id": pred.issue_type_id.values,
            "severity": pred.severity.values,
            "actionable": pred.actionable.astype(int).values,
            "issue_type_name": pred.issue_type_id.map(name).values,
            "owner_function": pred.issue_type_id.map(owner).values,
            "issue_margin": np.round(pred.issue_margin.values, 4),
            "needs_review": ((pred.issue_margin.values < thr) | safety.ne("").values).astype(int),
            "safety_word": safety.values,
            "lang": df.lang.values,
            "store_id_original": df.store_id_original.values,
            "store_id_inferred": df.store_id_inferred.values,
            "store_source": df.store_source.values,
            "store_evidence_ok": df.store_evidence_ok.values,
        })

    def classify_text(self, text: str, **fields) -> dict:
        """Single record: classify_text("...", channel="in_app", store_id="S01", rating=2)."""
        return self.classify(pd.DataFrame([{"text": text, **fields}])).iloc[0].to_dict()

    # ------------------------------------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        import joblib
        emb, self.embedder = self.embedder, None
        joblib.dump(self, path, compress=3)
        self.embedder = emb

    @staticmethod
    def load(path: str | Path = DEFAULT_MODEL_PATH) -> "ClassifierPipeline":
        import joblib
        # Only load trusted local models. Check the bundled binary before deserializing it.
        model = Path(path)
        if model.resolve() == DEFAULT_MODEL_PATH.resolve():
            checksum = model.with_suffix(".sha256").read_text(encoding="ascii").split()[0]
            if _sha256(model) != checksum:
                raise ValueError("Model checksum mismatch. Restore the model from the trusted release.")
        pipe = joblib.load(model)
        if not hasattr(pipe, "assets"):   # model files written by engine < 1.1
            pipe.assets = {}
        return pipe

    def export_components(self, out_dir: str | Path) -> dict:
        """Write the fitted pieces separately: the two TF-IDF vectorisers, the three SVMs, the preprocessing assets and a JSON
        description of preprocessing + rules. The single .joblib file remains the supported way to load the engine."""
        import joblib

        from . import policy
        from .features import META_NAMES
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        c = self.clf
        files = {}
        parts = {"word_tfidf_vectorizer.joblib": c.fb.word, "char_tfidf_vectorizer.joblib": c.fb.char,
                 "issue_type_svm.joblib": c.m_issue, "severity_svm.joblib": getattr(c, "m_sev", None),
                 "actionable_specificity_svm.joblib": c.m_act}
        for fn, obj in parts.items():
            if obj is not None:
                joblib.dump(obj, out_dir / fn, compress=3)
                files[fn] = (out_dir / fn).stat().st_size
        for k, v in self.assets.items():
            v.to_csv(out_dir / f"asset_{k}.csv", index=False)
            files[f"asset_{k}.csv"] = (out_dir / f"asset_{k}.csv").stat().st_size
        f = c.config["features"]
        pre = {
            "engine_version": ENGINE_VERSION, "config": c.config,
            "feature_blocks_in_order": ["word_tfidf (1-2 grams)", "char_wb_tfidf (2-5 grams)", f"meta ({len(META_NAMES)} cols)"],
            "feature_weights": {"w_word": f.get("w_word", 1.0), "w_char": f.get("w_char", 1.0), "w_meta": f.get("w_meta", 1.0)},
            "word_vocab_size": len(c.fb.word.vocabulary_), "char_vocab_size": len(c.fb.char.vocabulary_), "meta_feature_names": META_NAMES,
            "text_options": f.get("text") or "full text", "text_cleaning": "lower-case; [redacted] -> redactedtoken; 3+ repeated letters -> 2; emojis space-separated (features.clean_text)",
            "severity": "direct SVM, then max(prediction, taxonomy policy floor), then harm rules -> critical",
            "actionable": "SVM trained only on real, routable issues (= is it specific?); non-issues -> 0; store-dependent issue with no "
                          "identifiable store -> 0",
            "policy_rules_in_order": c.config["policy"], "harm_regex": policy.HARM.pattern,
            "undeclared_allergen_regex (IT18 only)": policy.UNDECLARED_ALLERGEN.pattern,
            "physical_assault_regex (IT04 only)": policy.PHYSICAL_ASSAULT.pattern,
            "high_floor_types": sorted(policy.HIGH_FLOOR_TYPES), "no_store_needed_types": sorted(policy.NO_STORE_NEEDED),
            "non_issue_types": sorted(policy.NON_ISSUE), "review_margin": self.meta.get("review_margin", REVIEW_MARGIN),
            "store_resolution": "valid store_id; else exactly one store locality named in the text (exact, word-boundary); else a unique "
                                "fuzzy match (rapidfuzz ratio >= 90, locality >= 6 chars)",
            "language_id": "heuristic keyword/script scorer (langid.detect_language); 77/80 = 96% on a manual audit",
        }
        (out_dir / "preprocessing.json").write_text(json.dumps(pre, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "model_card.json").write_text(json.dumps(self.meta, indent=2, default=str), encoding="utf-8")
        return files


# ---------------------------------------------------------------------------------------------------- module helpers
_ENGINE_CACHE: dict = {}


def load_engine(path: str | Path = DEFAULT_MODEL_PATH) -> ClassifierPipeline:
    """Load the committed engine once and cache it."""
    key = str(Path(path).resolve())
    if key not in _ENGINE_CACHE:
        _ENGINE_CACHE[key] = ClassifierPipeline.load(path)
    return _ENGINE_CACHE[key]


def classify_feedback(
    feedback,
    data_dir: str | Path | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    taxonomy: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Classify new feedback with the committed model: no retraining, no network."""
    return load_engine(model_path).classify(feedback, data_dir, taxonomy=taxonomy)
