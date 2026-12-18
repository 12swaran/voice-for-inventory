"""Reusable classifier: features -> three target models -> policy rules.

    clf = VoSClassifier(config).fit(train_df, taxonomy, embedder=None)
    pred = clf.predict(new_df)            # DataFrame: issue_type_id, severity, actionable (+ confidences)
    clf.save(path); VoSClassifier.load(path)

`train_df` / `new_df` need columns: text, channel, rating, store_id, store_known (from StoreResolver).
Only `text` + metadata are used as features; feedback ids, store ids and dates never are.

Target strategies
  issue       : one multiclass linear model (33 classes)
  severity    : "direct"      one 4-class model on all rows
                "decomposed"  impact model trained on low/medium-floor categories (target = severity) +
                              critical-vs-high model trained on high-floor categories; combined with the
                              predicted issue type's policy floor (severity = max(floor, impact))
  actionable  : "direct"      one binary model on all rows
                "decomposed"  specificity model trained only on rows where actionability is decided by
                              specificity (real issue AND routable); routing rules handle the rest
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC

from .features import metadata_matrix, model_text
from .policy import (
    NO_STORE_NEEDED,
    NON_ISSUE,
    SEV_ORDER,
    SEV_RANK,
    apply_policy,
    validate_taxonomy,
)

DEFAULT_CONFIG = {
    "features": {"word": True, "char": True, "emb": False, "meta": True, "w_word": 1.0, "w_char": 1.0, "w_emb": 1.0, "w_meta": 0.5},
    "issue": {"model": "svm", "C": 0.5, "class_weight": "balanced"},
    "severity": {"strategy": "decomposed", "model": "svm", "C": 0.5, "class_weight": None},
    "actionable": {"strategy": "decomposed", "model": "svm", "C": 0.5, "class_weight": None},
    "policy": ["severity_floor", "non_issue", "store_routing"],
    "calibrate": False,
}


# ------------------------------------------------------------------------------------------------ features
class FeatureBuilder:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                                    token_pattern=r"(?u)\b\w+\b", max_features=150_000) if cfg.get("word") else None
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                                    max_features=300_000) if cfg.get("char") else None

    def fit(self, df: pd.DataFrame):
        t = df["text"].map(lambda x: model_text(x, self.cfg.get("text")))
        if self.word is not None:
            self.word.fit(t)
        if self.char is not None:
            self.char.fit(t)
        return self

    def transform(self, df: pd.DataFrame, emb: np.ndarray | None = None) -> sparse.csr_matrix:
        t = df["text"].map(lambda x: model_text(x, self.cfg.get("text")))
        blocks = []
        if self.word is not None:
            blocks.append(self.word.transform(t) * self.cfg.get("w_word", 1.0))
        if self.char is not None:
            blocks.append(self.char.transform(t) * self.cfg.get("w_char", 1.0))
        if self.cfg.get("emb"):
            if emb is None:
                raise ValueError("config uses embeddings but none were supplied")
            blocks.append(sparse.csr_matrix(emb.astype(np.float64)) * self.cfg.get("w_emb", 1.0))
        if self.cfg.get("meta"):
            blocks.append(metadata_matrix(df) * self.cfg.get("w_meta", 1.0))
        return sparse.hstack(blocks).tocsr()


def make_estimator(spec: dict, calibrate: bool = False):
    m = spec.get("model", "svm")
    cw = spec.get("class_weight")
    if m == "svm":
        est = LinearSVC(C=spec.get("C", 0.5), class_weight=cw, max_iter=20000, random_state=0)
        if calibrate:
            est = CalibratedClassifierCV(est, method="sigmoid", cv=3)
        return est
    if m == "lr":
        return LogisticRegression(C=spec.get("C", 10.0), class_weight=cw, max_iter=5000, random_state=0)
    if m == "rbf":
        return SVC(C=spec.get("C", 3.0), kernel="rbf", gamma="scale", class_weight=cw, probability=calibrate, random_state=0)
    raise ValueError(m)


def scores(est, X) -> tuple[np.ndarray, np.ndarray]:
    """Return (classes, score matrix). Probabilities when available, otherwise decision scores."""
    if hasattr(est, "predict_proba") and (not isinstance(est, (LinearSVC, SVC)) or getattr(est, "probability", False)):
        return est.classes_, est.predict_proba(X)
    d = est.decision_function(X)
    if d.ndim == 1:
        d = np.vstack([-d, d]).T
    return est.classes_, d


# ------------------------------------------------------------------------------------------------ classifier
@dataclass
class VoSClassifier:
    config: dict = field(default_factory=lambda: json.loads(json.dumps(DEFAULT_CONFIG)))
    taxonomy: pd.DataFrame | None = None

    # ---- training ------------------------------------------------------------------------------------
    def fit(self, df: pd.DataFrame, taxonomy: pd.DataFrame, emb: np.ndarray | None = None):
        t0 = time.perf_counter()
        cfg = self.config
        self.taxonomy = taxonomy[["issue_type_id", "policy_severity_floor"]].copy()
        self.floor = dict(zip(taxonomy.issue_type_id, taxonomy.policy_severity_floor))
        self.fb = FeatureBuilder(cfg["features"]).fit(df)
        X = self.fb.transform(df, emb)
        y_i, y_s, y_a = df["issue_type_id"].to_numpy(), df["severity"].to_numpy(), df["actionable"].astype(int).to_numpy()
        cal = cfg.get("calibrate", False)
        self.m_issue = make_estimator(cfg["issue"], cal).fit(X, y_i)

        sev = cfg["severity"]
        if sev["strategy"] == "direct":
            self.m_sev = make_estimator(sev, cal).fit(X, y_s)
        else:
            fl = pd.Series(y_i).map(self.floor).to_numpy()
            low_rows = np.isin(fl, ["low", "medium"]) & ~np.isin(y_i, list(NON_ISSUE))
            self.m_impact = make_estimator(sev, cal).fit(X[low_rows], y_s[low_rows])
            hi_rows = fl == "high"
            y_crit = (y_s[hi_rows] == "critical").astype(int)
            spec = dict(sev, class_weight="balanced")
            self.m_crit = make_estimator(spec, cal).fit(X[hi_rows], y_crit) if y_crit.sum() >= 3 else None

        act = cfg["actionable"]
        if act["strategy"] == "direct":
            self.m_act = make_estimator(act, cal).fit(X, y_a)
        else:
            sk = df["store_known"].astype(bool).to_numpy()
            is_issue = ~np.isin(y_i, list(NON_ISSUE))
            routable = sk | np.isin(y_i, list(NO_STORE_NEEDED))
            rows = is_issue & routable
            self.m_act = make_estimator(act, cal).fit(X[rows], y_a[rows])
        self.train_seconds = time.perf_counter() - t0
        self.n_features = X.shape[1]
        return self

    # ---- prediction ----------------------------------------------------------------------------------
    def predict(
        self,
        df: pd.DataFrame,
        emb: np.ndarray | None = None,
        rules=None,
        taxonomy: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        expected_ids = getattr(getattr(self, "m_issue", None), "classes_", None)
        if taxonomy is not None:
            tax = validate_taxonomy(taxonomy, expected_issue_ids=expected_ids)
        else:
            if self.taxonomy is None:
                raise ValueError("VoSClassifier has no stored taxonomy; pass taxonomy explicitly")
            tax = self.taxonomy

        cfg = self.config
        X = self.fb.transform(df, emb)
        ci, si = scores(self.m_issue, X)
        issue = ci[si.argmax(1)]
        srt = np.sort(si, axis=1)
        out = pd.DataFrame({"issue_type_id": issue, "issue_margin": srt[:, -1] - srt[:, -2]}, index=df.index)

        sev = cfg["severity"]
        if sev["strategy"] == "direct":
            bias = float(sev.get("high_bias", 0.0))
            if bias:   # shift the decision towards high/critical (recall of dangerous complaints); chosen by nested CV
                cs, ss = scores(self.m_sev, X)
                cs, ss = list(cs), ss.copy()
                for c in ("high", "critical"):
                    if c in cs:
                        ss[:, cs.index(c)] += bias
                out["severity"] = np.array(cs)[ss.argmax(1)]
            else:
                out["severity"] = self.m_sev.predict(X)
        else:
            floor_map = (
                dict(zip(tax["issue_type_id"].astype(str), tax["policy_severity_floor"].astype(str)))
                if taxonomy is not None
                else self.floor
            )
            imp = self.m_impact.predict(X)
            fl = pd.Series(issue).map(floor_map).fillna("low").to_numpy()
            r = np.maximum(pd.Series(imp).map(SEV_RANK).to_numpy(), pd.Series(fl).map(SEV_RANK).to_numpy())
            if self.m_crit is not None:
                crit = self.m_crit.predict(X).astype(bool)
                r = np.where((fl == "high") & crit, 3, r)
            r = np.where(fl == "high", np.maximum(r, 2), r)
            r = np.where(fl == "critical", 3, r)
            out["severity"] = [SEV_ORDER[k] for k in r]

        ca, sa = scores(self.m_act, X)
        out["actionable"] = ca[sa.argmax(1)].astype(int)
        out["actionable_score"] = sa[:, list(ca).index(1)] if 1 in list(ca) else 0.0

        rules = cfg.get("policy", []) if rules is None else rules
        if cfg["actionable"]["strategy"] == "decomposed" and "store_routing" not in rules:
            rules = list(rules) + ["store_routing", "non_issue"]   # decomposed actionable is only defined with routing rules
        if rules:
            sk = df["store_known"].astype(bool).to_numpy() if "store_known" in df else None
            out[["issue_type_id", "severity", "actionable"]] = apply_policy(
                out[["issue_type_id", "severity", "actionable"]], tax, sk, df["text"], rules)[["issue_type_id", "severity", "actionable"]]
        return out

    # ---- persistence ---------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str | Path) -> VoSClassifier:
        return joblib.load(path)
