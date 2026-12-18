"""Voice-of-Store feedback classification engine (R5 hackathon).

Selected engine: TF-IDF (word + char n-grams + metadata) -> linear SVMs -> official policy rules. CPU-only, offline.

Public entry points:
    vos_classifier.classify_feedback(df_or_texts)     classify new feedback with the committed model (no retraining)
    vos_classifier.load_engine()                      cached ClassifierPipeline handle (.classify / .classify_text)
    vos_classifier.pipeline.ClassifierPipeline        train / classify / save / load / export_components
    vos_classifier.langid.detect_language(text)
    vos_classifier.stores.StoreResolver
    vos_classifier.policy.apply_policy(df, taxonomy)
"""
__version__ = "1.2.0"


def classify_feedback(feedback, data_dir=None, model_path=None, taxonomy=None):
    from .pipeline import DEFAULT_MODEL_PATH
    from .pipeline import classify_feedback as _cf
    return _cf(feedback, data_dir, model_path or DEFAULT_MODEL_PATH, taxonomy=taxonomy)


def load_engine(path=None):
    from .pipeline import DEFAULT_MODEL_PATH
    from .pipeline import load_engine as _le
    return _le(path or DEFAULT_MODEL_PATH)
