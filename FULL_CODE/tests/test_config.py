"""Settings files: defaults, loud failure, and an effect when a value changes (fault F11)."""
import json
import shutil

import pytest

from settings import DEFAULT_DIR, ConfigError, load_settings
from voice.escalation import escalation_rule
from voice.reports import trend_direction


@pytest.fixture
def folder(tmp_path, monkeypatch):
    shutil.copytree(DEFAULT_DIR, tmp_path / "c")
    monkeypatch.setenv("VOS_CONFIG_DIR", str(tmp_path / "c"))

    def change(name, edit):
        p = tmp_path / "c" / f"{name}.json"
        v = json.loads(p.read_text())
        edit(v)
        p.write_text(json.dumps(v))
    return change


def test_changing_one_value_changes_the_result(folder):
    assert trend_direction(0.8) == "up" and "actionable and" in escalation_rule()
    folder("product", lambda v: v["trend"].update(flat_band_pp=1.0))
    folder("product", lambda v: v["escalation"].update(require_actionable=False))
    assert trend_direction(0.8) == "flat" and "actionable and" not in escalation_rule()


def test_detector_threshold_reaches_the_detector(folder):
    from emerging.config import FINAL_CONFIG
    assert load_settings("detector") == FINAL_CONFIG
    folder("detector", lambda v: v["select"].update(k=1))
    assert load_settings("detector")["select"]["k"] == 1 != FINAL_CONFIG["select"]["k"]


@pytest.mark.parametrize("name,edit", [
    ("detector", lambda v: v["select"].update(k=5)),                    # official limit: 3 flags a week
    ("detector", lambda v: v["select"].update(min_evidence=1)),         # official minimum: 2 records
    ("detector", lambda v: v.pop("min_week")),
    ("product", lambda v: v["trend"].update(flat_band_pp="half")),
    ("product", lambda v: v.update(typo=1)),
    ("classifier", lambda v: v.update(transcripts="agent_only")),
])
def test_bad_settings_stop_with_a_clear_message(folder, name, edit):
    folder(name, edit)
    with pytest.raises(ConfigError, match=f"{name}.json"):
        load_settings(name)


def test_saved_model_was_trained_with_the_committed_text_settings():
    from vos_classifier import load_engine
    want = load_settings("classifier")
    used = load_engine().clf.fb.cfg.get("text") or {"transcripts": "full", "expand_shorthand": False}
    assert (used["transcripts"], used["expand_shorthand"]) == (want["transcripts"], want["expand_shorthand"])


def test_model_checksum_checked_before_deserialization(tmp_path, monkeypatch):
    from vos_classifier import pipeline

    model = tmp_path / "test.joblib"
    model.write_bytes(b"invalid")
    model.with_suffix(".sha256").write_text("0" * 64)
    monkeypatch.setattr(pipeline, "DEFAULT_MODEL_PATH", model)
    with pytest.raises(ValueError, match="checksum mismatch"):
        pipeline.ClassifierPipeline.load(model)
