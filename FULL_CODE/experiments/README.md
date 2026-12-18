# Experiments

Research scripts. Nothing here is needed to run the product or the submission.

**Current scripts.** They need only `data/` and write to `FULL_CODE/docs/evidence/`.

| Script | Question | Result |
|---|---|---|
| `21_text_preparation.py` | Does removing the call agent's lines or expanding staff shorthand help? | `text_preparation.json` |
| `22_safety_word_audit.py` | Should a safety word alone raise severity? | `safety_word_audit.json` |
| `23_validation.py` | How good is the classifier on weeks it has not seen, per language? | `validation.json` |
| `24_out_of_fold_score.py` | What does the official evaluator say without the in-sample advantage? | `score_oof.json` |
| `detector/31_channel_boost.py` | Should reports from several channels raise the alert score? | `channel_boost.json`, `.csv` |
| `detector/32_simulation_check.py` | How does the detector do with the current classifier? | `detector_simulation.json` |
| `detector/33_cooldown.py` | Repeat an alert after 3 or 4 weeks? | `cooldown.csv` |

Run one with, for example, `python FULL_CODE/experiments/23_validation.py`.

**Earlier scripts** (`01` to `20`, `detector/20` to `30`) chose the model and the detector. They write to `FULL_CODE/local_state/experiments/`, or to the folder in the environment variable `VOS_EXPERIMENTS_DIR`. Scripts 03 to 13 also need the packages in `FULL_CODE/requirements-experiments.txt`, a Hugging Face model and an AI-labelled sample; those two are not shipped, so these scripts cannot be rerun from this repository alone. Their results are kept in `FULL_CODE/docs/evidence/previous_model/`.
