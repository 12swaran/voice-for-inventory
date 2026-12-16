"""Section 23 - build the independent (AI-labelled) evaluation sample from UNLABELLED weeks 14-26.

  * random sample: N_RANDOM records from weeks 14-26, fixed seed
  * balanced sample: N_PER_LANG extra records per heuristic language (en / hi / ta / mr), disjoint from the random sample

The sheet written here contains ONLY input fields (text, channel, rating, store_id presence). It is created
before any model predicts these rows; reference labels are added by hand in independent_test_labels.csv.
These labels are NEVER used for training or tuning (no training script reads that file).

Run: python FULL_CODE/experiments/09_make_independent_sample.py --work work --out independent_eval
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SEED = 20261216
N_RANDOM = 300
N_PER_LANG = 30


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default="independent_eval")
    a = ap.parse_args()
    O = Path(a.out)
    O.mkdir(exist_ok=True, parents=True)
    df = pd.read_pickle(Path(a.work) / "prepared.pkl")
    pool = df[(df.week >= 14) & (~df.labelled)].copy()
    rnd = pool.sample(N_RANDOM, random_state=SEED).assign(sample="random")
    rest = pool.drop(rnd.index)
    bal = pd.concat([rest[rest.lang == l].sample(N_PER_LANG, random_state=SEED) for l in ("en", "hi", "ta", "mr")]).assign(sample="balanced_lang")
    s = pd.concat([rnd, bal])
    s["has_store_id"] = s.store_id.notna().astype(int)
    s["locality_named_in_text"] = s.store_source.isin(["text_exact", "text_fuzzy"]).astype(int)
    cols = ["feedback_id", "sample", "week", "channel", "rating", "has_store_id", "locality_named_in_text", "lang", "text"]
    s = s[cols].rename(columns={"lang": "lang_heuristic"}).reset_index(drop=True)
    s.insert(0, "row", range(1, len(s) + 1))
    s.to_csv(O / "independent_sample_inputs.csv", index=False, encoding="utf-8")
    print(s["sample"].value_counts().to_dict(), s.lang_heuristic.value_counts().to_dict(), s.channel.value_counts().to_dict())


if __name__ == "__main__":
    main()
