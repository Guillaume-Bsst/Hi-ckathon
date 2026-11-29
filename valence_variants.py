# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
"""Valence submissions: the lexicon teacher corrected on formulaic speeches (hickathon.formulas).

Writes, with the arousal column copied from --arousal-from:
- valence_procedural.csv: procedural formulas set to a neutral value;
- valence_interjections.csv: short approval / disapproval interjections set to high / low values;
- valence_formulas.csv: both corrections.
Prints how many speeches each rule touches, by parliament, and the most frequent texts it catches.

Example:
    python valence_variants.py
"""

import argparse

import numpy as np
import polars as pl

from hickathon import data
from hickathon.config import ID, SOURCE, SUBMISSIONS_DIR, TARGETS
from hickathon.formulas import FormulaCorrection, check_patterns, normalised
from hickathon.weak import LexiconTeacher


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arousal-from", default="latent_factor")
    args = p.parse_args()
    check_patterns()

    train, test = data.load("train"), data.load("test")
    teacher = LexiconTeacher()
    corr = FormulaCorrection().fit(teacher.scores(train)[:, 0])
    print(f"neutral {corr.neutral:.3f}, high {corr.high:.3f}, low {corr.low:.3f}")

    valence = teacher.scores(test)[:, 0]
    masks = corr.masks(test)
    src = test.get_column(SOURCE).to_numpy()
    text = normalised(test)
    for name, m in masks.items():
        share = {s: round(float(m[src == s].mean()), 3) for s in np.unique(src)}
        print(f"\n{name}: {m.sum()} test speeches ({m.mean():.1%}), share by parliament {share}, "
              f"teacher mean on them {valence[m].mean():.3f}")
        top = (pl.DataFrame({"txt": text.to_numpy()[m], "v": valence[m]})
               .group_by("txt").agg(pl.len().alias("n"), pl.col("v").mean().round(3).alias("teacher"))
               .sort("n", descending=True).head(15))
        with pl.Config(tbl_rows=15, fmt_str_lengths=70):
            print(top)

    arousal = pl.read_csv(SUBMISSIONS_DIR / f"{args.arousal_from}.csv").get_column(TARGETS[1]).to_numpy()
    variants = {"valence_procedural": dict(procedural=True, interjections=False),
                "valence_interjections": dict(procedural=False, interjections=True),
                "valence_formulas": dict(procedural=True, interjections=True)}
    for name, kw in variants.items():
        v = corr.apply(test, valence, **kw)
        print(f"{name}: corr with lexicon_teacher {np.corrcoef(v, valence)[0, 1]:.3f}, mean {v.mean():.4f}, "
              f"std {v.std():.4f}")
        data.write_submission(test.get_column(ID), np.column_stack([v, arousal]), SUBMISSIONS_DIR / f"{name}.csv")


if __name__ == "__main__":
    main()
