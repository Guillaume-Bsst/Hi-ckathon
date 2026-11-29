# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
"""Final submissions: average of the teacher and of its student, for each target.

The teacher and the student score about the same on the interim leaderboard (valence 0.32 / 0.32, arousal 0.50 /
0.50) but correlate only at about 0.89: they do not make the same errors, so their average does better (valence
0.33, arousal 0.52). The weights are fixed at 1/2 (not tuned on the leaderboard). The average is less spread than
each input, so it is put back on the teacher's mean and standard deviation in each parliament (CCC penalises a
wrong spread); no label is used.

Inputs (submissions/): the teacher files valence_formulas.csv (valence_variants.py) and latent_factor.csv
(baselines.py), the student files {valence,arousal}_passes_student_rescaled.csv (passes.py --submit-student).
Outputs: submissions/valence_teacher_student_mean.csv, submissions/arousal_teacher_student_mean.csv; each one carries
the blended column of its target, the other column being the best teacher of the other target.

Example:
    python blend.py
"""

import argparse

import numpy as np
import polars as pl

from hickathon import data
from hickathon.config import ID, SOURCE, SUBMISSIONS_DIR, TARGETS


def read(name: str, ids: np.ndarray, j: int) -> np.ndarray:
    df = pl.read_csv(SUBMISSIONS_DIR / f"{name}.csv")
    if not (df.get_column(ID).to_numpy() == ids).all():
        raise ValueError(f"{name}.csv is not in the order of the test file")
    return df.get_column(TARGETS[j]).to_numpy().astype(np.float64)


def blend(teacher: np.ndarray, student: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Mean of the two, rescaled to the teacher's mean and standard deviation within each group."""
    avg, out = (teacher + student) / 2.0, np.empty_like(teacher)
    for g in np.unique(groups):
        m = groups == g
        out[m] = (avg[m] - avg[m].mean()) / avg[m].std() * teacher[m].std() + teacher[m].mean()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--valence-teacher", default="valence_formulas")
    p.add_argument("--arousal-teacher", default="latent_factor")
    p.add_argument("--valence-student", default="valence_passes_student_rescaled")
    p.add_argument("--arousal-student", default="arousal_passes_student_rescaled")
    args = p.parse_args()

    test = data.load("test")
    ids, src = test.get_column(ID).to_numpy(), test.get_column(SOURCE).to_numpy()
    teachers = [read(args.valence_teacher, ids, 0), read(args.arousal_teacher, ids, 1)]
    students = [read(args.valence_student, ids, 0), read(args.arousal_student, ids, 1)]
    for j, name in enumerate(["valence", "arousal"]):
        out = [t.copy() for t in teachers]
        out[j] = blend(teachers[j], students[j], src)
        print(f"{name}: corr with teacher {np.corrcoef(out[j], teachers[j])[0, 1]:.3f}, "
              f"with student {np.corrcoef(out[j], students[j])[0, 1]:.3f}")
        data.write_submission(test.get_column(ID), np.column_stack(out),
                              SUBMISSIONS_DIR / f"{name}_teacher_student_mean.csv")


if __name__ == "__main__":
    main()
