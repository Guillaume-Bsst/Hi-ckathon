# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
"""Alternate passes between a learnable teacher and a student, for one target.

Teachers (hickathon.weak): FormulaLexiconTeacher for valence (the lexicon teacher corrected on formulaic speeches,
0.32 on the interim leaderboard), LatentFactorTeacher for arousal (0.50).

Each pass:
1. teacher frozen: the student learns the teacher's scores, out of fold, without seeing any column the teacher uses
   (its indicators, the NRC lexicon measures, and for arousal the punctuation of the text);
2. student frozen: the teacher's weights are re-estimated on the student's out-of-fold predictions, with the fixed
   signs and an anchor towards the starting index (LatentFactorTeacher.refit).

After each pass the teacher alone is written as a submission (test scores, no student needed), the other target's
column being copied from --other-from. With --submit-student, the last student also predicts the test set.

Drift alarms printed at each pass: correlation of the teacher with the starting index, with French-speaking
parliaments and with speech length, and agreement of student and teacher by parliament.

Examples:
    python passes.py --target arousal --passes 2 --n-rows 150000 --name arousal_passes
    python passes.py --target arousal --passes 1 --first-pass 3 --n-rows 0 --neural --submit-student \
        --resume artifacts/arousal_passes_pass2_teacher.joblib --name arousal_passes
"""

import argparse
import json
import time

import joblib
import numpy as np
import polars as pl

from hickathon import data
from hickathon.config import ARTIFACTS_DIR, ID, SOURCE, SUBMISSIONS_DIR, TARGETS
from hickathon.metrics import ccc
from hickathon.models import EmotionModel
from hickathon.weak import FormulaLexiconTeacher, LatentFactorTeacher, LexiconLinearTeacher, LexiconTeacher

# Companion measures so close to a latent valence indicator that the student would copy the teacher through them.
NEAR_DUPLICATES = ("negation_word_fraction", "native_negations_density", "en_negation_first_third",
                   "en_negation_last_third")
TEACHERS = {"latent": LatentFactorTeacher, "lexicon": LexiconLinearTeacher, "formulas": FormulaLexiconTeacher}
DEFAULT_TEACHER = {"valence": "formulas", "arousal": "latent"}  # the best of each on the interim leaderboard


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", choices=["valence", "arousal"], default="arousal")
    p.add_argument("--teacher", choices=list(TEACHERS), default=None,
                   help="learnable teacher (default: formulas for valence, latent for arousal)")
    p.add_argument("--resume", default=None, help="start from a teacher saved by an earlier run (artifacts/*.joblib)")
    p.add_argument("--first-pass", type=int, default=1, help="number of the first pass (file names)")
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--n-rows", type=int, default=150_000, help="random sample of training speeches (0: all)")
    p.add_argument("--anchor", type=float, default=1.0, help="weight of the pull towards the starting index")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--neural", action="store_true", help="add the transformer stage to the student (GPU)")
    p.add_argument("--neural-epochs", type=int, default=4)
    p.add_argument("--other-from", default=None,
                   help="submission whose other-target column is copied into the files written here (default: the "
                        "best one of the other target, latent_factor for arousal, lexicon_teacher for valence)")
    p.add_argument("--submit-student", action="store_true", help="the last student also predicts the test set")
    p.add_argument("--name", default="passes")
    return p.parse_args()


def write(test: pl.DataFrame, other: np.ndarray, j: int, pred: np.ndarray, name: str) -> None:
    out = other.copy()
    out[:, j] = pred
    data.write_submission(test.get_column(ID), out, SUBMISSIONS_DIR / f"{name}.csv")


def main() -> None:
    args = parse_args()
    j = TARGETS.index(f"{args.target}_chunks_weighted_mean")
    t0 = time.time()
    full = data.load("train")
    test = data.load("test")
    other_from = args.other_from or ("latent_factor" if j == 0 else "lexicon_teacher")
    other = pl.read_csv(SUBMISSIONS_DIR / f"{other_from}.csv").select(TARGETS).to_numpy().astype(np.float32)

    kind = args.teacher or DEFAULT_TEACHER[args.target]
    if args.resume:  # keeps the starting weights, so the anchor still pulls towards the original index
        teacher = joblib.load(args.resume)
    else:  # weights and scale on all speeches
        teacher = TEACHERS[kind]().fit(full, LexiconTeacher().scores(full))
    train = full.sample(args.n_rows, seed=0) if args.n_rows else full
    del full
    hidden = tuple(teacher.input_columns(j))
    if j == 0 and not isinstance(teacher, LexiconLinearTeacher):
        hidden += NEAR_DUPLICATES
    sources = train.get_column(SOURCE).to_numpy()
    french = np.isin(sources, ["assemblee", "senat"]).astype(np.float64)
    length = train.get_column("log_n_words").to_numpy().astype(np.float64)
    start = teacher.scores(train)[:, j]
    corr = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 3)  # noqa: E731
    log = []
    print(f"target {args.target}, teacher {type(teacher).__name__}, {len(train)} speeches, {len(hidden)} columns hidden from the student\n"
          f"start: teacher vs french {corr(start, french)}, vs log_n_words {corr(start, length)}", flush=True)

    for k in range(args.first_pass, args.first_pass + args.passes):
        y = LexiconTeacher().scores(train)  # the other column only keeps EmotionModel's two-target shape
        y[:, j] = teacher.scores(train)[:, j]
        student = EmotionModel(use_neural=args.neural, neural_epochs=args.neural_epochs, lexicon_blind=True,
                               transcription_blind=(j == 1), hidden_columns=hidden, n_folds=args.folds)
        oof = student.fit(train, y)[:, j]
        agreement = {s: round(ccc(y[sources == s, j], oof[sources == s]), 3) for s in np.unique(sources)}
        print(f"pass {k}: student vs teacher CCC {ccc(y[:, j], oof):.3f}, by parliament {agreement}", flush=True)

        stats = teacher.refit(train, oof, j, anchor=args.anchor)
        new = teacher.scores(train)[:, j]
        stats.update({"pass": k, "student_ccc": ccc(y[:, j], oof), "student_ccc_by_source": agreement,
                      "teacher_vs_french": corr(new, french), "teacher_vs_log_n_words": corr(new, length),
                      "weights": dict(teacher.summary(j).select("indicator", "weight_share").iter_rows())})
        log.append(stats)
        with pl.Config(tbl_rows=40):
            print(teacher.summary(j).select("indicator", "sign", "start_share", "weight_share"))
        print(f"pass {k}: teacher vs start {stats['corr_with_start']:.3f}, vs previous {stats['corr_with_previous']:.3f}, "
              f"vs student {stats['corr_with_student']:.3f} | drift: french {stats['teacher_vs_french']} "
              f"(start {corr(start, french)}), log_n_words {stats['teacher_vs_log_n_words']} "
              f"(start {corr(start, length)}) | {time.time() - t0:.0f}s", flush=True)

        write(test, other, j, teacher.scores(test)[:, j], f"{args.name}_pass{k}_teacher")
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(teacher, ARTIFACTS_DIR / f"{args.name}_pass{k}_teacher.joblib")
        (ARTIFACTS_DIR / f"{args.name}_log.json").write_text(json.dumps(log, indent=2))

    if args.submit_student:
        pred = student.predict(test)[:, j]
        write(test, other, j, pred, f"{args.name}_student")
        # same, put back on the teacher's mean and spread in each parliament (the student is smoother than its teacher)
        ref, src, rescaled = teacher.scores(test)[:, j], test.get_column(SOURCE).to_numpy(), pred.copy()
        for s in np.unique(src):
            m = src == s
            rescaled[m] = (pred[m] - pred[m].mean()) / pred[m].std() * ref[m].std() + ref[m].mean()
            print(f"student on test, {s}: std {pred[m].std():.4f} vs teacher {ref[m].std():.4f}")
        write(test, other, j, rescaled, f"{args.name}_student_rescaled")
        student.save(ARTIFACTS_DIR / f"{args.name}_student.joblib")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
