"""Label-free lexicon baselines, written as leaderboard submissions (no training needed).

- lexicon_raw: mean NRC valence and arousal of the speech, as given by the organisers;
- lexicon_teacher: the same with negated words partly reversed (hickathon.weak.LexiconTeacher);
- lexicon_shrunk: the teacher shrunk towards the corpus mean by empirical Bayes, i.e. the full method with a
  constant student, mapped back onto the teacher's scale. It shows what the student adds on top of shrinkage.

Example:
    python baselines.py
"""

import numpy as np

from hickathon import data
from hickathon.config import ID, SUBMISSIONS_DIR
from hickathon.weak import LexiconTeacher, fit_combiner, lexicon_hits


def main() -> None:
    train, test = data.load("train"), data.load("test")
    teacher = LexiconTeacher()
    y_train = teacher.scores(train)
    prior = np.broadcast_to(y_train.mean(0), y_train.shape)
    combiner = fit_combiner(y_train, prior, lexicon_hits(train))
    print(f"shrinkage towards the mean: k = {np.round(combiner.k, 1).tolist()}")

    raw = test.select("nrc_V_mean", "nrc_A_mean").to_numpy().astype(np.float32)
    taught = teacher.scores(test)
    shrunk = combiner.combine(taught, np.broadcast_to(y_train.mean(0), taught.shape), lexicon_hits(test))
    for name, pred in {"lexicon_raw": raw, "lexicon_teacher": taught, "lexicon_shrunk": shrunk}.items():
        print(f"{name}: mean {np.round(pred.mean(0), 4).tolist()}, std {np.round(pred.std(0), 4).tolist()}")
        data.write_submission(test.get_column(ID), pred, SUBMISSIONS_DIR / f"{name}.csv")


if __name__ == "__main__":
    main()
