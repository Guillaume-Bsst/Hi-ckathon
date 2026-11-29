# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
"""Label-free lexicon baselines, written as leaderboard submissions (no training needed).

- lexicon_raw: mean NRC valence and arousal of the speech, as given by the organisers;
- lexicon_teacher: the same with negated words partly reversed (hickathon.weak.LexiconTeacher);
- lexicon_shrunk: the teacher shrunk towards the corpus mean by empirical Bayes, i.e. the full method with a
  constant student, mapped back onto the teacher's scale. It shows what the student adds on top of shrinkage;
- affect_index: equal-weight average of signed affect indicators (lexicon, framing, thanks, confrontation,
  emphasis, exclamations...), on the teacher's scale (hickathon.weak.AffectIndex);
- latent_factor: the same indicators (+ punctuation for arousal) weighted by a sign-constrained one-factor model,
  length and parliament partialled out (hickathon.weak.LatentFactorTeacher).

Example:
    python baselines.py
"""

import numpy as np

from hickathon import data
from hickathon.config import ID, SUBMISSIONS_DIR
from hickathon.weak import (INDICATOR_SETS, AffectIndex, LatentFactorTeacher, LexiconTeacher, fit_combiner,
                            lexicon_hits)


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
    preds = {"lexicon_raw": raw, "lexicon_teacher": taught, "lexicon_shrunk": shrunk}
    for name, indicators in INDICATOR_SETS.items():
        preds[name] = AffectIndex(indicators=indicators).fit(train, y_train).scores(test)
        print(f"correlation of {name} with the teacher: "
              f"{[round(float(np.corrcoef(preds[name][:, j], taught[:, j])[0, 1]), 3) for j in range(2)]}")
    latent = LatentFactorTeacher().fit(train, y_train)
    preds["latent_factor"] = latent.scores(test)
    for j, target in enumerate(["valence", "arousal"]):
        print(f"latent factor, {target}:\n{latent.summary(j)}")
    print(f"correlation of latent_factor with affect_index: "
          f"{[round(float(np.corrcoef(preds['latent_factor'][:, j], preds['affect_index'][:, j])[0, 1]), 3) for j in range(2)]}")
    for name, pred in preds.items():
        print(f"{name}: mean {np.round(pred.mean(0), 4).tolist()}, std {np.round(pred.std(0), 4).tolist()}")
        data.write_submission(test.get_column(ID), pred, SUBMISSIONS_DIR / f"{name}.csv")


if __name__ == "__main__":
    main()
