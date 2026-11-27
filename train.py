"""Train the emotion model with K-fold cross-validation and write a leaderboard submission.

Example:
    python train.py --targets data/y_train_final.csv --name v1
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from hickathon import data
from hickathon.config import ARTIFACTS_DIR, ID, SUBMISSIONS_DIR, TARGETS
from hickathon.models import EmotionModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--targets", type=Path, required=True, help="CSV with id + the two targets for the train set")
    p.add_argument("--name", default="model", help="name of the run (artifact and submission file names)")
    p.add_argument("--n-rows", type=int, default=None, help="train on the first rows only (quick checks)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--no-text", action="store_true", help="skip the TF-IDF ridge stage")
    p.add_argument("--neural", action="store_true", help="add the from-scratch transformer stage (GPU)")
    p.add_argument("--neural-epochs", type=int, default=4)
    p.add_argument("--no-submission", action="store_true", help="do not predict the test set")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    train = data.load("train")
    if args.n_rows:
        train = train.sample(args.n_rows, seed=0)
    y = data.load_targets(args.targets, train.get_column(ID))
    print(f"train: {train.shape}, targets: {y.shape}", flush=True)

    model = EmotionModel(use_text=not args.no_text, use_neural=args.neural, neural_epochs=args.neural_epochs,
                         n_folds=args.folds)
    oof = model.fit(train, y)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(ARTIFACTS_DIR / f"{args.name}.joblib")
    np.save(ARTIFACTS_DIR / f"{args.name}_oof.npy", oof)
    for stage, pred in model.stage_oof.items():
        if pred is not None:
            np.save(ARTIFACTS_DIR / f"{args.name}_{stage}_oof.npy", pred)
    (ARTIFACTS_DIR / f"{args.name}_cv.json").write_text(json.dumps(model.cv_scores, indent=2))

    if not args.no_submission:
        test = data.load("test")
        pred = model.predict(test)
        SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
        out = pl.DataFrame({ID: test.get_column(ID), TARGETS[0]: pred[:, 0], TARGETS[1]: pred[:, 1]})
        template = data.load("template")
        assert out.get_column(ID).to_list() == template.get_column(ID).to_list(), "ids differ from the template"
        out.write_csv(SUBMISSIONS_DIR / f"{args.name}.csv")
        print(f"submission: {SUBMISSIONS_DIR / f'{args.name}.csv'}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
