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
from hickathon.config import ARTIFACTS_DIR, ID, SOURCE, SUBMISSIONS_DIR, TARGETS
from hickathon.frugality import EnergyMeter
from hickathon.metrics import format_report, report, report_by_group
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
    p.add_argument("--transcription-blind", action="store_true",
                   help="ablation: drop punctuation and stage-direction signals from features and text")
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
                         transcription_blind=args.transcription_blind, n_folds=args.folds)
    with EnergyMeter() as meter:
        oof = model.fit(train, y)
    by_source = report_by_group(y, oof, train.get_column(SOURCE).to_numpy())
    for src, scores in by_source.items():
        print(f"  {src:12s} {format_report(scores)}")
    print(f"cost of training: {meter.summary()}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(ARTIFACTS_DIR / f"{args.name}.joblib")
    np.save(ARTIFACTS_DIR / f"{args.name}_oof.npy", oof)
    for stage, pred in model.stage_oof.items():
        if pred is not None:
            np.save(ARTIFACTS_DIR / f"{args.name}_{stage}_oof.npy", pred)
    summary = {"cv": model.cv_scores, "cv_by_source": by_source, "training_cost": meter.summary(),
               "stages": {k: report(y, v) for k, v in model.stage_oof.items() if v is not None},
               "n_train": len(y), "args": {k: str(v) for k, v in vars(args).items()}}
    (ARTIFACTS_DIR / f"{args.name}_cv.json").write_text(json.dumps(summary, indent=2))

    if not args.no_submission:
        test = data.load("test")
        with EnergyMeter() as meter:
            pred = model.predict(test)
        print(f"cost of test inference ({len(test)} rows): {meter.summary()}")
        SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
        out = pl.DataFrame({ID: test.get_column(ID), TARGETS[0]: pred[:, 0], TARGETS[1]: pred[:, 1]})
        template = data.load("template")
        assert out.get_column(ID).to_list() == template.get_column(ID).to_list(), "ids differ from the template"
        out.write_csv(SUBMISSIONS_DIR / f"{args.name}.csv")
        print(f"submission: {SUBMISSIONS_DIR / f'{args.name}.csv'}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
