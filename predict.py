# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
"""Run a trained model on new speeches (preprocessing + inference), e.g. the 10,000-row live check.

Example:
    python predict.py --model artifacts/final.joblib --input data/x_test_final.csv --n-rows 10000
"""

import argparse
import time
from pathlib import Path

import joblib
import polars as pl

from hickathon.config import ID, TARGETS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True, help="CSV with the same columns as x_test_final.csv")
    p.add_argument("--n-rows", type=int, default=None)
    p.add_argument("--output", type=Path, default=Path("predictions.csv"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    df = pl.read_csv(args.input, n_rows=args.n_rows, infer_schema_length=20000)
    model = joblib.load(args.model)  # WeakEmotionModel, or EmotionModel when trained on labels
    t1 = time.time()
    pred = model.predict(df)
    out = pl.DataFrame({ID: df.get_column(ID), TARGETS[0]: pred[:, 0], TARGETS[1]: pred[:, 1]})
    out.write_csv(args.output)
    print(f"{len(df)} rows -> {args.output} | load {t1 - t0:.1f}s, preprocessing + inference {time.time() - t1:.1f}s")
    print(out.head())


if __name__ == "__main__":
    main()
