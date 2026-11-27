"""Assemble every speech (train, test, Italy) with its metadata, themes and an emotion estimate.

Emotion estimates come either from the lexical companion measures ("nrc", available before any model)
or from a trained model ("model": out-of-fold predictions on train, predictions on test and Italy).

Example:
    python analysis/build_corpus.py --emotion nrc
    python analysis/build_corpus.py --emotion model --model artifacts/v1.joblib --oof artifacts/v1_oof.npy
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hickathon import data, themes  # noqa: E402
from hickathon.config import DATA_DIR, ID, SOURCE, TEXT  # noqa: E402

KEEP = [ID, DATE := "date", SOURCE, "log_n_words", "exclamation_present", "question_present",
        "native_interruption_cue", "native_applause_cue", "native_laughter_cue", "nrc_V_mean", "nrc_A_mean"]


def load_all() -> pl.DataFrame:
    train = data.load("train").with_columns(pl.lit("train").alias("split"))
    test = data.load("test").with_columns(pl.lit("test").alias("split"))
    italy = data.load("italy").with_columns(
        pl.lit("italy").alias(SOURCE), pl.lit(None, dtype=pl.Int64).alias(ID), pl.lit("italy").alias("split"))
    cols = KEEP + [TEXT, "split"]
    return pl.concat([train.select(cols), test.select(cols), italy.select(cols)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--emotion", choices=["nrc", "model"], default="nrc")
    p.add_argument("--model", type=Path)
    p.add_argument("--oof", type=Path)
    p.add_argument("--output", type=Path, default=DATA_DIR / "corpus.parquet")
    args = p.parse_args()

    df = load_all()
    fr_en = themes.tag_themes(df.filter(pl.col("split") != "italy"))
    it = themes.tag_themes(df.filter(pl.col("split") == "italy"), language="it")
    df = themes.main_theme(pl.concat([fr_en, it]))
    df = data.add_calendar(df)

    if args.emotion == "nrc":
        df = df.with_columns(pl.col("nrc_V_mean").alias("valence"), pl.col("nrc_A_mean").alias("arousal"))
    else:
        from hickathon.models import EmotionModel

        model = EmotionModel.load(args.model)
        parts = []
        for split in ["train", "test", "italy"]:
            part = df.filter(pl.col("split") == split)
            if split == "train":
                pred = np.load(args.oof)
            else:
                raw = data.load(split)
                if split == "italy":
                    raw = raw.with_columns(pl.lit("italy").alias(SOURCE))
                pred = model.predict(raw)
            parts.append(part.with_columns(pl.Series("valence", pred[:, 0]), pl.Series("arousal", pred[:, 1])))
        df = pl.concat(parts)

    df.drop(TEXT).write_parquet(args.output)
    print(f"{df.height} speeches -> {args.output}")


if __name__ == "__main__":
    main()
