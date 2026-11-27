"""Tabular feature matrix: companion measures, calendar, parliament and themes."""

import numpy as np
import polars as pl

from .config import SOURCE, TEXT
from .data import add_calendar, feature_columns
from .themes import load_dictionary, tag_themes

SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]


def add_engineered(df: pl.DataFrame) -> pl.DataFrame:
    """Calendar, one-hot parliament, theme hit counts and a few raw length signals."""
    df = add_calendar(df)
    df = tag_themes(df) if SOURCE in df.columns else tag_themes(df, language="it")
    src = pl.col(SOURCE) if SOURCE in df.columns else pl.lit("italy")
    return df.with_columns(
        *[(src == s).cast(pl.Int8).alias(f"is_{s}") for s in SOURCES],
        src.is_in(["assemblee", "senat"]).cast(pl.Int8).alias("is_french"),
        pl.col(TEXT).str.len_chars().alias("n_chars_raw"),
        pl.col(TEXT).str.count_matches(r"!").alias("n_exclamations"),
        pl.col(TEXT).str.count_matches(r"\?").alias("n_questions"),
    )


def tabular_columns(df: pl.DataFrame) -> list[str]:
    """Columns fed to the gradient-boosting stage (companion measures + engineered ones)."""
    engineered = ["year", "month", "year_frac", "is_french", "n_chars_raw", "n_exclamations", "n_questions"]
    engineered += [f"is_{s}" for s in SOURCES] + list(load_dictionary())
    base = [c for c in feature_columns(df) if c not in engineered]
    return base + engineered


def to_matrix(df: pl.DataFrame, columns: list[str]) -> np.ndarray:
    """Float32 matrix in a fixed column order (missing values as NaN)."""
    return df.select(pl.col(c).cast(pl.Float32) for c in columns).to_numpy()
