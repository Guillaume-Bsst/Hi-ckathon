# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
"""Tabular feature matrix: companion measures, calendar, parliament and themes."""

import numpy as np
import polars as pl

from .config import SOURCE, TEXT
from .data import add_calendar, feature_columns
from .themes import load_dictionary, tag_themes

SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]

# Signals that depend on how a parliament's reporters transcribe a sitting (punctuation, stage directions),
# rather than on what was said. Dropped in the "transcription-blind" ablation.
_TRANSCRIPTION_KEYS = ("question", "exclamation", "ellipsis", "period_density", "comma_density", "semicolon_density",
                       "colon_density", "dash_density", "quotation", "parenthesis", "repeated_punctuation",
                       "interruption", "applause", "laughter", "punctuation", "bracket", "quote_character",
                       "end_question", "end_exclamation")
TRANSCRIPTION_TEXT_PATTERN = r"[!?…;:«»\"()\[\]]|\.{2,}"


def transcription_columns(columns: list[str]) -> list[str]:
    """Columns whose value depends on transcription conventions (see _TRANSCRIPTION_KEYS)."""
    return [c for c in columns if any(k in c for k in _TRANSCRIPTION_KEYS)]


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


def tabular_columns(df: pl.DataFrame, transcription_blind: bool = False, lexicon_blind: bool = False,
                    hidden: tuple[str, ...] = ()) -> list[str]:
    """Columns fed to the models (companion measures + engineered ones).

    transcription_blind drops punctuation and stage-direction signals; lexicon_blind drops the NRC lexicon measures,
    which are the inputs of the weak-supervision teacher (see hickathon.weak); hidden drops any other column, e.g.
    the indicators of a latent-factor teacher."""
    from .weak import lexicon_columns

    engineered = ["year", "month", "year_frac", "is_french", "n_chars_raw", "n_exclamations", "n_questions"]
    engineered += [f"is_{s}" for s in SOURCES] + list(load_dictionary())
    base = [c for c in feature_columns(df) if c not in engineered]
    columns = base + engineered
    drop = set(hidden)
    if transcription_blind:
        drop |= set(transcription_columns(columns))
    if lexicon_blind:
        drop |= set(lexicon_columns(columns))
    return [c for c in columns if c not in drop]


def blind_text(texts: list[str]) -> list[str]:
    """Remove punctuation marks that transcription conventions add or omit (used by the ablation)."""
    import re

    pattern = re.compile(TRANSCRIPTION_TEXT_PATTERN)
    return [pattern.sub(" ", t) for t in texts]


def to_matrix(df: pl.DataFrame, columns: list[str]) -> np.ndarray:
    """Float32 matrix in a fixed column order (missing values as NaN)."""
    return df.select(pl.col(c).cast(pl.Float32) for c in columns).to_numpy()
