"""Loading of the contest CSV files, cached as parquet for speed."""

from pathlib import Path

import polars as pl

from .config import DATA_DIR, DATE, ID, META_COLS, RAW_FILES, SOURCE


def _cached(csv_path: Path) -> pl.DataFrame:
    """Read a CSV once, then reuse a parquet copy stored next to it."""
    parquet_path = csv_path.with_suffix(".parquet")
    if parquet_path.exists() and parquet_path.stat().st_mtime >= csv_path.stat().st_mtime:
        return pl.read_parquet(parquet_path)
    df = pl.read_csv(csv_path, infer_schema_length=20000)
    df.write_parquet(parquet_path)
    return df


def load(split: str, n_rows: int | None = None, data_dir: Path = DATA_DIR) -> pl.DataFrame:
    """Load one split ("train", "test", "italy", "template"); optionally keep the first n_rows."""
    df = _cached(Path(data_dir) / RAW_FILES[split])
    if n_rows is not None:
        df = df.head(n_rows)
    return df


def add_calendar(df: pl.DataFrame) -> pl.DataFrame:
    """Parse the speech date and add year, month and a fractional year."""
    d = pl.col(DATE).str.to_date(strict=False)
    return df.with_columns(
        d.dt.year().alias("year"),
        d.dt.month().alias("month"),
        (d.dt.year() + (d.dt.ordinal_day() - 1) / 365.25).alias("year_frac"),
    )


def feature_columns(df: pl.DataFrame) -> list[str]:
    """Numeric companion measures provided with each speech (everything but id, text, date, source)."""
    return [c for c in df.columns if c not in META_COLS and df.schema[c].is_numeric()]


def sources(df: pl.DataFrame) -> list[str]:
    """Distinct parliaments present in a split."""
    return sorted(df.get_column(SOURCE).unique().to_list())


__all__ = ["load", "add_calendar", "feature_columns", "sources", "ID"]
