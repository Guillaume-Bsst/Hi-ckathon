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


def load_targets(path: Path, ids: pl.Series) -> "np.ndarray":
    """Read a target file (id + the two targets) and align it on the given ids."""
    import numpy as np

    from .config import TARGETS

    y = pl.read_csv(path).select(ID, *TARGETS)
    aligned = pl.DataFrame({ID: ids}).join(y, on=ID, how="left", maintain_order="left")
    if aligned.select(pl.any_horizontal(pl.col(TARGETS).is_null()).any()).item():
        raise ValueError(f"{path}: some ids have no target")
    return aligned.select(TARGETS).to_numpy().astype(np.float32)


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


__all__ = ["load", "load_targets", "add_calendar", "feature_columns", "sources", "ID"]
