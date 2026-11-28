# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
"""Are the parliament gaps real, or produced by the measurement?

On the training speeches we have several estimates of each speech's emotion: the lexicon teacher (NRC words of
the English text, negation-corrected), our final model (out-of-fold), and the same model trained without any
punctuation or stage-direction signal ("transcription-blind"); true labels too when a label file was given.
If the adjusted gaps between parliaments agree across measures, and survive the blind model, they come neither
from one measurement choice nor from the way reporters transcribe a sitting.

Example:
    python analysis/robustness.py
"""

import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hickathon.analysis import adjusted_effects  # noqa: E402
from hickathon.config import DATA_DIR, ROOT  # noqa: E402

MEASURES = {"true": "{e}_true", "lexicon": "{e}_lexicon", "model": "{e}", "transcription_blind": "{e}_blind"}


def main() -> None:
    df = pl.read_parquet(DATA_DIR / "corpus.parquet").filter(pl.col("split") == "train").drop_nulls("year")
    df = df.with_columns((pl.col("year") // 5 * 5).cast(pl.String).alias("period"),
                         pl.col("log_n_words").round(0).cast(pl.String).alias("length_bin"))
    out = {}
    for e in ["valence", "arousal"]:
        rows = []
        for name, col in MEASURES.items():
            col = col.format(e=e)
            if col not in df.columns:
                continue
            eff = adjusted_effects(df, col, "source", ["main_theme", "period", "length_bin"], [], reference="uk_commons")
            rows += [{"measure": name, **r} for r in eff.to_dicts()]
        out[e] = rows
        print(e)
        print(pl.DataFrame(rows).select("measure", "source", "raw_effect", "adjusted_effect").pivot(
            on="measure", index="source", values="adjusted_effect"))
    (ROOT / "docs" / "data" / "robustness.json").write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
