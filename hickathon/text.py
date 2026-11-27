"""Text representations learned from scratch on the training speeches (no pre-trained model)."""

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer


class TextVectorizer:
    """Word (1-2 grams) and character (2-5 grams) TF-IDF, stacked into one sparse matrix."""

    def __init__(self, word_features: int = 300_000, char_features: int = 300_000, min_df: int = 3):
        self.word = TfidfVectorizer(
            ngram_range=(1, 2), max_features=word_features, min_df=min_df,
            sublinear_tf=True, lowercase=True, dtype=np.float32,
            token_pattern=r"(?u)\b\w+\b|[!?…]",
        )
        self.char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), max_features=char_features, min_df=min_df,
            sublinear_tf=True, lowercase=False, dtype=np.float32,
        )

    def fit(self, texts) -> "TextVectorizer":
        self.word.fit(texts)
        self.char.fit(texts)
        return self

    def transform(self, texts) -> sp.csr_matrix:
        return sp.hstack([self.word.transform(texts), self.char.transform(texts)], format="csr")

    def fit_transform(self, texts) -> sp.csr_matrix:
        return self.fit(texts).transform(texts)
