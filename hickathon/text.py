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


class GpuRidge:
    """Ridge regression (with intercept) on a sparse matrix, solved by conjugate gradient on the GPU.

    Same objective as sklearn's Ridge: ||y - Xw - b||^2 + alpha ||w||^2. Columns are centred implicitly, so the
    sparse matrix is never densified. A 0/1 row mask selects the training rows of a fold, which lets every fold
    reuse the single copy of X held on the GPU.
    """

    def __init__(self, X: sp.csr_matrix, device: str = "cuda"):
        import warnings

        import torch

        warnings.filterwarnings("ignore", message="Sparse (CSR tensor support|invariant checks)")

        self.torch, self.device = torch, device
        X = X.astype(np.float32).tocsr()
        Xt = X.T.tocsr()
        self.n, self.p = X.shape
        self.X = self._to_gpu(X)
        self.Xt = self._to_gpu(Xt)

    def _to_gpu(self, M: sp.csr_matrix):
        t = self.torch
        return t.sparse_csr_tensor(t.from_numpy(M.indptr.astype(np.int64)), t.from_numpy(M.indices.astype(np.int64)),
                                   t.from_numpy(M.data), size=M.shape).to(self.device)

    def fit(self, y: np.ndarray, rows: np.ndarray | None = None, alpha: float = 2.0, tol: float = 1e-4,
            max_iter: int = 500) -> tuple[np.ndarray, np.ndarray]:
        """Return (coef of shape (p, k), intercept of shape (k,)) fitted on the selected rows."""
        t = self.torch
        mask = t.zeros(self.n, 1, device=self.device)
        mask[t.as_tensor(rows if rows is not None else np.arange(self.n), device=self.device)] = 1.0
        n_rows = mask.sum()
        Y = t.as_tensor(y, dtype=t.float32, device=self.device)
        y_mean = (Y * mask).sum(0) / n_rows
        mu = (self.Xt @ mask) / n_rows  # (p, 1) column means over the selected rows

        def xc(v):  # centred X times v, zeroed outside the selected rows
            return (self.X @ v - mu.T @ v) * mask

        def xct(u):  # centred X transposed times u
            return self.Xt @ u - mu * u.sum(0, keepdim=True)

        b = xct((Y - y_mean) * mask)
        w = t.zeros_like(b)
        r = b.clone()
        p_dir = r.clone()
        rs = (r * r).sum(0)
        b_norm = b.norm(dim=0)
        for _ in range(max_iter):
            Ap = xct(xc(p_dir)) + alpha * p_dir
            step = rs / (p_dir * Ap).sum(0)
            w += step * p_dir
            r -= step * Ap
            rs_new = (r * r).sum(0)
            if bool((rs_new.sqrt() <= tol * b_norm).all()):
                break
            p_dir = r + (rs_new / rs) * p_dir
            rs = rs_new
        intercept = y_mean - (mu.T @ w).squeeze(0)
        return w.cpu().numpy(), intercept.cpu().numpy()

    def predict_rows(self, coef: np.ndarray, intercept: np.ndarray, rows: np.ndarray) -> np.ndarray:
        t = self.torch
        pred = self.X @ t.as_tensor(coef, device=self.device) + t.as_tensor(intercept, device=self.device)
        return pred[t.as_tensor(rows, device=self.device)].cpu().numpy()

    def free(self) -> None:
        del self.X, self.Xt
        self.torch.cuda.empty_cache()
