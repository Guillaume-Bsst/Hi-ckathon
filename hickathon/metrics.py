# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
"""Evaluation metrics, reported per target and averaged. The leaderboard uses Lin's concordance correlation."""

import numpy as np

from .config import TARGETS


def ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Lin's concordance correlation coefficient: 2 cov / (var_t + var_p + (mean_t - mean_p)^2).

    Unlike Pearson's r, it also penalises a shift in mean and a mismatch in spread: shrinking every prediction
    towards the mean lowers it even when the ranking is perfect."""
    t, p = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    cov = np.mean((t - t.mean()) * (p - p.mean()))
    return float(2 * cov / (t.var() + p.var() + (t.mean() - p.mean()) ** 2))


def report(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, R2, Pearson r and CCC for each target, plus the mean RMSE and mean CCC over targets."""
    out = {}
    for j, name in enumerate(TARGETS):
        t, p = y_true[:, j], y_pred[:, j]
        err = p - t
        short = name.split("_")[0]
        out[f"{short}_rmse"] = float(np.sqrt(np.mean(err**2)))
        out[f"{short}_mae"] = float(np.mean(np.abs(err)))
        out[f"{short}_r2"] = float(1 - np.sum(err**2) / np.sum((t - t.mean()) ** 2))
        out[f"{short}_pearson"] = float(np.corrcoef(t, p)[0, 1])
        out[f"{short}_ccc"] = ccc(t, p)
    out["mean_rmse"] = float(np.mean([out[f"{n.split('_')[0]}_rmse"] for n in TARGETS]))
    out["mean_ccc"] = float(np.mean([out[f"{n.split('_')[0]}_ccc"] for n in TARGETS]))
    return out


def format_report(scores: dict[str, float]) -> str:
    return "  ".join(f"{k}={v:.4f}" for k, v in scores.items())


def report_by_group(y_true: np.ndarray, y_pred: np.ndarray, groups) -> dict[str, dict[str, float]]:
    """Same report computed separately for each group (e.g. each parliament): an error-parity check."""
    groups = np.asarray(groups)
    return {str(g): report(y_true[groups == g], y_pred[groups == g]) for g in np.unique(groups)}
