"""Evaluation metrics, reported per target and averaged."""

import numpy as np

from .config import TARGETS


def report(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, R2 and Pearson r for each target, plus the mean RMSE over targets."""
    out = {}
    for j, name in enumerate(TARGETS):
        t, p = y_true[:, j], y_pred[:, j]
        err = p - t
        short = name.split("_")[0]
        out[f"{short}_rmse"] = float(np.sqrt(np.mean(err**2)))
        out[f"{short}_mae"] = float(np.mean(np.abs(err)))
        out[f"{short}_r2"] = float(1 - np.sum(err**2) / np.sum((t - t.mean()) ** 2))
        out[f"{short}_pearson"] = float(np.corrcoef(t, p)[0, 1])
    out["mean_rmse"] = float(np.mean([out[f"{n.split('_')[0]}_rmse"] for n in TARGETS]))
    return out


def format_report(scores: dict[str, float]) -> str:
    return "  ".join(f"{k}={v:.4f}" for k, v in scores.items())
