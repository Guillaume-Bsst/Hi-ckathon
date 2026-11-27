"""Two-stage model: TF-IDF ridge on the text, then gradient boosting on companion measures + ridge outputs."""

import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from .config import TARGETS, TEXT
from .features import add_engineered, blind_text, tabular_columns, to_matrix
from .metrics import format_report, report
from .neural import NeuralStage
from .text import TextVectorizer

TEXT_PRED_COLS = [f"ridge_{t.split('_')[0]}" for t in TARGETS]


def make_folds(n: int, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shuffled K-fold: the test set is a random split of the same periods and parliaments."""
    return list(KFold(n_folds, shuffle=True, random_state=seed).split(np.arange(n)))


class TextStage:
    """One ridge regression per target on word + character TF-IDF."""

    def __init__(self, alpha: float = 2.0, **vectorizer_kwargs):
        self.alpha = alpha
        self.vectorizer = TextVectorizer(**vectorizer_kwargs)
        self.ridge: Ridge | None = None

    def _ridge(self) -> Ridge:
        return Ridge(alpha=self.alpha, solver="sparse_cg", max_iter=300, tol=1e-4)

    def fit_oof(self, texts: list[str], y: np.ndarray, folds) -> np.ndarray:
        """Fit the vectorizer, return out-of-fold predictions, then refit the ridge on all rows."""
        X = self.vectorizer.fit_transform(texts)
        oof = np.zeros_like(y, dtype=np.float32)
        for k, (tr, va) in enumerate(folds):
            oof[va] = self._ridge().fit(X[tr], y[tr]).predict(X[va])
            print(f"  text fold {k}: {format_report(report(y[va], oof[va]))}", flush=True)
        self.ridge = self._ridge().fit(X, y)
        return oof

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.ridge.predict(self.vectorizer.transform(texts)).astype(np.float32)


@dataclass
class BoostParams:
    n_estimators: int = 4000
    learning_rate: float = 0.05
    max_depth: int = 8
    min_child_weight: float = 20.0
    subsample: float = 0.8
    colsample_bytree: float = 0.6
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 100

    def regressor(self, n_estimators: int | None = None, early_stopping: bool = True) -> xgb.XGBRegressor:
        return xgb.XGBRegressor(
            n_estimators=n_estimators or self.n_estimators, learning_rate=self.learning_rate,
            max_depth=self.max_depth, min_child_weight=self.min_child_weight, subsample=self.subsample,
            colsample_bytree=self.colsample_bytree, reg_lambda=self.reg_lambda, tree_method="hist",
            device="cuda", early_stopping_rounds=self.early_stopping_rounds if early_stopping else None,
            eval_metric="rmse",
        )


@dataclass
class EmotionModel:
    """Full pipeline from a raw dataframe to (valence, arousal) predictions."""

    use_text: bool = True
    use_neural: bool = False
    transcription_blind: bool = False
    neural_epochs: int = 4
    n_folds: int = 5
    seed: int = 2026
    boost: BoostParams = field(default_factory=BoostParams)
    text_stage: TextStage | None = None
    neural_stage: NeuralStage | None = None
    boosters: list = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    cv_scores: dict = field(default_factory=dict)
    stage_oof: dict = field(default_factory=dict, repr=False)

    def _texts(self, df: pl.DataFrame) -> list[str]:
        texts = df.get_column(TEXT).to_list()
        return blind_text(texts) if self.transcription_blind else texts

    def _design(self, X: np.ndarray, *stage_preds: np.ndarray | None) -> np.ndarray:
        return np.hstack([X] + [p for p in stage_preds if p is not None])

    def fit(self, df: pl.DataFrame, y: np.ndarray) -> np.ndarray:
        """Cross-validate the whole stack, then refit it on all rows. Returns out-of-fold predictions."""
        t0 = time.time()
        df = add_engineered(df)
        self.columns = tabular_columns(df, self.transcription_blind)
        folds = make_folds(len(df), self.n_folds, self.seed)
        texts = self._texts(df)
        text_oof = None
        if self.use_text:
            self.text_stage = TextStage()
            text_oof = self.text_stage.fit_oof(texts, y, folds)
            print(f"text stage done ({time.time() - t0:.0f}s): {format_report(report(y, text_oof))}", flush=True)
        X_tab = to_matrix(df, self.columns)
        neural_oof = None
        if self.use_neural:
            self.neural_stage = NeuralStage(epochs=self.neural_epochs, seed=self.seed)
            neural_oof = self.neural_stage.fit_oof(texts, X_tab, y, folds)
            print(f"neural stage done ({time.time() - t0:.0f}s): {format_report(report(y, neural_oof))}", flush=True)
        self.stage_oof = {"text": text_oof, "neural": neural_oof}
        X = self._design(X_tab, text_oof, neural_oof)
        oof = np.zeros_like(y, dtype=np.float32)
        best_rounds = np.zeros((self.n_folds, len(TARGETS)), dtype=int)
        for k, (tr, va) in enumerate(folds):
            for j in range(len(TARGETS)):
                model = self.boost.regressor().fit(X[tr], y[tr, j], eval_set=[(X[va], y[va, j])], verbose=False)
                model.set_params(device="cpu")
                oof[va, j] = model.predict(X[va])
                best_rounds[k, j] = model.best_iteration + 1
            print(f"  boost fold {k}: {format_report(report(y[va], oof[va]))}", flush=True)
        self.cv_scores = report(y, oof)
        print(f"CV ({time.time() - t0:.0f}s): {format_report(self.cv_scores)}", flush=True)
        rounds = (best_rounds.mean(axis=0) * 1.1).astype(int)
        self.boosters = [
            self.boost.regressor(n_estimators=int(rounds[j]), early_stopping=False).fit(X, y[:, j], verbose=False)
            for j in range(len(TARGETS))
        ]
        return oof

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        df = add_engineered(df)
        texts = self._texts(df)
        X_tab = to_matrix(df, self.columns)
        text_preds = self.text_stage.predict(texts) if self.use_text else None
        neural_preds = self.neural_stage.predict(texts, X_tab) if self.use_neural else None
        X = self._design(X_tab, text_preds, neural_preds)
        for b in self.boosters:
            b.set_params(device="cpu")
        return np.column_stack([b.predict(X) for b in self.boosters]).astype(np.float32)

    def save(self, path) -> None:
        oof, self.stage_oof = self.stage_oof, {}
        joblib.dump(self, path, compress=3)
        self.stage_oof = oof

    @staticmethod
    def load(path) -> "EmotionModel":
        return joblib.load(path)
