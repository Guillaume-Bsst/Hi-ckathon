# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
"""Weak supervision: the organisers give no training labels, so reference scores are built from the NRC lexicon.

Three pieces:
- LexiconTeacher: mean NRC valence and arousal of the speech (computed by the organisers on the English text),
  with the valence of negated words partly reversed.
- a student model (hickathon.models.EmotionModel with lexicon_blind=True) trained to reproduce the teacher from the
  source-language text and the other companion measures, without seeing any lexicon feature;
- ShrinkageCombiner: an empirical-Bayes average of teacher and student. The teacher is a mean over the n lexicon words
  of the speech, so its noise variance falls like 1/n; the weight given to it is n / (n + k), with k estimated from
  how the teacher-student disagreement shrinks with n. No label is needed at any step.
"""

from dataclasses import dataclass, field

import numpy as np
import polars as pl

LEXICON_PREFIXES = ("nrc_", "ctx_")


def lexicon_columns(columns: list[str]) -> list[str]:
    """Companion measures computed from the NRC lexicon, i.e. the teacher's own inputs."""
    return [c for c in columns if c.startswith(LEXICON_PREFIXES)]


def lexicon_hits(df: pl.DataFrame) -> np.ndarray:
    """Number of words of the speech found in the NRC lexicon."""
    return np.expm1(df.get_column("nrc_hit_count_log").to_numpy().astype(np.float64)).round()


@dataclass
class LexiconTeacher:
    """Mean lexicon valence and arousal, with the valence of negated words partly reversed.

    negation_weight is the share of the distance to neutral that a negation reverses: 1 turns "not good" into the
    mirror of "good", 0 ignores negation. Half is a common middle ground: "not good" is negative, but milder than "bad".
    """

    negation_weight: float = 0.5

    def scores(self, df: pl.DataFrame) -> np.ndarray:
        get = lambda c: df.get_column(c).to_numpy().astype(np.float64)  # noqa: E731
        valence, arousal = get("nrc_V_mean"), get("nrc_A_mean")
        share = get("ctx_negation_scope_hit_fraction")
        negated = get("ctx_negation_scope_valence_mean")
        valence = valence + self.negation_weight * share * (1.0 - 2.0 * negated)
        return np.column_stack([valence, arousal]).astype(np.float32)


@dataclass
class ShrinkageCombiner:
    """prediction = student + n / (n + k) * (teacher - student), one k per target.

    Model: teacher = truth + lexicon noise of variance s2 / n, student = truth + error of variance t2. Then
    E[(teacher - student)^2 | n] = t2 + s2 / n, a straight line in 1/n, and the precision-weighted average gives the
    teacher the weight n / (n + s2 / t2). The line is fitted on the mean squared gap within groups of speeches with
    similar n, weighted by the inverse variance of each group mean (2 m^2 / count for Gaussian gaps): an unweighted
    fit on single speeches is dominated by the very noisy one- and two-word speeches.

    The leaderboard scores with Lin's concordance correlation, which penalises a mismatch in mean and spread, and
    averaging two noisy estimates narrows their spread. Once fitted, fit_scale maps the combined scores back, by one
    affine map per target, onto the mean and spread of the teacher on the training speeches: the lexicon's own scale,
    the only one observed without labels. The map does not change the order of the speeches.
    """

    k: np.ndarray = field(default_factory=lambda: np.ones(2))
    noise: dict = field(default_factory=dict)
    scale_from: np.ndarray | None = None  # (2, n_targets): mean and std of the combined training scores
    scale_to: np.ndarray | None = None  # (2, n_targets): mean and std of the teacher on the training speeches

    @staticmethod
    def _variance_line(gap2: np.ndarray, inv_n: np.ndarray, n_groups: int = 40) -> tuple[float, float]:
        edges = np.unique(np.quantile(inv_n, np.linspace(0.0, 1.0, n_groups + 1)))
        group = np.clip(np.searchsorted(edges, inv_n, side="right") - 1, 0, len(edges) - 2)
        count = np.bincount(group).astype(np.float64)
        used = count > 0
        mean_gap2 = np.bincount(group, gap2)[used] / count[used]
        mean_inv_n = np.bincount(group, inv_n)[used] / count[used]
        sqrt_w = np.sqrt(count[used]) / mean_gap2
        design = np.column_stack([np.ones_like(mean_inv_n), mean_inv_n]) * sqrt_w[:, None]
        (t2, s2), *_ = np.linalg.lstsq(design, mean_gap2 * sqrt_w, rcond=None)
        return float(t2), float(s2)

    def fit(self, teacher: np.ndarray, student: np.ndarray, hits: np.ndarray) -> "ShrinkageCombiner":
        keep = hits >= 1
        k = []
        for j in range(teacher.shape[1]):
            gap2 = (teacher[keep, j] - student[keep, j]).astype(np.float64) ** 2
            t2, s2 = self._variance_line(gap2, 1.0 / hits[keep])
            t2, s2 = max(t2, 1e-8), max(s2, 0.0)
            self.noise[j] = {"student_var": t2, "lexicon_var_per_word": s2}
            k.append(s2 / t2)
        self.k = np.array(k)
        return self

    def weights(self, hits: np.ndarray) -> np.ndarray:
        """Weight of the teacher for each speech and target (0 when no word of the speech is in the lexicon)."""
        n = np.maximum(hits, 0.0)[:, None]
        return n / (n + self.k[None, :])

    def blend(self, teacher: np.ndarray, student: np.ndarray, hits: np.ndarray) -> np.ndarray:
        """Precision-weighted average of teacher and student, before any rescaling."""
        w = self.weights(hits)
        return (student + w * (teacher - student)).astype(np.float32)

    def fit_scale(self, teacher: np.ndarray, blended: np.ndarray) -> "ShrinkageCombiner":
        self.scale_from = np.stack([blended.mean(0), blended.std(0)]).astype(np.float64)
        self.scale_to = np.stack([teacher.mean(0), teacher.std(0)]).astype(np.float64)
        return self

    def combine(self, teacher: np.ndarray, student: np.ndarray, hits: np.ndarray) -> np.ndarray:
        out = self.blend(teacher, student, hits)
        if self.scale_from is not None:
            (m_from, s_from), (m_to, s_to) = self.scale_from, self.scale_to
            out = (out - m_from) / s_from * s_to + m_to
        return out.astype(np.float32)


def fit_combiner(teacher: np.ndarray, student: np.ndarray, hits: np.ndarray) -> ShrinkageCombiner:
    """Estimate k from the teacher-student gaps, then the map back onto the teacher's scale (training speeches)."""
    combiner = ShrinkageCombiner().fit(teacher, student, hits)
    return combiner.fit_scale(teacher, combiner.blend(teacher, student, hits))


@dataclass
class WeakEmotionModel:
    """Teacher + student + combiner, applied to raw speeches (same interface as EmotionModel.predict)."""

    teacher: LexiconTeacher
    student: object
    combiner: ShrinkageCombiner

    def predict_parts(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        teacher = self.teacher.scores(df)
        student = self.student.predict(df)
        hits = lexicon_hits(df)
        return {"teacher": teacher, "student": student,
                "combined": self.combiner.combine(teacher, student, hits)}

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        return self.predict_parts(df)["combined"]


# Signed indicators of each emotion among the organisers' companion measures: +1 when the measure should rise with the
# emotion, -1 when it should fall. Signs are fixed in advance from the meaning of each measure, never from data.
VALENCE_INDICATORS = {
    "nrc_V_mean": 1, "nrc_V_fraction_above_060": 1, "nrc_V_fraction_below_040": -1,
    "ctx_extreme_positive_fraction": 1, "ctx_extreme_negative_fraction": -1, "ctx_negative_high_arousal_fraction": -1,
    "en_positive_frame_density": 1, "en_negative_frame_density": -1, "en_negative_positive_frame_ratio": -1,
    "en_thanks_density": 1, "en_cooperation_density": 1, "en_confrontation_density": -1, "en_negation_density": -1,
    "en_polite_address_density": 1, "native_positive_frame_density": 1, "native_negative_frame_density": -1,
}
AROUSAL_INDICATORS = {
    "nrc_A_mean": 1, "nrc_A_fraction_above_060": 1, "nrc_A_fraction_below_040": -1, "nrc_V_mean_abs_neutral": 1,
    "ctx_high_arousal_fraction": 1, "ctx_lexical_emotional_magnitude_mean": 1, "ctx_negative_high_arousal_fraction": 1,
    "exclamation_density": 1, "en_exclamation_sentence_fraction": 1, "en_question_sentence_fraction": 1,
    "en_emphasis_density": 1, "en_intensifier_density": 1, "en_confrontation_density": 1,
    "en_downtoner_density": -1, "en_hedging_density": -1, "native_interruption_cue": 1,
}

# Narrower families, to find which kind of signal the reference scores follow.
LEXICON_DISTRIBUTION_VALENCE = {
    "nrc_V_mean": 1, "nrc_V_median": 1, "nrc_V_q10": 1, "nrc_V_q90": 1, "nrc_V_fraction_above_060": 1,
    "nrc_V_fraction_below_040": -1, "ctx_extreme_positive_fraction": 1, "ctx_extreme_negative_fraction": -1,
    "ctx_negative_high_arousal_fraction": -1,
}
PUNCTUATION_AROUSAL = {
    "exclamation_density": 1, "en_exclamation_sentence_fraction": 1, "native_exclamation_sentence_fraction": 1,
    "question_density": 1, "en_question_sentence_fraction": 1, "repeated_punctuation_density": 1,
    "native_interruption_cue": 1,
}
INDICATOR_SETS = {
    "affect_index": (VALENCE_INDICATORS, AROUSAL_INDICATORS),
    "family_lexicon_punctuation": (LEXICON_DISTRIBUTION_VALENCE, PUNCTUATION_AROUSAL),
}


@dataclass
class AffectIndex:
    """Unit-weighted composite of signed affect indicators, on the lexicon teacher's scale.

    Each indicator is mapped to normal scores by its quantiles on the training speeches (robust to the zeros and long
    tails of word densities), multiplied by its sign, and the indicators are averaged with equal weights: the classic
    choice when no criterion is available to weight them. The average is then mapped onto the mean and spread of the
    lexicon teacher. (The first principal component is not used: it measures emotional intensity, positive and
    negative words loading together, rather than valence.)
    """

    indicators: tuple[dict, dict] = (VALENCE_INDICATORS, AROUSAL_INDICATORS)
    transforms: list = field(default_factory=list)
    weights: list = field(default_factory=list)
    scale: list = field(default_factory=list)

    def _normal_scores(self, df: pl.DataFrame, j: int) -> np.ndarray:
        return self.transforms[j].transform(df.select(list(self.indicators[j])).to_numpy().astype(np.float64))

    def _signs(self, j: int) -> np.ndarray:
        return np.array(list(self.indicators[j].values()), dtype=np.float64)

    def _fit_weights(self, z: np.ndarray, j: int) -> np.ndarray:
        """Weights of the normal scores in the composite: here the signs, averaged with equal weights."""
        return self._signs(j) / z.shape[1]

    def _composite(self, df: pl.DataFrame, j: int) -> np.ndarray:
        return self._normal_scores(df, j) @ self.weights[j]

    def fit(self, df: pl.DataFrame, teacher: np.ndarray) -> "AffectIndex":
        from sklearn.preprocessing import QuantileTransformer

        self.transforms, self.weights, self.scale = [], [], []
        for j, ind in enumerate(self.indicators):
            qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=0)
            self.transforms.append(qt.fit(df.select(list(ind)).to_numpy().astype(np.float64)))
            self.weights.append(self._fit_weights(self._normal_scores(df, j), j))
            c = self._composite(df, j)
            self.scale.append((c.mean(), c.std(), float(teacher[:, j].mean()), float(teacher[:, j].std())))
        return self

    def scores(self, df: pl.DataFrame) -> np.ndarray:
        out = []
        for j, (m_from, s_from, m_to, s_to) in enumerate(self.scale):
            out.append((self._composite(df, j) - m_from) / s_from * s_to + m_to)
        return np.column_stack(out).astype(np.float32)


def fit_one_factor(S: np.ndarray, signs: np.ndarray, psi_min: float = 0.1, max_iter: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Confirmatory one-factor model of a correlation matrix, by maximum likelihood with sign constraints.

    Model: z = loadings * f + e, f ~ N(0, 1), e ~ N(0, diag(uniqueness)), so Sigma = l l' + diag(psi). Each loading
    keeps the sign fixed in advance (signs[i] * loading[i] >= 0): an indicator that disagrees with the factor gets a
    zero loading instead of flipping, so the factor cannot turn into "emotional intensity". Each uniqueness is kept
    above psi_min, which stops a tight cluster of near-duplicate indicators (Heywood case, uniqueness -> 0) from
    taking all the weight. Starts from equal loadings, the AffectIndex solution. Returns (loadings, uniquenesses).
    """
    from scipy.optimize import minimize

    p = len(signs)
    off = ~np.eye(p, dtype=bool)
    c = np.sqrt(np.clip((np.outer(signs, signs) * S)[off].mean(), 0.01, 1.0 - psi_min))
    x0 = np.concatenate([np.full(p, c), np.clip(np.diag(S) - c**2, psi_min, None)])

    def objective(x):  # ML discrepancy log|Sigma| + tr(S Sigma^-1), up to a constant
        lam, psi = signs * x[:p], x[p:]
        sigma = np.outer(lam, lam) + np.diag(psi)
        inv = np.linalg.inv(sigma)
        g = inv - inv @ S @ inv  # gradient with respect to Sigma
        value = np.linalg.slogdet(sigma)[1] + np.trace(S @ inv)
        return value, np.concatenate([2.0 * signs * (g @ lam), np.diag(g)])

    bounds = [(0.0, None)] * p + [(psi_min, None)] * p
    res = minimize(objective, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": max_iter})
    return signs * res.x[:p], res.x[p:]


@dataclass
class LatentFactorTeacher(AffectIndex):
    """AffectIndex whose weights come from a sign-constrained one-factor model of the indicators (fit_one_factor).

    The indicators are the same normal scores as AffectIndex. With partial_out, the correlations fed to the factor
    model are partial correlations given speech length (log_n_words and its square) and parliament: otherwise the
    shared variance of the indicators is mostly "share of emotional words", which grows with length and differs by
    language, and the factor puts all the weight on near-duplicate NRC measures (and none on punctuation for arousal).
    Only the weights are estimated this way; the scores are computed on the indicators as they are.

    The composite is the regression (Thurstone) factor score, weights Sigma^-1 l, proportional to loading / uniqueness,
    hence with the fixed signs; psi_min caps the weight of any single indicator. The output is mapped onto the
    lexicon teacher's scale like AffectIndex. No label is used.
    """

    indicators: tuple[dict, dict] = (VALENCE_INDICATORS, {**AROUSAL_INDICATORS, **PUNCTUATION_AROUSAL})
    psi_min: float = 0.5
    partial_out: bool = True
    loadings: list = field(default_factory=list)
    uniquenesses: list = field(default_factory=list)
    score_std: list = field(default_factory=list)
    start_weights: list = field(default_factory=list)

    @staticmethod
    def nuisance(df: pl.DataFrame) -> np.ndarray:
        """Length and parliament design matrix (with intercept) whose effect is removed before the factor model."""
        lw = df.get_column("log_n_words").to_numpy().astype(np.float64)
        src = df.get_column("source").to_numpy()
        dummies = [(src == s).astype(np.float64) for s in np.unique(src)[1:]]
        return np.column_stack([np.ones_like(lw), lw, lw**2, *dummies])

    def fit(self, df: pl.DataFrame, teacher: np.ndarray) -> "LatentFactorTeacher":
        self.loadings, self.uniquenesses, self.score_std = [], [], []
        self._design = self.nuisance(df) if self.partial_out else None
        try:
            super().fit(df, teacher)
        finally:
            del self._design
        self.start_weights = [w.copy() for w in self.weights]
        return self

    def input_columns(self, j: int) -> list[str]:
        """Raw columns the teacher reads for target j (to hide from the student)."""
        return list(self.indicators[j])

    def _residuals(self, df: pl.DataFrame, *columns: np.ndarray) -> list[np.ndarray]:
        """Centre the given arrays, and remove length and parliament when partial_out is set."""
        if not self.partial_out:
            return [c - c.mean(0) for c in columns]
        design = self.nuisance(df)
        return [c - design @ np.linalg.lstsq(design, c, rcond=None)[0] for c in columns]

    def _fit_weights(self, z: np.ndarray, j: int) -> np.ndarray:
        if self._design is not None:
            z = z - self._design @ np.linalg.lstsq(self._design, z, rcond=None)[0]
        std = z.std(0)
        std = np.where(std > 0, std, 1.0)
        self.score_std.append(std)
        lam, psi = fit_one_factor(np.corrcoef(z, rowvar=False), self._signs(j), self.psi_min)
        self.loadings.append(lam)
        self.uniquenesses.append(psi)
        return np.linalg.solve(np.outer(lam, lam) + np.diag(psi), lam) / std  # on the unstandardised normal scores

    def refit(self, df: pl.DataFrame, student: np.ndarray, j: int, anchor: float = 1.0) -> dict:
        """Re-estimate the weights of target j from a student's out-of-fold predictions (one teacher-student pass).

        Constrained least squares of the student on the indicators' normal scores (length and parliament partialled
        out of both when partial_out is set, so the teacher does not drift towards what the student guesses from
        length or language), with the fixed signs, plus the anchor
            anchor * mean((new composite - start composite)^2),
        where the start composite is the weights from fit(), rescaled to best match the student. Without the sign
        constraints the solution is (least squares + anchor * start) / (1 + anchor): anchor = 1 stays half-way
        between what the student says and the starting index. The output is then put back on the teacher's scale.
        Returns monitoring figures; needs the same rows as the student was trained on.
        """
        from scipy.optimize import minimize

        signs = self._signs(j)
        z = self._normal_scores(df, j)
        R, r = self._residuals(df, z, np.asarray(student, dtype=np.float64))
        r = r / r.std()
        C, b = R.T @ R / len(r), R.T @ r / len(r)
        w0 = self.start_weights[j]
        w0 = w0 * max(float(w0 @ b) / float(w0 @ C @ w0), 1e-12)  # start index, best scaled to the student

        def objective(v):
            w = signs * v
            g = 2.0 * (C @ w - b) + 2.0 * anchor * (C @ (w - w0))
            return float(w @ C @ w - 2.0 * w @ b + anchor * (w - w0) @ C @ (w - w0)), signs * g

        res = minimize(objective, signs * w0, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * len(signs))
        w = signs * res.x
        old = self._composite(df, j)
        self.weights[j] = w
        new = z @ w
        m_to, s_to = self.scale[j][2:]
        self.scale[j] = (new.mean(), new.std(), m_to, s_to)
        start = z @ self.start_weights[j]
        corr = lambda a, c: float(np.corrcoef(a, c)[0, 1])  # noqa: E731
        return {"corr_with_start": corr(new, start), "corr_with_previous": corr(new, old),
                "corr_with_student": corr(new, student), "fit_r2_partial": float(1.0 - np.mean((R @ w - r) ** 2))}

    def summary(self, j: int) -> pl.DataFrame:
        """Current and starting relative weight of each indicator of target j (0 valence, 1 arousal), on
        standardised scores, with the factor model's loadings."""
        share = lambda w: np.abs(w * self.score_std[j]) / np.abs(w * self.score_std[j]).sum()  # noqa: E731
        return pl.DataFrame({
            "indicator": list(self.indicators[j]), "sign": self._signs(j).astype(int),
            "loading": self.loadings[j], "uniqueness": self.uniquenesses[j],
            "start_share": share(self.start_weights[j]), "weight_share": share(self.weights[j]),
        }).sort("weight_share", descending=True)


@dataclass
class LexiconLinearTeacher(LatentFactorTeacher):
    """The lexicon teacher with learnable weights: a linear score on raw NRC statistics, starting exactly at
    LexiconTeacher (weight 1 on the mean, negation_weight on the negation correction, 0 on the rest).

    The extra statistics (median and quantiles of the speech's lexicon scores) start at zero; teacher-student passes
    (refit, inherited from LatentFactorTeacher) can give them weight, with fixed positive signs and the anchor towards
    LexiconTeacher. The raw values are used, without the quantile transform, so that the start is LexiconTeacher
    itself and not an approximation.
    """

    indicators: tuple[dict, dict] = (
        {"nrc_V_mean": 1, "negation_correction": 1, "nrc_V_median": 1, "nrc_V_q10": 1, "nrc_V_q90": 1},
        {"nrc_A_mean": 1, "nrc_A_median": 1, "nrc_A_q10": 1, "nrc_A_q90": 1},
    )
    negation_weight: float = 0.5

    @staticmethod
    def with_parts(df: pl.DataFrame) -> pl.DataFrame:
        """Add the negation correction of LexiconTeacher as a column (share of negated words x reversed valence)."""
        return df.with_columns((pl.col("ctx_negation_scope_hit_fraction")
                                * (1.0 - 2.0 * pl.col("ctx_negation_scope_valence_mean"))).alias("negation_correction"))

    def input_columns(self, j: int) -> list[str]:
        """Raw columns the teacher reads for target j (to hide from the student)."""
        extra = ["ctx_negation_scope_hit_fraction", "ctx_negation_scope_valence_mean"] if j == 0 else []
        return [c for c in self.indicators[j] if c != "negation_correction"] + extra

    def _normal_scores(self, df: pl.DataFrame, j: int) -> np.ndarray:
        return self.with_parts(df).select(list(self.indicators[j])).to_numpy().astype(np.float64)

    def fit(self, df: pl.DataFrame, teacher: np.ndarray) -> "LexiconLinearTeacher":
        self.weights, self.scale, self.score_std, self.loadings, self.uniquenesses = [], [], [], [], []
        self.transforms = [None] * len(self.indicators)
        for j, ind in enumerate(self.indicators):
            start = {"nrc_V_mean": 1.0, "nrc_A_mean": 1.0, "negation_correction": self.negation_weight}
            self.weights.append(np.array([start.get(c, 0.0) for c in ind]))
            self.score_std.append(self._normal_scores(df, j).std(0))
            self.loadings.append(np.full(len(ind), np.nan))
            self.uniquenesses.append(np.full(len(ind), np.nan))
            c = self._composite(df, j)
            self.scale.append((c.mean(), c.std(), float(teacher[:, j].mean()), float(teacher[:, j].std())))
        self.start_weights = [w.copy() for w in self.weights]
        return self


@dataclass
class FormulaLexiconTeacher(LexiconLinearTeacher):
    """LexiconLinearTeacher whose valence is then corrected on formulaic speeches (hickathon.formulas): procedural
    formulas get a neutral value, short approval / disapproval interjections a high / low one. This is the
    valence_formulas submission (0.32 on the interim leaderboard, against 0.29 without the corrections).

    The corrections are fixed rules (values set once, from the lexicon teacher's distribution on the training
    speeches). Only the linear part is learnable: refit ignores the corrected speeches, where the teacher's score
    no longer depends on its weights.
    """

    formulas: object = None

    def fit(self, df: pl.DataFrame, teacher: np.ndarray) -> "FormulaLexiconTeacher":
        from .formulas import FormulaCorrection

        super().fit(df, teacher)
        if self.formulas is None:
            self.formulas = FormulaCorrection()
        self.formulas.fit(np.asarray(teacher)[:, 0])
        return self

    def corrected(self, df: pl.DataFrame) -> np.ndarray:
        """Speeches whose valence is set by a formula rule."""
        m = self.formulas.masks(df)
        return m["procedural"] | m["approval"] | m["disapproval"]

    def scores(self, df: pl.DataFrame) -> np.ndarray:
        out = super().scores(df)
        out[:, 0] = self.formulas.apply(df, out[:, 0])
        return out

    def refit(self, df: pl.DataFrame, student: np.ndarray, j: int, anchor: float = 1.0) -> dict:
        if j != 0:
            return super().refit(df, student, j, anchor)
        keep = ~self.corrected(df)
        stats = super().refit(df.filter(pl.Series(keep)), np.asarray(student)[keep], j, anchor)
        c = self._composite(df, j)  # scale back on all speeches, as in fit()
        self.scale[j] = (c.mean(), c.std(), *self.scale[j][2:])
        stats["refit_rows"] = int(keep.sum())
        return stats
