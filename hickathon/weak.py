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
    scale: list = field(default_factory=list)

    def _composite(self, df: pl.DataFrame, j: int) -> np.ndarray:
        cols = list(self.indicators[j])
        signs = np.array([self.indicators[j][c] for c in cols], dtype=np.float64)
        z = self.transforms[j].transform(df.select(cols).to_numpy().astype(np.float64))
        return (z * signs).mean(1)

    def fit(self, df: pl.DataFrame, teacher: np.ndarray) -> "AffectIndex":
        from sklearn.preprocessing import QuantileTransformer

        self.transforms, self.scale = [], []
        for j, ind in enumerate(self.indicators):
            qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=0)
            self.transforms.append(qt.fit(df.select(list(ind)).to_numpy().astype(np.float64)))
            c = self._composite(df, j)
            self.scale.append((c.mean(), c.std(), float(teacher[:, j].mean()), float(teacher[:, j].std())))
        return self

    def scores(self, df: pl.DataFrame) -> np.ndarray:
        out = []
        for j, (m_from, s_from, m_to, s_to) in enumerate(self.scale):
            out.append((self._composite(df, j) - m_from) / s_from * s_to + m_to)
        return np.column_stack(out).astype(np.float32)
