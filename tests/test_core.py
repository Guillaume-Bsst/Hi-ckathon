# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
"""Fast checks of the building blocks (no contest data needed except the theme dictionary)."""

import numpy as np
import polars as pl
import pytest

from hickathon.config import DATA_DIR
from hickathon.features import blind_text, tabular_columns, transcription_columns
from hickathon.metrics import report, report_by_group

needs_dictionary = pytest.mark.skipif(not (DATA_DIR / "dictionnaire_thematiques_parlement.xlsx").exists(),
                                      reason="theme dictionary not in data/")


def test_report_perfect_prediction():
    y = np.random.default_rng(0).normal(size=(100, 2))
    r = report(y, y)
    assert r["mean_rmse"] == pytest.approx(0.0)
    assert r["valence_pearson"] == pytest.approx(1.0)


def test_report_by_group_splits_rows():
    y = np.arange(12, dtype=float).reshape(6, 2)
    out = report_by_group(y, y + 1.0, ["a", "a", "a", "b", "b", "b"])
    assert set(out) == {"a", "b"}
    assert out["a"]["valence_rmse"] == pytest.approx(1.0)


def test_blind_text_removes_transcription_marks():
    assert "!" not in blind_text(["C'est énorme ! (Applaudissements)"])[0]
    assert blind_text(["Hear, hear."])[0] == "Hear, hear."


def test_transcription_columns_are_dropped():
    cols = ["exclamation_density", "nrc_V_mean", "native_applause_cue", "glove_mean_00"]
    assert set(transcription_columns(cols)) == {"exclamation_density", "native_applause_cue"}


@needs_dictionary
def test_theme_tagging_by_language():
    from hickathon.themes import main_theme, tag_themes

    df = pl.DataFrame({
        "source": ["assemblee", "uk_commons", "senat"],
        "clean_text": ["La réforme des retraites et l'âge légal.", "Asylum seekers crossing the borders.",
                       "La parole est à M. le président."],
    })
    out = main_theme(tag_themes(df))
    assert out["main_theme"].to_list() == ["theme_03", "theme_04", "none"]


@needs_dictionary
def test_theme_acronyms_are_case_sensitive():
    from hickathon.themes import tag_themes

    df = pl.DataFrame({"source": ["uk_commons"] * 2, "clean_text": ["The UN Security Council met.", "un"]})
    out = tag_themes(df)
    assert out["theme_09"][0] > 0 and out["theme_09"][1] == 0


def test_tabular_columns_blind_subset():
    df = pl.DataFrame({"id": [0], "clean_text": ["x"], "date": ["2020-01-01"], "source": ["senat"],
                       "exclamation_density": [1.0], "nrc_V_mean": [0.5], "year": [2020]})
    full, blind = tabular_columns(df), tabular_columns(df, transcription_blind=True)
    assert "exclamation_density" in full and "exclamation_density" not in blind


def test_teacher_reverses_negated_valence():
    from hickathon.weak import LexiconTeacher

    df = pl.DataFrame({"nrc_V_mean": [0.7, 0.7], "nrc_A_mean": [0.5, 0.5],
                       "ctx_negation_scope_hit_fraction": [0.0, 0.5], "ctx_negation_scope_valence_mean": [0.5, 0.9]})
    v = LexiconTeacher(negation_weight=0.5).scores(df)[:, 0]
    assert v[0] == pytest.approx(0.7)
    assert v[1] == pytest.approx(0.7 + 0.5 * 0.5 * (1 - 1.8))


def test_shrinkage_recovers_noise_ratio():
    from hickathon.weak import ShrinkageCombiner

    rng = np.random.default_rng(0)
    n = rng.integers(1, 200, 200_000).astype(float)
    truth = rng.normal(0.5, 0.03, n.size)
    student = truth + rng.normal(0, 0.02, n.size)
    teacher = truth + rng.normal(0, 0.15 / np.sqrt(n))
    comb = ShrinkageCombiner().fit(teacher[:, None], student[:, None], n)
    assert comb.k[0] == pytest.approx(0.15**2 / 0.02**2, rel=0.1)
    pred = comb.combine(teacher[:, None], student[:, None], n)[:, 0]
    assert np.mean((pred - truth) ** 2) < min(np.mean((teacher - truth) ** 2), np.mean((student - truth) ** 2))


def test_one_factor_recovers_loadings_and_keeps_signs():
    from hickathon.weak import fit_one_factor

    rng = np.random.default_rng(0)
    true = np.array([0.8, 0.7, -0.6, 0.5, 0.0])
    f = rng.normal(size=50_000)
    z = f[:, None] * true + rng.normal(size=(f.size, true.size)) * np.sqrt(1 - true**2)
    z[:, 4] -= 0.4 * f  # an indicator whose sign is wrong: its loading must stay at zero, not flip
    lam, psi = fit_one_factor(np.corrcoef(z, rowvar=False), np.array([1, 1, -1, 1, 1.0]), psi_min=0.05)
    assert lam[:4] == pytest.approx(true[:4], abs=0.03)
    assert lam[4] == pytest.approx(0.0, abs=1e-6)


def test_latent_teacher_matches_affect_index_interface():
    from hickathon.weak import AffectIndex, LatentFactorTeacher

    rng = np.random.default_rng(1)
    f = rng.normal(size=5_000)
    df = pl.DataFrame({"a": f + rng.normal(size=f.size), "b": -f + rng.normal(size=f.size),
                       "c": f + 2 * rng.normal(size=f.size)})
    ind = ({"a": 1, "b": -1, "c": 1}, {"a": 1, "c": 1})
    teacher = np.column_stack([0.5 + 0.1 * f, 0.4 + 0.05 * f])
    for model in (AffectIndex(indicators=ind), LatentFactorTeacher(indicators=ind, partial_out=False)):
        out = model.fit(df, teacher).scores(df)
        assert out.mean(0) == pytest.approx(teacher.mean(0), abs=1e-4)
        assert out.std(0) == pytest.approx(teacher.std(0), rel=1e-3)
        assert np.corrcoef(out[:, 0], f)[0, 1] > 0.8
    latent = LatentFactorTeacher(indicators=ind, partial_out=False).fit(df, teacher)
    share = dict(latent.summary(0).select("indicator", "weight_share").iter_rows())
    assert share["c"] < share["a"]  # the noisier indicator weighs less


def test_refit_follows_student_keeps_signs_and_anchor():
    from hickathon.weak import LatentFactorTeacher

    rng = np.random.default_rng(2)
    n = 20_000
    f = rng.normal(size=n)
    X = f[:, None] * np.array([1.0, 1.0, -1.0]) + rng.normal(size=(n, 3))
    df = pl.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": X[:, 2]})
    ind = ({"a": 1, "b": 1, "c": -1}, {"a": 1, "b": 1})
    teacher = np.column_stack([X @ [1.0, 1.0, -1.0], X[:, 0] + X[:, 1]]) * 0.01 + 0.5
    student = 2.0 * X[:, 0] + 0.3 * X[:, 2] + 0.1 * rng.normal(size=n)  # wants c with the forbidden sign

    free = LatentFactorTeacher(indicators=ind, partial_out=False).fit(df, teacher)
    free.refit(df, student, 0, anchor=0.0)
    share = dict(free.summary(0).select("indicator", "weight_share").iter_rows())
    assert share["a"] > 0.95 and share["c"] == pytest.approx(0.0, abs=1e-6)
    assert free.scores(df)[:, 0].std() == pytest.approx(teacher[:, 0].std(), rel=1e-3)

    held = LatentFactorTeacher(indicators=ind, partial_out=False).fit(df, teacher)
    stats = held.refit(df, student, 0, anchor=100.0)
    assert stats["corr_with_start"] > 0.99


def test_lexicon_linear_teacher_starts_at_lexicon_teacher():
    from hickathon.weak import LexiconLinearTeacher, LexiconTeacher

    rng = np.random.default_rng(3)
    n = 2_000
    cols = ["nrc_V_mean", "nrc_V_median", "nrc_V_q10", "nrc_V_q90", "nrc_A_mean", "nrc_A_median", "nrc_A_q10",
            "nrc_A_q90", "ctx_negation_scope_hit_fraction", "ctx_negation_scope_valence_mean"]
    df = pl.DataFrame({c: rng.uniform(0, 1, n) for c in cols})
    y = LexiconTeacher().scores(df)
    t = LexiconLinearTeacher(partial_out=False).fit(df, y)
    assert t.scores(df) == pytest.approx(y, abs=1e-5)
    t.refit(df, df["nrc_V_q90"].to_numpy(), 0, anchor=0.5)
    share = dict(t.summary(0).select("indicator", "weight_share").iter_rows())
    assert share["nrc_V_q90"] > 0.1  # the refit can move weight to statistics that started at zero


def test_formula_corrections():
    from hickathon.formulas import FormulaCorrection

    df = pl.DataFrame({"clean_text": ["Exactement !", "Très bien !", "Mais non !", "La parole est à M. Dupont.",
                                      "Mr. Reid. Mr. President, I ask unanimous consent that the order be rescinded.",
                                      "Le gouvernement a raison de réformer les retraites, et voici pourquoi."]})
    corr = FormulaCorrection(neutral=0.55, high=0.65, low=0.45)
    out = corr.apply(df, np.array([0.5, 0.7, 0.5, 0.43, 0.62, 0.58]))
    assert out.tolist() == pytest.approx([0.65, 0.7, 0.45, 0.55, 0.55, 0.58])


def test_formula_lexicon_teacher_refit_ignores_corrected_speeches():
    from hickathon.weak import FormulaLexiconTeacher, LexiconTeacher

    rng = np.random.default_rng(4)
    n = 2_000
    cols = ["nrc_V_mean", "nrc_V_median", "nrc_V_q10", "nrc_V_q90", "nrc_A_mean", "nrc_A_median", "nrc_A_q10",
            "nrc_A_q90", "ctx_negation_scope_hit_fraction", "ctx_negation_scope_valence_mean"]
    df = pl.DataFrame({c: rng.uniform(0, 1, n) for c in cols}).with_columns(
        pl.Series("clean_text", ["La parole est à M. Dupont."] * 500 + ["Un long discours sur le budget."] * (n - 500)))
    t = FormulaLexiconTeacher(partial_out=False).fit(df, LexiconTeacher().scores(df))
    v = t.scores(df)[:, 0]
    assert np.all(v[:500] == pytest.approx(t.formulas.neutral))
    student = df["nrc_V_q90"].to_numpy().copy()
    student[:500] = 10.0  # nonsense on corrected speeches must not move the weights
    stats = t.refit(df, student, 0, anchor=0.5)
    assert stats["refit_rows"] == n - 500
    share = dict(t.summary(0).select("indicator", "weight_share").iter_rows())
    assert share["nrc_V_q90"] > 0.1
    assert np.all(t.scores(df)[:500, 0] == pytest.approx(t.formulas.neutral))
