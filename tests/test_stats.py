"""
tests/test_stats.py
Unit tests for kappa-cli statistics. No API, no internet, no plot generation.
"""

import numpy as np
import pytest
from kappa_cli.stats import cohen_kappa, fleiss_kappa, interpret_kappa


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def perfect_agreement():
    r = ["pos", "neg", "pos", "pos", "neg", "neg", "pos", "neg"]
    return r, r.copy()


@pytest.fixture
def chance_agreement():
    """Raters disagree on every item — kappa should be low/negative."""
    r1 = ["pos", "pos", "pos", "pos", "neg", "neg", "neg", "neg"]
    r2 = ["neg", "neg", "neg", "neg", "pos", "pos", "pos", "pos"]
    return r1, r2


@pytest.fixture
def pathology_data():
    r1 = ["benign","malignant","benign","malignant","benign",
          "benign","malignant","malignant","benign","malignant",
          "benign","malignant","benign","benign","malignant",
          "benign","malignant","benign","malignant","benign"]
    r2 = ["benign","malignant","malignant","malignant","benign",
          "benign","benign","malignant","benign","malignant",
          "benign","malignant","benign","malignant","malignant",
          "benign","malignant","benign","malignant","benign"]
    return r1, r2


@pytest.fixture
def ordinal_data():
    r1 = [1,2,3,4,1,2,3,1,2,3,4,1,2,3,4,1,2,3,4,2]
    r2 = [1,2,3,4,2,3,4,1,2,3,3,2,2,3,4,1,3,3,4,2]
    return r1, r2


# ── interpret_kappa ────────────────────────────────────────────────────────────

class TestInterpretKappa:
    def test_perfect(self):
        label, _ = interpret_kappa(0.95)
        assert label == "Almost perfect"

    def test_substantial(self):
        label, _ = interpret_kappa(0.70)
        assert label == "Substantial"

    def test_moderate(self):
        label, _ = interpret_kappa(0.50)
        assert label == "Moderate"

    def test_fair(self):
        label, _ = interpret_kappa(0.30)
        assert label == "Fair"

    def test_slight(self):
        label, _ = interpret_kappa(0.10)
        assert label == "Slight"

    def test_poor(self):
        label, _ = interpret_kappa(-0.10)
        assert label == "Poor/None"


# ── cohen_kappa ────────────────────────────────────────────────────────────────

class TestCohenKappa:
    def test_perfect_agreement_kappa_1(self, perfect_agreement):
        r1, r2 = perfect_agreement
        result = cohen_kappa(r1, r2)
        assert abs(result.kappa - 1.0) < 1e-6

    def test_perfect_agreement_po_1(self, perfect_agreement):
        r1, r2 = perfect_agreement
        result = cohen_kappa(r1, r2)
        assert result.observed_agreement == 1.0

    def test_kappa_between_neg1_and_1(self, pathology_data):
        r1, r2 = pathology_data
        result = cohen_kappa(r1, r2)
        assert -1.0 <= result.kappa <= 1.0

    def test_p_value_range(self, pathology_data):
        r1, r2 = pathology_data
        result = cohen_kappa(r1, r2)
        assert 0 <= result.p_value <= 1

    def test_ci_ordered(self, pathology_data):
        r1, r2 = pathology_data
        result = cohen_kappa(r1, r2)
        assert result.ci_lower <= result.kappa <= result.ci_upper

    def test_n_correct(self, pathology_data):
        r1, r2 = pathology_data
        result = cohen_kappa(r1, r2)
        assert result.n == len(r1)

    def test_categories_detected(self, pathology_data):
        r1, r2 = pathology_data
        result = cohen_kappa(r1, r2)
        assert set(result.categories) == {"benign", "malignant"}

    def test_confusion_matrix_shape(self, pathology_data):
        r1, r2 = pathology_data
        result = cohen_kappa(r1, r2)
        assert result.confusion_matrix.shape == (2, 2)

    def test_confusion_matrix_sum(self, pathology_data):
        r1, r2 = pathology_data
        result = cohen_kappa(r1, r2)
        assert result.confusion_matrix.sum() == len(r1)

    def test_chance_kappa_negative_or_zero(self, chance_agreement):
        r1, r2 = chance_agreement
        result = cohen_kappa(r1, r2)
        assert result.kappa <= 0.05

    def test_weighted_linear(self, ordinal_data):
        r1, r2 = ordinal_data
        result = cohen_kappa(r1, r2, weights="linear")
        assert result.weighted is True
        assert result.weight_scheme == "linear"
        assert -1.0 <= result.kappa <= 1.0

    def test_weighted_quadratic(self, ordinal_data):
        r1, r2 = ordinal_data
        result = cohen_kappa(r1, r2, weights="quadratic")
        assert result.weight_scheme == "quadratic"
        assert -1.0 <= result.kappa <= 1.0

    def test_raises_length_mismatch(self):
        with pytest.raises(ValueError, match="same length"):
            cohen_kappa(["a", "b"], ["a"])

    def test_raises_too_few(self):
        with pytest.raises(ValueError, match="at least 2"):
            cohen_kappa(["a"], ["a"])

    def test_interpretation_label_set(self, pathology_data):
        r1, r2 = pathology_data
        result = cohen_kappa(r1, r2)
        assert result.interpretation_label != ""

    def test_se_positive(self, pathology_data):
        r1, r2 = pathology_data
        result = cohen_kappa(r1, r2)
        assert result.se >= 0


# ── fleiss_kappa ───────────────────────────────────────────────────────────────

class TestFleissKappa:
    def test_returns_result(self):
        # 10 subjects, 3 raters each, 2 categories
        mat = np.array([
            ["a","a","a"],["b","b","b"],["a","a","b"],
            ["b","b","a"],["a","a","a"],["b","a","b"],
            ["a","b","a"],["b","b","b"],["a","a","a"],
            ["b","b","b"],
        ])
        result = fleiss_kappa(mat)
        assert -1.0 <= result.kappa <= 1.0

    def test_n_subjects_correct(self):
        mat = np.array([["a","a"],["b","b"],["a","b"],["b","a"],["a","a"]])
        result = fleiss_kappa(mat)
        assert result.n_subjects == 5

    def test_per_category_kappa_keys(self):
        mat = np.array([
            ["pos","pos","pos"],["neg","neg","neg"],
            ["pos","pos","neg"],["neg","pos","neg"],
            ["pos","neg","pos"],
        ])
        result = fleiss_kappa(mat)
        assert len(result.per_category_kappa) == 2

    def test_interpretation_set(self):
        mat = np.array([["a","a"],["b","b"],["a","b"],["b","a"],["a","a"]])
        result = fleiss_kappa(mat)
        assert result.interpretation_label != ""
