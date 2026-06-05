"""
stats.py
Inter-rater agreement statistics.

Implements:
  - Cohen's kappa (unweighted)          — categorical ratings, any number of categories
  - Cohen's weighted kappa              — ordinal ratings (linear or quadratic weights)
  - Fleiss' kappa                       — >2 raters, categorical ratings
  - Bootstrap 95% CI for all kappas
  - Plain-English interpretation of kappa magnitude

References:
  Cohen J. A coefficient of agreement for nominal scales.
      Educ Psychol Meas. 1960;20(1):37-46.
  Cohen J. Weighted kappa. Psychol Bull. 1968;70(4):213-220.
  Fleiss JL. Measuring nominal scale agreement among many raters.
      Psychol Bull. 1971;76(5):378-382.
  Landis JR, Koch GG. The measurement of observer agreement for categorical data.
      Biometrics. 1977;33(1):159-174.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ── Landis-Koch interpretation scale ──────────────────────────────────────────
KAPPA_INTERPRETATION = [
    (1.01,  float("inf"), "Perfect",         "Almost perfect agreement (κ > 1.00 — check data)"),
    (0.81,  1.00,         "Almost perfect",  "Almost perfect agreement. Excellent reliability."),
    (0.61,  0.80,         "Substantial",     "Substantial agreement. Good reliability for most research purposes."),
    (0.41,  0.60,         "Moderate",        "Moderate agreement. Acceptable but room for improvement."),
    (0.21,  0.40,         "Fair",            "Fair agreement. Considerable inconsistency between raters."),
    (0.01,  0.20,         "Slight",          "Slight agreement. Little better than chance — reconsider rating criteria."),
    (-float("inf"), 0.00, "Poor/None",       "Poor or no agreement (κ ≤ 0). Worse than or equal to chance."),
]


def interpret_kappa(kappa: float) -> tuple[str, str]:
    """Return (label, description) for a kappa value using Landis-Koch scale."""
    for lo, hi, label, desc in KAPPA_INTERPRETATION:
        if lo <= kappa < hi:
            return label, desc
    return "Poor/None", "Poor or no agreement."


# ── Result dataclasses ─────────────────────────────────────────────────────────

@dataclass
class KappaResult:
    """Result of a Cohen's kappa calculation (unweighted or weighted)."""
    kappa: float
    se: float                          # standard error
    ci_lower: float                    # 95% bootstrap CI lower
    ci_upper: float                    # 95% bootstrap CI upper
    z: float                           # z-statistic (kappa / SE)
    p_value: float                     # two-tailed p vs 0
    n: int                             # number of ratings
    n_categories: int
    categories: list
    observed_agreement: float          # Po
    expected_agreement: float          # Pe
    interpretation_label: str
    interpretation_desc: str
    weighted: bool = False
    weight_scheme: str = "none"        # "none" | "linear" | "quadratic"
    confusion_matrix: Optional[np.ndarray] = None


@dataclass
class FleissResult:
    """Result of a Fleiss' kappa calculation."""
    kappa: float
    se: float
    ci_lower: float
    ci_upper: float
    z: float
    p_value: float
    n_subjects: int
    n_raters: int
    n_categories: int
    categories: list
    per_category_kappa: dict[str, float] = field(default_factory=dict)
    interpretation_label: str = ""
    interpretation_desc: str = ""


# ── Cohen's kappa ──────────────────────────────────────────────────────────────

def cohen_kappa(
    rater1: list | np.ndarray,
    rater2: list | np.ndarray,
    weights: str = "none",
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> KappaResult:
    """
    Compute Cohen's kappa for two raters.

    Args:
        rater1:       Ratings from rater 1 (list or array).
        rater2:       Ratings from rater 2 (same length).
        weights:      "none" (unweighted), "linear", or "quadratic".
        n_bootstrap:  Number of bootstrap resamples for 95% CI.
        random_state: Random seed for reproducibility.

    Returns:
        KappaResult dataclass.

    Raises:
        ValueError: If arrays differ in length or have < 2 ratings.
    """
    r1 = np.asarray(rater1)
    r2 = np.asarray(rater2)

    if len(r1) != len(r2):
        raise ValueError(
            f"Rater arrays must be the same length. Got {len(r1)} and {len(r2)}."
        )
    if len(r1) < 2:
        raise ValueError("Need at least 2 paired ratings.")

    categories = sorted(set(r1.tolist()) | set(r2.tolist()))
    k = len(categories)
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    n = len(r1)

    # Build confusion matrix
    cm = np.zeros((k, k), dtype=float)
    for a, b in zip(r1, r2):
        cm[cat_to_idx[a], cat_to_idx[b]] += 1

    kappa_val = _kappa_from_cm(cm, weights, k)

    # Standard error (Fleiss et al. 1969 for unweighted; simple approximation for weighted)
    po, pe = _po_pe(cm, weights, k)
    se = _kappa_se(cm, kappa_val, po, pe, n)

    # z and p
    from scipy import stats as sp_stats
    z = kappa_val / se if se > 0 else float("inf")
    p = float(2 * (1 - sp_stats.norm.cdf(abs(z))))

    # Bootstrap CI
    rng = np.random.default_rng(random_state)
    boot_kappas = []
    indices = np.arange(n)
    for _ in range(n_bootstrap):
        idx = rng.choice(indices, size=n, replace=True)
        cm_b = np.zeros((k, k), dtype=float)
        for a, b in zip(r1[idx], r2[idx]):
            cm_b[cat_to_idx[a], cat_to_idx[b]] += 1
        boot_kappas.append(_kappa_from_cm(cm_b, weights, k))

    ci_lo = float(np.percentile(boot_kappas, 2.5))
    ci_hi = float(np.percentile(boot_kappas, 97.5))

    label, desc = interpret_kappa(kappa_val)

    return KappaResult(
        kappa=round(kappa_val, 4),
        se=round(se, 4),
        ci_lower=round(ci_lo, 4),
        ci_upper=round(ci_hi, 4),
        z=round(z, 3),
        p_value=round(p, 6),
        n=n,
        n_categories=k,
        categories=categories,
        observed_agreement=round(po, 4),
        expected_agreement=round(pe, 4),
        interpretation_label=label,
        interpretation_desc=desc,
        weighted=weights != "none",
        weight_scheme=weights,
        confusion_matrix=cm,
    )


def _kappa_from_cm(cm: np.ndarray, weights: str, k: int) -> float:
    """Compute kappa from a confusion matrix."""
    po, pe = _po_pe(cm, weights, k)
    if pe == 1.0:
        return 0.0
    return (po - pe) / (1 - pe)


def _po_pe(cm: np.ndarray, weights: str, k: int) -> tuple[float, float]:
    """Compute observed (po) and expected (pe) agreement."""
    n = cm.sum()
    if n == 0:
        return 0.0, 0.0

    if weights == "none":
        po = np.trace(cm) / n
        row_sums = cm.sum(axis=1) / n
        col_sums = cm.sum(axis=0) / n
        pe = float(np.dot(row_sums, col_sums))

    else:
        # Weight matrix
        W = np.zeros((k, k))
        for i in range(k):
            for j in range(k):
                if weights == "linear":
                    W[i, j] = 1 - abs(i - j) / (k - 1) if k > 1 else 1.0
                else:  # quadratic
                    W[i, j] = 1 - ((i - j) / (k - 1)) ** 2 if k > 1 else 1.0

        row_sums = cm.sum(axis=1) / n
        col_sums = cm.sum(axis=0) / n
        prop = cm / n

        po = float(np.sum(W * prop))
        pe = float(np.sum(W * np.outer(row_sums, col_sums)))

    return po, pe


def _kappa_se(cm, kappa, po, pe, n) -> float:
    """Approximate standard error of kappa."""
    if n <= 1:
        return 0.0
    # Fleiss (1969) formula for unweighted; simplified for weighted
    try:
        prop = cm / n
        row_sums = cm.sum(axis=1) / n
        col_sums = cm.sum(axis=0) / n
        # Sum of diagonal proportions weighted by marginals
        s1 = np.trace(prop * (1 - (row_sums[:, None] + col_sums[None, :]) * (1 - kappa)))
        s2 = (1 - kappa) ** 2 * (
            np.sum(prop * (row_sums[:, None] + col_sums[None, :]) ** 2) - pe ** 2
        )
        var = (s1 + s2 - (kappa - pe * (1 - kappa)) ** 2) / (n * (1 - pe) ** 2)
        return float(np.sqrt(max(var, 0)))
    except Exception:
        return float(np.sqrt(po * (1 - po) / n))  # fallback


# ── Fleiss' kappa ──────────────────────────────────────────────────────────────

def fleiss_kappa(
    ratings_matrix: np.ndarray,
    categories: Optional[list] = None,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> FleissResult:
    """
    Compute Fleiss' kappa for N subjects rated by multiple raters.

    Args:
        ratings_matrix: Shape (n_subjects, n_raters). Each cell is a category label.
                        OR shape (n_subjects, n_categories) as count matrix (raters per category).
        categories:     List of category labels. Auto-detected if None.
        n_bootstrap:    Bootstrap resamples for 95% CI.
        random_state:   Random seed.

    Returns:
        FleissResult dataclass.
    """
    mat = np.asarray(ratings_matrix)

    # If passed as raw ratings (subjects × raters), convert to count matrix
    if mat.ndim == 2:
        n_subjects, n_raters_or_cats = mat.shape

        # Detect if it's a raw rating matrix (object/string dtype) or count matrix
        if mat.dtype.kind in ("U", "S", "O") or (
            mat.dtype.kind in ("i", "f") and n_raters_or_cats < 20
            and np.all(mat == mat.astype(int))
            and mat.max() < n_raters_or_cats  # looks like categories not counts
        ):
            # Treat as raw ratings: subjects × raters
            all_cats = categories or sorted(set(mat.flatten().tolist()))
            cat_to_idx = {c: i for i, c in enumerate(all_cats)}
            n_raters = n_raters_or_cats
            count_mat = np.zeros((n_subjects, len(all_cats)), dtype=float)
            for i in range(n_subjects):
                for j in range(n_raters):
                    count_mat[i, cat_to_idx[mat[i, j]]] += 1
            mat = count_mat
            cats = all_cats
        else:
            cats = categories or list(range(n_raters_or_cats))
    else:
        raise ValueError("ratings_matrix must be 2D.")

    n, k = mat.shape
    n_raters = int(mat.sum(axis=1)[0])   # raters per subject (assumed equal)

    # Fleiss' kappa formula
    p_j = mat.sum(axis=0) / (n * n_raters)    # marginal proportions per category
    P_i = (np.sum(mat ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))  # per-subject
    P_bar = float(np.mean(P_i))
    P_e = float(np.sum(p_j ** 2))

    if P_e == 1.0:
        kappa_val = 0.0
    else:
        kappa_val = (P_bar - P_e) / (1 - P_e)

    # SE (Fleiss 1971)
    se = float(np.sqrt(2 / (n * n_raters * (n_raters - 1)))) if n > 1 else 0.0

    from scipy import stats as sp_stats
    z = kappa_val / se if se > 0 else float("inf")
    p = float(2 * (1 - sp_stats.norm.cdf(abs(z))))

    # Bootstrap CI
    rng = np.random.default_rng(random_state)
    boot_ks = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        mb = mat[idx]
        Pb = float(np.mean(
            (np.sum(mb ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
        ))
        pj_b = mb.sum(axis=0) / (n * n_raters)
        Pe_b = float(np.sum(pj_b ** 2))
        boot_ks.append((Pb - Pe_b) / (1 - Pe_b) if Pe_b != 1 else 0.0)

    ci_lo = float(np.percentile(boot_ks, 2.5))
    ci_hi = float(np.percentile(boot_ks, 97.5))

    # Per-category kappa
    per_cat = {}
    for j, cat in enumerate(cats):
        p_j_c = p_j[j]
        P_bar_c = float(np.mean(mat[:, j] * (mat[:, j] - 1)) / (n_raters * (n_raters - 1)))
        pe_c = p_j_c ** 2
        k_c = (P_bar_c - pe_c) / (1 - pe_c) if pe_c != 1 else 0.0
        per_cat[str(cat)] = round(float(k_c), 4)

    label, desc = interpret_kappa(kappa_val)

    return FleissResult(
        kappa=round(kappa_val, 4),
        se=round(se, 4),
        ci_lower=round(ci_lo, 4),
        ci_upper=round(ci_hi, 4),
        z=round(z, 3),
        p_value=round(p, 6),
        n_subjects=n,
        n_raters=n_raters,
        n_categories=k,
        categories=[str(c) for c in cats],
        per_category_kappa=per_cat,
        interpretation_label=label,
        interpretation_desc=desc,
    )
