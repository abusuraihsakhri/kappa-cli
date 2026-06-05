"""
formatter.py
Terminal and markdown output for kappa results.
"""

from __future__ import annotations
from .stats import KappaResult, FleissResult, KAPPA_INTERPRETATION
import numpy as np


# ── Interpretation bar ─────────────────────────────────────────────────────────

SCALE_LABELS = ["Poor", "Slight", "Fair", "Moderate", "Substantial", "Almost\nperfect"]
SCALE_THRESHOLDS = [0.00, 0.20, 0.40, 0.60, 0.80, 1.00]


def _kappa_bar(kappa: float, width: int = 40) -> str:
    """Return an ASCII progress bar showing kappa on the Landis-Koch scale."""
    clamped = max(0.0, min(1.0, kappa))
    filled  = int(round(clamped * width))
    bar     = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {kappa:+.3f}"


# ── Cohen's kappa output ───────────────────────────────────────────────────────

def format_cohen(result: KappaResult, markdown: bool = False) -> str:
    lines = []

    if markdown:
        lines.append(f"## Cohen's {'Weighted ' if result.weighted else ''}Kappa\n")
        lines.append(f"**Weighting:** {result.weight_scheme.capitalize() if result.weighted else 'None (unweighted)'}")
        lines.append(f"**n (paired ratings):** {result.n}")
        lines.append(f"**Categories ({result.n_categories}):** {', '.join(str(c) for c in result.categories)}\n")
        lines.append("| Statistic | Value |")
        lines.append("|---|---|")
        lines.append(f"| κ (kappa) | **{result.kappa:+.4f}** |")
        lines.append(f"| SE | {result.se:.4f} |")
        lines.append(f"| 95% Bootstrap CI | [{result.ci_lower:+.4f}, {result.ci_upper:+.4f}] |")
        lines.append(f"| z | {result.z:.3f} |")
        lines.append(f"| p-value | {result.p_value:.6f} |")
        lines.append(f"| Observed agreement (Po) | {result.observed_agreement:.4f} |")
        lines.append(f"| Expected agreement (Pe) | {result.expected_agreement:.4f} |\n")
        lines.append(f"**Interpretation:** {result.interpretation_label} — {result.interpretation_desc}")

        if result.confusion_matrix is not None:
            lines.append("\n### Confusion Matrix\n")
            cats = [str(c) for c in result.categories]
            header = "| |" + "|".join(f" {c} " for c in cats) + "|"
            sep    = "|---|" + "---|" * len(cats)
            lines.append(header)
            lines.append(sep)
            for i, c in enumerate(cats):
                row_vals = "|".join(f" {int(result.confusion_matrix[i, j])} " for j in range(len(cats)))
                lines.append(f"| **{c}** |{row_vals}|")
    else:
        w_label = f"Weighted ({result.weight_scheme})" if result.weighted else "Unweighted"
        lines.append("")
        lines.append("═" * 58)
        lines.append(f"  Cohen's Kappa  [{w_label}]")
        lines.append("═" * 58)
        lines.append(f"  n (paired ratings) : {result.n}")
        lines.append(f"  Categories ({result.n_categories})    : {', '.join(str(c) for c in result.categories)}")
        lines.append("─" * 58)
        lines.append(f"  κ (kappa)          : {result.kappa:+.4f}")
        lines.append(f"  SE                 : {result.se:.4f}")
        lines.append(f"  95% Bootstrap CI   : [{result.ci_lower:+.4f}, {result.ci_upper:+.4f}]")
        lines.append(f"  z                  : {result.z:.3f}")
        lines.append(f"  p-value            : {result.p_value:.6f}  {_p_stars(result.p_value)}")
        lines.append("─" * 58)
        lines.append(f"  Observed agr (Po)  : {result.observed_agreement:.4f}")
        lines.append(f"  Expected agr (Pe)  : {result.expected_agreement:.4f}")
        lines.append("─" * 58)
        lines.append(f"  Scale position     : {_kappa_bar(result.kappa)}")
        lines.append(f"  Interpretation     : {result.interpretation_label}")
        lines.append(f"  {result.interpretation_desc}")
        lines.append("═" * 58)

        if result.confusion_matrix is not None:
            lines.append("\n  Confusion Matrix (row = Rater 1, col = Rater 2):\n")
            cats = [str(c) for c in result.categories]
            col_w = max(len(c) for c in cats) + 2
            header = " " * (col_w + 2) + "  ".join(c.ljust(col_w) for c in cats)
            lines.append("  " + header)
            for i, c in enumerate(cats):
                row = "  ".join(str(int(result.confusion_matrix[i, j])).ljust(col_w)
                                for j in range(len(cats)))
                lines.append(f"  {c.ljust(col_w)}  {row}")
        lines.append("")

    return "\n".join(lines)


# ── Fleiss' kappa output ───────────────────────────────────────────────────────

def format_fleiss(result: FleissResult, markdown: bool = False) -> str:
    lines = []

    if markdown:
        lines.append("## Fleiss' Kappa\n")
        lines.append(f"**Subjects:** {result.n_subjects}  |  **Raters:** {result.n_raters}  |  **Categories:** {result.n_categories}\n")
        lines.append("| Statistic | Value |")
        lines.append("|---|---|")
        lines.append(f"| κ (kappa) | **{result.kappa:+.4f}** |")
        lines.append(f"| SE | {result.se:.4f} |")
        lines.append(f"| 95% Bootstrap CI | [{result.ci_lower:+.4f}, {result.ci_upper:+.4f}] |")
        lines.append(f"| z | {result.z:.3f} |")
        lines.append(f"| p-value | {result.p_value:.6f} |\n")
        lines.append(f"**Interpretation:** {result.interpretation_label} — {result.interpretation_desc}\n")
        if result.per_category_kappa:
            lines.append("### Per-category κ\n")
            lines.append("| Category | κ |")
            lines.append("|---|---|")
            for cat, k in result.per_category_kappa.items():
                lines.append(f"| {cat} | {k:+.4f} |")
    else:
        lines.append("")
        lines.append("═" * 58)
        lines.append("  Fleiss' Kappa")
        lines.append("═" * 58)
        lines.append(f"  Subjects           : {result.n_subjects}")
        lines.append(f"  Raters per subject : {result.n_raters}")
        lines.append(f"  Categories ({result.n_categories})    : {', '.join(result.categories)}")
        lines.append("─" * 58)
        lines.append(f"  κ (kappa)          : {result.kappa:+.4f}")
        lines.append(f"  SE                 : {result.se:.4f}")
        lines.append(f"  95% Bootstrap CI   : [{result.ci_lower:+.4f}, {result.ci_upper:+.4f}]")
        lines.append(f"  z                  : {result.z:.3f}")
        lines.append(f"  p-value            : {result.p_value:.6f}  {_p_stars(result.p_value)}")
        lines.append("─" * 58)
        lines.append(f"  Scale position     : {_kappa_bar(result.kappa)}")
        lines.append(f"  Interpretation     : {result.interpretation_label}")
        lines.append(f"  {result.interpretation_desc}")
        if result.per_category_kappa:
            lines.append("─" * 58)
            lines.append("  Per-category κ:")
            for cat, k in result.per_category_kappa.items():
                bar = "█" * int(max(0, k) * 20)
                lines.append(f"    {str(cat):<18} {k:+.4f}  {bar}")
        lines.append("═" * 58)
        lines.append("")

    return "\n".join(lines)


def _p_stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"
