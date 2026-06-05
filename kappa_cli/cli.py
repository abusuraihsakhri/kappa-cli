"""
cli.py
Typer CLI for kappa-cli.

Usage examples:
  # Two raters, unweighted
  kappa two-raters data.csv

  # Two raters, weighted (ordinal data)
  kappa two-raters data.csv --weights linear
  kappa two-raters data.csv --weights quadratic

  # Named columns
  kappa two-raters data.csv --col1 "Pathologist_A" --col2 "Pathologist_B"

  # Fleiss kappa (>2 raters)
  kappa fleiss multi_rater.csv

  # Markdown output
  kappa two-raters data.csv --output markdown

  # JSON output
  kappa two-raters data.csv --output json
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import json

import typer
from typing_extensions import Annotated

from kappa_cli.stats import cohen_kappa, fleiss_kappa
from kappa_cli.io_utils import read_two_raters, read_multi_rater
from kappa_cli.formatter import format_cohen, format_fleiss

app = typer.Typer(
    name="kappa",
    help="Inter-rater agreement calculator: Cohen's kappa (unweighted & weighted) and Fleiss' kappa.",
    add_completion=False,
)

# ── Sub-command: two raters ────────────────────────────────────────────────────

@app.command("two-raters")
def two_raters(
    csv_file: Annotated[Path, typer.Argument(help="CSV with two rater columns.")],

    col1: Annotated[str, typer.Option("--col1", "-1",
        help="Column index (0-based) or header name for rater 1.")] = "0",
    col2: Annotated[str, typer.Option("--col2", "-2",
        help="Column index (0-based) or header name for rater 2.")] = "1",

    weights: Annotated[str, typer.Option("--weights", "-w",
        help="Weighting scheme: none | linear | quadratic")] = "none",

    output: Annotated[str, typer.Option("--output", "-o",
        help="Output format: terminal | markdown | json")] = "terminal",

    no_header: Annotated[bool, typer.Option("--no-header",
        help="CSV has no header row.")] = False,

    n_bootstrap: Annotated[int, typer.Option("--bootstrap",
        help="Bootstrap resamples for 95% CI.")] = 1000,
) -> None:
    """Compute Cohen's kappa for two raters."""

    def _parse_col(s: str):
        try: return int(s)
        except ValueError: return s

    try:
        r1, r2, lbl1, lbl2 = read_two_raters(
            csv_file,
            col1=_parse_col(col1),
            col2=_parse_col(col2),
            skip_header=not no_header,
        )
    except (FileNotFoundError, ValueError) as e:
        typer.echo(f"Error reading CSV: {e}", err=True)
        raise typer.Exit(code=1)

    if weights not in ("none", "linear", "quadratic"):
        typer.echo("--weights must be one of: none, linear, quadratic", err=True)
        raise typer.Exit(code=1)

    try:
        result = cohen_kappa(r1, r2, weights=weights, n_bootstrap=n_bootstrap)
    except ValueError as e:
        typer.echo(f"Calculation error: {e}", err=True)
        raise typer.Exit(code=1)

    fmt = output.lower()
    if fmt == "json":
        typer.echo(json.dumps(_cohen_to_dict(result), indent=2))
    elif fmt == "markdown":
        typer.echo(format_cohen(result, markdown=True))
    else:
        typer.echo(format_cohen(result, markdown=False))


# ── Sub-command: Fleiss ────────────────────────────────────────────────────────

@app.command("fleiss")
def fleiss(
    csv_file: Annotated[Path, typer.Argument(
        help="CSV with subjects as rows and raters (or category counts) as columns.")],

    output: Annotated[str, typer.Option("--output", "-o",
        help="Output format: terminal | markdown | json")] = "terminal",

    no_header: Annotated[bool, typer.Option("--no-header",
        help="CSV has no header row.")] = False,

    n_bootstrap: Annotated[int, typer.Option("--bootstrap",
        help="Bootstrap resamples for 95% CI.")] = 1000,
) -> None:
    """Compute Fleiss' kappa for >2 raters."""

    try:
        mat, labels = read_multi_rater(csv_file, skip_header=not no_header)
    except (FileNotFoundError, ValueError) as e:
        typer.echo(f"Error reading CSV: {e}", err=True)
        raise typer.Exit(code=1)

    try:
        result = fleiss_kappa(mat, categories=labels, n_bootstrap=n_bootstrap)
    except Exception as e:
        typer.echo(f"Calculation error: {e}", err=True)
        raise typer.Exit(code=1)

    fmt = output.lower()
    if fmt == "json":
        typer.echo(json.dumps(_fleiss_to_dict(result), indent=2))
    elif fmt == "markdown":
        typer.echo(format_fleiss(result, markdown=True))
    else:
        typer.echo(format_fleiss(result, markdown=False))


# ── JSON serialisers ───────────────────────────────────────────────────────────

def _cohen_to_dict(r) -> dict:
    return {
        "kappa": r.kappa,
        "se": r.se,
        "ci_95": [r.ci_lower, r.ci_upper],
        "z": r.z,
        "p_value": r.p_value,
        "observed_agreement": r.observed_agreement,
        "expected_agreement": r.expected_agreement,
        "n": r.n,
        "n_categories": r.n_categories,
        "categories": [str(c) for c in r.categories],
        "weighted": r.weighted,
        "weight_scheme": r.weight_scheme,
        "interpretation": r.interpretation_label,
        "interpretation_desc": r.interpretation_desc,
    }


def _fleiss_to_dict(r) -> dict:
    return {
        "kappa": r.kappa,
        "se": r.se,
        "ci_95": [r.ci_lower, r.ci_upper],
        "z": r.z,
        "p_value": r.p_value,
        "n_subjects": r.n_subjects,
        "n_raters": r.n_raters,
        "n_categories": r.n_categories,
        "categories": r.categories,
        "per_category_kappa": r.per_category_kappa,
        "interpretation": r.interpretation_label,
        "interpretation_desc": r.interpretation_desc,
    }


def main() -> None:
    app()


if __name__ == "__main__":
    main()
