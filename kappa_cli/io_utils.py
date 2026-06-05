"""
io_utils.py
Read rater data from CSV files.

Supported formats:
  Two-column (two raters):
    rater1,rater2
    positive,negative
    ...

  Multi-column (Fleiss — one column per rater):
    rater1,rater2,rater3
    pos,pos,neg
    ...

  Fleiss count matrix (subjects × categories, pre-aggregated):
    category_a,category_b,category_c
    2,1,0          ← 2 raters said A, 1 said B, 0 said C for subject 1
    ...
"""

from __future__ import annotations
import csv
from pathlib import Path
import numpy as np


def read_two_raters(
    path: str | Path,
    col1: str | int = 0,
    col2: str | int = 1,
    skip_header: bool = True,
) -> tuple[list, list, str, str]:
    """
    Read two rater columns from a CSV.

    Returns:
        (ratings1, ratings2, label1, label2)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    rows, header = [], None
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        if skip_header:
            header = next(reader, None)
        for row in reader:
            if not any(c.strip() for c in row):
                continue
            rows.append(row)

    if not rows:
        raise ValueError("No data rows found in CSV.")

    # Resolve column indices
    def _idx(spec, header):
        if isinstance(spec, int):
            return spec
        if header and spec in header:
            return header.index(spec)
        raise ValueError(f"Column '{spec}' not found. Header: {header}")

    i1 = _idx(col1, header)
    i2 = _idx(col2, header)

    lbl1 = header[i1] if header and i1 < len(header) else f"Rater {i1+1}"
    lbl2 = header[i2] if header and i2 < len(header) else f"Rater {i2+1}"

    r1 = [row[i1].strip() for row in rows]
    r2 = [row[i2].strip() for row in rows]
    return r1, r2, lbl1, lbl2


def read_multi_rater(
    path: str | Path,
    skip_header: bool = True,
) -> tuple[np.ndarray, list]:
    """
    Read a multi-rater CSV (subjects × raters or subjects × category counts).

    Returns:
        (matrix, column_labels)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    rows, header = [], None
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        if skip_header:
            header = next(reader, None)
        for row in reader:
            if not any(c.strip() for c in row):
                continue
            rows.append([c.strip() for c in row])

    if not rows:
        raise ValueError("No data rows found in CSV.")

    labels = header or [f"col{i}" for i in range(len(rows[0]))]

    # Try numeric first (count matrix)
    try:
        mat = np.array([[float(c) for c in row] for row in rows])
        return mat, labels
    except ValueError:
        pass

    # String ratings matrix
    return np.array(rows), labels
