"""Cheap signals of how trustworthy a DePlot table is (for the reliability-aware gate, RQ4).

All features are in [0, 1]. They are computed from the extracted table and,
when available, the Qwen description (do the numbers agree?).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .tables import numbers_in, parse_rows, split_title, table_numbers

FEATURE_NAMES = [
    "empty",              # no usable rows
    "n_rows",             # body rows / 30, capped at 1
    "n_cols",             # modal row width / 10, capped at 1
    "numeric_frac",       # share of value cells that parse as numbers
    "shape_consistency",  # share of rows with the modal width
    "duplicate_frac",     # repeated rows (DePlot sometimes loops)
    "has_title",
    "desc_agreement",     # share of description numbers found in the table (0.5 if unknown)
]


def reliability_features(table: str, description: str | None = None) -> np.ndarray:
    title, _ = split_title(table or "")
    rows = parse_rows(table or "")
    body = rows[1:] if len(rows) > 1 else []
    if not body:
        f = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        f[0] = 1.0
        f[6] = float(bool(title))
        f[7] = 0.5
        return f
    widths = Counter(len(r) for r in rows)
    modal_width, modal_count = widths.most_common(1)[0]
    value_cells = [c for r in body for c in r[1:]]
    numeric = sum(1 for c in value_cells if numbers_in(c))
    line_counts = Counter("|".join(r) for r in body)
    duplicates = sum(n - 1 for n in line_counts.values())

    agreement = 0.5
    if description:
        desc_nums = [round(v, 1) for v in numbers_in(description) if not 1900 <= v <= 2100]
        tab_nums = {round(v, 1) for v in table_numbers(table)}
        if desc_nums:
            agreement = sum(1 for v in desc_nums if v in tab_nums) / len(desc_nums)

    return np.array([
        0.0,
        min(len(body) / 30, 1.0),
        min(modal_width / 10, 1.0),
        numeric / len(value_cells) if value_cells else 0.0,
        modal_count / len(rows),
        duplicates / len(body),
        float(bool(title)),
        agreement,
    ], dtype=np.float32)
