from __future__ import annotations

import statistics
from typing import Sequence

def _wilcoxon_greater(left: Sequence[float], right: Sequence[float]) -> dict[str, object]:
    if len(left) != len(right):
        raise ValueError("paired Wilcoxon inputs differ in length")
    differences = [a - b for a, b in zip(left, right)]
    nonzero = [value for value in differences if abs(value) > 1e-12]
    if not nonzero:
        return {
            "n_pairs": len(differences),
            "n_nonzero": 0,
            "statistic": 0.0,
            "p_one_sided": 1.0,
            "median_difference": 0.0,
            "positive": 0,
            "negative": 0,
            "note": "all-zero-differences",
        }
    from scipy.stats import wilcoxon

    result = wilcoxon(left, right, alternative="greater", zero_method="wilcox")
    return {
        "n_pairs": len(differences),
        "n_nonzero": len(nonzero),
        "statistic": float(result.statistic),
        "p_one_sided": float(result.pvalue),
        "median_difference": statistics.median(differences),
        "positive": sum(value > 1e-12 for value in differences),
        "negative": sum(value < -1e-12 for value in differences),
        "note": None,
    }

def _holm_adjust(p_values: Sequence[float]) -> list[float]:

    count = len(p_values)
    ordered = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [1.0] * count
    running = 0.0
    for rank, index in enumerate(ordered):
        candidate = min(1.0, (count - rank) * p_values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted
