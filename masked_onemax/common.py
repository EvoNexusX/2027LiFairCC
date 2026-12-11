from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

ROW_FIELDS = (
    "experiment",
    "setting",
    "variant",
    "scheduler",
    "seed",
    "k",
    "ell",
    "L",
    "b",
    "kappa",
    "weight",
    "small_bit_value",
    "gate_reward",
    "owners",
    "M_hard",
    "max_evaluations",
    "success",
    "censored",
    "evaluations",
    "t_hit",
    "normalized_fitness",
    "jain_index",
    "ever_locked",
    "finally_locked",
    "initial_small_ones",
    "resources",
    "tau_grab",
    "tau_lock",
    "tau_def",
    "tau_unlock",
    "lock_executor",
    "om_at_lock",
    "first_gate_proposal_local_index",
    "first_gate_proposal_evaluations",
    "first_service_evaluations",
    "prefix_service_times",
    "gate_events",
)

RUN_FIELDS = [
    "experiment",
    "setting",
    "mode",
    "strategy",
    "seed",
    "k",
    "ell",
    "L",
    "b",
    "kappa",
    "weight",
    "weight_ratio",
    "lambda_value",
    "ucb_coefficient",
    "max_evaluations",
    "restart_interval",
    "success",
    "evaluations",
    "epoch_count",
    "successful_epoch_evaluations",
    "normalized_fitness",
    "jain_index",
    "ever_locked",
    "finally_locked",
    "small_max_starvation_evaluations",
    "small_max_starvation_batches",
    "resources",
    "t_hit",
    "tau_grab",
    "tau_lock",
    "tau_def",
    "tau_unlock",
]

def _discrete_ks(values: Sequence[int], p: float) -> float:
    counts = Counter(values)
    n = len(values)
    statistic = 0.0
    cumulative = 0
    for value in sorted(counts):
        empirical_before = cumulative / n
        model_before = 1 - (1 - p) ** (value - 1)
        cumulative += counts[value]
        empirical_at = cumulative / n
        model_at = 1 - (1 - p) ** value
        statistic = max(
            statistic,
            abs(empirical_before - model_before),
            abs(empirical_at - model_at),
        )
    return statistic

def _bootstrap_geometric_ks(
    size: int, p: float, observed: float, simulations: int, seed: int
) -> float:
    rng = random.Random(seed)
    exceed = 0
    log_survival = math.log1p(-p)
    for _ in range(simulations):
        sample = [
            max(1, math.ceil(math.log1p(-rng.random()) / log_survival))
            for _ in range(size)
        ]
        exceed += _discrete_ks(sample, p) >= observed
    return (exceed + 1) / (simulations + 1)

def _linear_fit(x_values: Sequence[float], y_values: Sequence[float]) -> tuple[float, float, float]:
    if len(x_values) < 2:
        return math.nan, math.nan, math.nan
    x_mean = statistics.mean(x_values)
    y_mean = statistics.mean(y_values)
    denominator = sum((value - x_mean) ** 2 for value in x_values)
    slope = sum(
        (x - x_mean) * (y - y_mean) for x, y in zip(x_values, y_values)
    ) / denominator
    intercept = y_mean - slope * x_mean
    fitted = [intercept + slope * value for value in x_values]
    total = sum((value - y_mean) ** 2 for value in y_values)
    residual = sum((actual - estimate) ** 2 for actual, estimate in zip(y_values, fitted))
    r2 = 1 - residual / total if total else 1.0
    return slope, intercept, r2

def _wilson(successes: int, total: int) -> tuple[float, float]:
    z = 1.959963984540054
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total**2)) / denominator
    return center - half, center + half

def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _decode(row: dict[str, str], field: str):
    return json.loads(row[field])

def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

def _write_csv(path: Path, rows: Iterable[dict[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def _quantile(values: Sequence[int], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("quantile requires at least one value")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction

def _group(values: Iterable, key):
    groups = defaultdict(list)
    for value in values:
        groups[key(value)].append(value)
    return groups
