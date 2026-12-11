from __future__ import annotations

import csv
import json
import math
import os
import random
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

from common import ROW_FIELDS, _group, _json, _linear_fit, _quantile, _read_csv, _wilson, _write_csv
from maskom import MaskOMConfig, run_once

HERE = Path(__file__).resolve().parent

SCALES = ((40, 5_000), (60, 7_500), (80, 10_000), (120, 15_000))

SCHEDULERS = ("balanced", "fair", "greedy_fair_tie")

BASE_BUDGET = 5_000_000

FAIR_ESCALATED_BUDGET = 8_000_000

@dataclass(frozen=True)
class Trial:
    experiment: str
    setting: str
    variant: str
    scheduler: str
    seed: int
    config: MaskOMConfig
    max_evaluations: int
    m_hard: int = 0

    @property
    def key(self) -> tuple[str, str, str, str, str]:
        return (
            self.experiment,
            self.setting,
            self.variant,
            self.scheduler,
            str(self.seed),
        )

def owners_for(variant: str, k: int) -> tuple[int, ...]:
    if variant == "A":
        return (0,) * (k - 1)
    if variant == "B":
        return tuple(range(1, k))
    if variant == "C-star":
        return (0,) + (1,) * (k - 2)
    if variant == "C-pair":
        owners = [0] * (k - 1)
        for first in range(1, k - 1, 2):
            second = first + 1
            owners[first - 1] = second
            owners[second - 1] = first
        return tuple(owners)
    raise ValueError(f"unknown ownership variant: {variant}")

def build_trials(quick: bool, base_seed: int = 27_071_400) -> list[Trial]:
    trials: list[Trial] = []
    counts = {
        "V1b": 3 if quick else 30,
        "V2": 3 if quick else 30,
        "V3": 4 if quick else 50,
        "V4": 3 if quick else 30,
        "V5": 3 if quick else 30,
    }

    for ell in (8, 12, 16, 20, 24):
        config = MaskOMConfig(
            k=4,
            ell=ell,
            large_block_size=5_000,
            batch_size=1,
            weight_value=0.75 * ell + 0.5,
            independent_block_streams=True,
        )
        for offset in range(counts["V1b"]):
            trials.append(
                Trial(
                    "V1b",
                    f"ell={ell}",
                    "A",
                    "greedy_fair_tie",
                    base_seed + offset,
                    config,
                    50_000 if quick else 1_000_000,
                )
            )

    schedulers = (
        "greedy_fair_tie",
        "fair",
        "balanced",
        "minimum_guarantee",
        "seq",
    )
    for setting, k, cap in (
        ("main-k4", 4, 500_000),
        ("stress-k8", 8, 750_000),
    ):
        for variant in ("A", "B", "C-star", "C-pair"):
            config = MaskOMConfig(
                k=k,
                ell=40,
                large_block_size=5_000,
                batch_size=8,
                gate_owners=owners_for(variant, k),
                independent_block_streams=True,
            )
            for offset in range(counts["V2"]):
                for scheduler in schedulers:
                    trials.append(
                        Trial(
                            "V2",
                            setting,
                            variant,
                            scheduler,
                            base_seed + 100_000 + offset,
                            config,
                            50_000 if quick else cap,
                        )
                    )

    for m_hard in (0, 1, 2, 3, 5, 7):
        owners = tuple(
            victim if victim <= m_hard else 0 for victim in range(1, 8)
        )
        config = MaskOMConfig(
            k=8,
            ell=40,
            large_block_size=5_000,
            batch_size=8,
            gate_owners=owners,
            independent_block_streams=True,
        )
        for offset in range(counts["V3"]):
            trials.append(
                Trial(
                    "V3",
                    "dose-k8",
                    f"M={m_hard}",
                    "balanced",
                    base_seed + 200_000 + offset,
                    config,
                    50_000 if quick else 750_000,
                    m_hard,
                )
            )

    original = MaskOMConfig(
        k=4,
        ell=40,
        large_block_size=5_000,
        batch_size=8,
        independent_block_streams=True,
    )
    symmetric = MaskOMConfig(
        k=4,
        ell=40,
        large_block_size=5_000,
        batch_size=8,
        small_bit_value=original.weight,
        independent_block_streams=True,
    )
    for mode, config in (("original", original), ("symmetric", symmetric)):
        for offset in range(counts["V4"]):
            for scheduler in ("greedy_fair_tie", "balanced"):
                trials.append(
                    Trial(
                        "V4",
                        mode,
                        "A",
                        scheduler,
                        base_seed + 300_000 + offset,
                        config,
                        50_000 if quick else 500_000,
                    )
                )

    config = MaskOMConfig(
        k=4,
        ell=40,
        large_block_size=5_000,
        batch_size=8,
        gate_owners=owners_for("C-pair", 4),
        independent_block_streams=True,
    )
    for offset in range(counts["V5"]):
        for scheduler in ("fair", "seq", "defense_greedy"):
            trials.append(
                Trial(
                    "V5",
                    "cycle-k4",
                    "C-pair",
                    scheduler,
                    base_seed + 400_000 + offset,
                    config,
                    50_000 if quick else 500_000,
                )
            )
    return trials

def _run_trial(trial: Trial) -> dict[str, object]:
    result = run_once(
        trial.config,
        trial.scheduler,
        trial.seed,
        trial.max_evaluations,
    )
    config = trial.config
    return {
        "experiment": trial.experiment,
        "setting": trial.setting,
        "variant": trial.variant,
        "scheduler": trial.scheduler,
        "seed": trial.seed,
        "k": config.k,
        "ell": config.ell,
        "L": config.large_block_size,
        "b": config.batch_size,
        "kappa": config.kappa,
        "weight": config.weight,
        "small_bit_value": config.small_bit_value,
        "gate_reward": config.gate_reward,
        "owners": _json(config.owners),
        "M_hard": trial.m_hard,
        "max_evaluations": trial.max_evaluations,
        "success": int(result.success),
        "censored": int(not result.success),
        "evaluations": result.evaluations,
        "t_hit": result.t_hit if result.t_hit is not None else "",
        "normalized_fitness": f"{result.normalized_fitness:.12f}",
        "jain_index": f"{result.jain_index:.12f}",
        "ever_locked": result.ever_locked,
        "finally_locked": result.finally_locked,
        "initial_small_ones": _json(result.initial_small_ones),
        "resources": _json(result.resources),
        "tau_grab": _json(result.tau_grab),
        "tau_lock": _json(result.tau_lock),
        "tau_def": _json(result.tau_def),
        "tau_unlock": _json(result.tau_unlock),
        "lock_executor": _json(result.lock_executor),
        "om_at_lock": _json(result.om_at_lock),
        "first_gate_proposal_local_index": _json(
            result.first_gate_proposal_local_index
        ),
        "first_gate_proposal_evaluations": _json(
            result.first_gate_proposal_evaluations
        ),
        "first_service_evaluations": _json(result.first_service_evaluations),
        "prefix_service_times": _json(result.prefix_service_times),
        "gate_events": _json([asdict(event) for event in result.gate_events]),
    }

def run_trials(
    trials: Sequence[Trial], path: Path, workers: int, resume: bool = True
) -> list[dict[str, str]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_csv(path) if resume else []
    completed = {
        (
            row["experiment"],
            row["setting"],
            row["variant"],
            row["scheduler"],
            row["seed"],
        )
        for row in existing
    }
    pending = [trial for trial in trials if trial.key not in completed]
    if not pending:
        return existing

    mode = "a" if existing else "w"
    with path.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS)
        if not existing:
            writer.writeheader()

        def store(row: dict[str, object], number: int) -> None:
            writer.writerow(row)
            handle.flush()

        if workers == 1:
            for number, trial in enumerate(pending, start=1):
                store(_run_trial(trial), number)
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(_run_trial, trial): trial for trial in pending
                }
                for number, future in enumerate(as_completed(futures), start=1):
                    row = future.result()
                    store(row, number)

    rows = _read_csv(path)
    rows.sort(
        key=lambda row: (
            row["experiment"],
            row["setting"],
            row["variant"],
            row["scheduler"],
            int(row["seed"]),
        )
    )
    _write_csv(path, rows, ROW_FIELDS)
    return rows

def build_v1c_trials(
    quick: bool,
    base_seed: int = 27_071_400,
    escalated_fair_ells: Iterable[int] = (),
) -> list[Trial]:
    replicates = 2 if quick else 30
    base_budget = 1_000_000 if quick else BASE_BUDGET
    escalated = set(escalated_fair_ells)
    trials: list[Trial] = []
    for ell, large_size in SCALES:
        config = MaskOMConfig(
            k=8,
            ell=ell,
            large_block_size=large_size,
            batch_size=8,
            kappa=0.25,
            independent_block_streams=True,
        )
        for offset in range(replicates):
            for scheduler in SCHEDULERS:
                budget = (
                    FAIR_ESCALATED_BUDGET
                    if not quick and scheduler == "fair" and ell in escalated
                    else base_budget
                )
                trials.append(
                    Trial(
                        "V1c",
                        f"ell={ell},L={large_size}",
                        "A",
                        scheduler,
                        base_seed + 800_000 + offset,
                        config,
                        budget,
                    )
                )
    return trials

def _historical_v2_comparison(
    current_cells: Sequence[dict[str, object]],
) -> dict[str, object]:
    source = [
        row
        for row in _read_csv(HERE / "theory_validation_results" / "raw_runs.csv")
        if row["experiment"] == "V2"
        and row["setting"] == "stress-k8"
        and row["variant"] == "A"
        and row["scheduler"] in SCHEDULERS
    ]
    old_rates = {
        scheduler: sum(
            int(row["success"]) for row in source if row["scheduler"] == scheduler
        )
        / sum(row["scheduler"] == scheduler for row in source)
        for scheduler in SCHEDULERS
    }
    new_rates = {
        scheduler: next(
            float(cell["success_rate"])
            for cell in current_cells
            if cell["ell"] == 40 and cell["scheduler"] == scheduler
        )
        for scheduler in SCHEDULERS
    }
    return {
        "source": "theory_validation_results/raw_runs.csv, V2 A x stress-k8",
        "old_budget": 750_000,
        "old_success_rates": old_rates,
        "v1c_success_rates": new_rates,
        "note": (
            "The old independent cohort already showed balanced and greedy "
            "failures at ell=40; V-1c reproduces the same qualitative ordering."
        ),
    }

def _escape_projection() -> dict[str, object]:
    source = [
        row
        for row in _read_csv(HERE / "v2_results" / "e3_escape_runs.csv")
        if math.isclose(float(row["weight_ratio"]), 0.75)
    ]
    grouped = _group(source, lambda row: int(row["ell"]))
    points: list[dict[str, float | int]] = []
    for ell, group in sorted(grouped.items()):
        events = sum(int(row["escaped"]) for row in group)
        exposure = sum(int(row["steps"]) for row in group)
        if events:
            points.append(
                {
                    "ell": ell,
                    "barrier_width": int(group[0]["barrier_width"]),
                    "estimated_escape_time": exposure / events,
                }
            )
    slope, intercept, r2 = _linear_fit(
        [float(point["barrier_width"]) for point in points],
        [math.log(float(point["estimated_escape_time"])) for point in points],
    )
    anchor = next(point for point in points if point["ell"] == 40)
    projected: list[dict[str, object]] = []
    for ell, large_size in SCALES:
        barrier = math.ceil(0.75 * ell + 0.5) - ell // 2
        value = float(anchor["estimated_escape_time"]) * math.exp(
            slope * (barrier - int(anchor["barrier_width"]))
        )
        projected.append(
            {
                "ell": ell,
                "n": large_size + 7 * (ell + 1),
                "barrier_width": barrier,
                "projected_escape_time": value,
            }
        )
    return {
        "source": "v2_results/e3_escape_runs.csv",
        "slope_per_barrier_bit": slope,
        "fit_intercept": intercept,
        "fit_r2": r2,
        "anchor_ell": 40,
        "anchor_barrier_width": anchor["barrier_width"],
        "anchor_measured_escape_time": anchor["estimated_escape_time"],
        "points": projected,
        "note": (
            "The dashed line is an extrapolation of the measured locked-state "
            "escape law, not a direct completion-time measurement. With the "
            "escape formula it reaches about 7.9e8, not 1e13, at ell=120."
        ),
    }

def analyse_v1c(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    source = [row for row in rows if row["experiment"] == "V1c"]
    if not source:
        raise ValueError("V-1c analysis requires V-1c rows")
    grouped = _group(
        source, lambda row: (int(row["ell"]), row["scheduler"])
    )
    cells: list[dict[str, object]] = []
    for (ell, scheduler), group in sorted(grouped.items()):
        successes = [row for row in group if int(row["success"])]
        success_count = len(successes)
        low, high = _wilson(success_count, len(group))
        median_is_censored = success_count <= len(group) / 2
        capped_times = [
            int(row["t_hit"])
            if int(row["success"])
            else int(row["max_evaluations"])
            for row in group
        ]
        cells.append(
            {
                "ell": ell,
                "L": int(group[0]["L"]),
                "n": int(group[0]["n"]),
                "scheduler": scheduler,
                "runs": len(group),
                "successes": success_count,
                "success_rate": success_count / len(group),
                "wilson_low": low,
                "wilson_high": high,
                "max_evaluations": int(group[0]["max_evaluations"]),
                "median_T": (
                    statistics.median(capped_times)
                    if not median_is_censored
                    else None
                ),
                "q1_T": _quantile(capped_times, 0.25),
                "q3_T": _quantile(capped_times, 0.75),
                "median_is_right_censored": median_is_censored,
                "total_wall_seconds": sum(
                    float(row["wall_seconds"]) for row in group
                ),
            }
        )

    by_scheduler = {
        scheduler: [
            cell for cell in cells if cell["scheduler"] == scheduler
        ]
        for scheduler in SCHEDULERS
    }
    runtime_scaling: dict[str, object] = {}
    for scheduler in ("balanced", "fair"):
        scheduler_cells = by_scheduler[scheduler]
        observed_cells = [
            cell for cell in scheduler_cells if cell["median_T"] is not None
        ]
        fit = (
            _linear_fit(
                [math.log(float(cell["n"])) for cell in observed_cells],
                [math.log(float(cell["median_T"])) for cell in observed_cells],
            )
            if len(observed_cells) >= 2
            else (None, None, None)
        )
        normalized = [
            float(cell["median_T"])
            / (float(cell["n"]) * math.log(float(cell["n"])))
            for cell in observed_cells
        ]
        runtime_scaling[scheduler] = {
            "log_log_slope": fit[0],
            "log_log_intercept": fit[1],
            "r2": fit[2],
            "T_over_n_log_n": normalized,
            "normalized_max_over_min": (
                max(normalized) / min(normalized) if normalized else None
            ),
        }

    ratios: list[dict[str, object]] = []
    for ell, _ in SCALES:
        balanced = next(
            cell
            for cell in by_scheduler["balanced"]
            if cell["ell"] == ell
        )
        fair = next(
            cell for cell in by_scheduler["fair"] if cell["ell"] == ell
        )
        ratio = (
            float(fair["median_T"]) / float(balanced["median_T"])
            if fair["median_T"] is not None
            and balanced["median_T"] is not None
            else None
        )
        ratios.append(
            {
                "ell": ell,
                "fair_over_balanced_median": ratio,
                "relative_deviation_from_6": (
                    abs(ratio - 6) / 6 if ratio is not None else None
                ),
            }
        )

    greedy_cells = by_scheduler["greedy_fair_tie"]
    greedy_rates = [float(cell["success_rate"]) for cell in greedy_cells]
    mean_n = statistics.mean(float(cell["n"]) for cell in greedy_cells)
    mean_rate = statistics.mean(greedy_rates)
    trend_numerator = sum(
        (float(cell["n"]) - mean_n)
        * (float(cell["success_rate"]) - mean_rate)
        for cell in greedy_cells
    )
    trend_denominator = sum(
        (float(cell["n"]) - mean_n) ** 2 for cell in greedy_cells
    )
    greedy_trend = trend_numerator / trend_denominator

    large_success_audit: list[dict[str, object]] = []
    for row in source:
        if (
            row["scheduler"] == "greedy_fair_tie"
            and int(row["ell"]) >= 80
            and int(row["success"])
        ):
            events = json.loads(row["gate_events"])
            large_success_audit.append(
                {
                    "ell": int(row["ell"]),
                    "seed": int(row["seed"]),
                    "T_hit": int(row["t_hit"]),
                    "ever_deep_locked_gates": int(row["ever_locked"]),
                    "close_events": sum(
                        event["event"] == "close" for event in events
                    ),
                    "open_events": sum(
                        event["event"] == "open" for event in events
                    ),
                }
            )
    deep_lock_escape_completions = sum(
        audit["ever_deep_locked_gates"] > 0 for audit in large_success_audit
    )

    projection = _escape_projection()
    condition_audit = []
    for ell, large_size in SCALES:
        config = MaskOMConfig(
            k=8,
            ell=ell,
            large_block_size=large_size,
            batch_size=8,
            kappa=0.25,
        )
        condition_audit.append({"ell": ell, **config.condition_report()})
    historical = _historical_v2_comparison(cells)
    fair_escalations = sorted(
        {
            int(row["ell"])
            for row in source
            if row["scheduler"] == "fair"
            and int(row["max_evaluations"]) == FAIR_ESCALATED_BUDGET
        }
    )
    balanced_fair_complete = all(
        cell["successes"] == cell["runs"]
        for scheduler in ("balanced", "fair")
        for cell in by_scheduler[scheduler]
    )
    ratio_pass = all(
        item["relative_deviation_from_6"] is not None
        and item["relative_deviation_from_6"] < 0.30
        for item in ratios
    )
    greedy_rate_pass = all(rate <= 0.20 for rate in greedy_rates)
    greedy_trend_pass = greedy_trend <= 0
    strict_escape_prediction_pass = deep_lock_escape_completions == 0
    falsification_triggered = (
        not greedy_rate_pass or deep_lock_escape_completions > 1
    )
    balanced_medians = [
        float(cell["median_T"])
        for cell in by_scheduler["balanced"]
        if cell["median_T"] is not None
    ]
    return {
        "experiment": "V-1c",
        "runs": len(source),
        "paired_replicates_per_cell": len(source) // (len(SCALES) * len(SCHEDULERS)),
        "cells": cells,
        "runtime_scaling": runtime_scaling,
        "fair_over_balanced": ratios,
        "greedy": {
            "rates_by_ell": [
                {"ell": cell["ell"], "success_rate": cell["success_rate"]}
                for cell in greedy_cells
            ],
            "linear_rate_trend_per_n": greedy_trend,
            "large_scale_success_audit": large_success_audit,
            "large_scale_deep_lock_escape_completions": deep_lock_escape_completions,
        },
        "escape_projection": projection,
        "theory_condition_audit": condition_audit,
        "historical_v2_ell40_comparison": historical,
        "fair_budget_escalation_ells": fair_escalations,
        "budget_over_largest_balanced_median": (
            BASE_BUDGET / max(balanced_medians) if balanced_medians else None
        ),
        "criteria": {
            "balanced_and_fair_30_of_30": balanced_fair_complete,
            "fair_balanced_ratio_within_30_percent_of_6": ratio_pass,
            "greedy_each_rate_at_most_20_percent": greedy_rate_pass,
            "greedy_rate_has_no_positive_linear_trend": greedy_trend_pass,
            "no_large_scale_deep_lock_escape_completion": strict_escape_prediction_pass,
            "falsification_triggered": falsification_triggered,
        },
        "pass": (
            balanced_fair_complete
            and ratio_pass
            and greedy_rate_pass
            and greedy_trend_pass
            and not falsification_triggered
        ),
    }

def _bootstrap_median_ci(
    values: Sequence[int], seed: int, simulations: int = 10_000
) -> tuple[float, float]:
    generator = random.Random(seed)
    medians = []
    for _ in range(simulations):
        sample = sorted(generator.choice(values) for _ in values)
        medians.append(sample[(len(sample) - 1) // 2])
    return _quantile(medians, 0.025), _quantile(medians, 0.975)


def _paper_style() -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.3,
            "lines.markersize": 4.5,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )
    colors = {"balanced": "#0072B2", "fair": "#E69F00", "greedy_fair_tie": "#D55E00"}
    styles = {"balanced": ("-", "o"), "fair": ("--", "s"), "greedy_fair_tie": ("-.", "^")}
    return colors, styles


def make_v1c_plot(analysis: dict[str, object], output_dir: Path) -> None:
    mpl_dir = output_dir / ".mplconfig"
    mpl_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = output_dir / "figures"
    figures.mkdir(exist_ok=True)
    cells = analysis["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), width_ratios=(1.55, 1))
    colors = {"balanced": "#2878B5", "fair": "#F39B2F"}
    labels = {"balanced": "balanced", "fair": "fair"}
    for scheduler, marker in (("balanced", "o"), ("fair", "s")):
        points = [
            cell
            for cell in cells
            if cell["scheduler"] == scheduler and cell["median_T"] is not None
        ]
        if not points:
            continue
        medians = [float(cell["median_T"]) for cell in points]
        axes[0].errorbar(
            [cell["n"] for cell in points],
            medians,
            yerr=[
                [median - float(cell["q1_T"]) for median, cell in zip(medians, points)],
                [float(cell["q3_T"]) - median for median, cell in zip(medians, points)],
            ],
            marker=marker,
            capsize=3,
            color=colors[scheduler],
            label=f"{labels[scheduler]} median (IQR)",
        )

    balanced_censored = [
        cell
        for cell in cells
        if cell["scheduler"] == "balanced"
        and cell["median_is_right_censored"]
    ]
    axes[0].scatter(
        [float(cell["n"]) * 0.985 for cell in balanced_censored],
        [BASE_BUDGET] * len(balanced_censored),
        marker="X",
        s=55,
        facecolors="none",
        edgecolors=colors["balanced"],
        linewidths=1.5,
        label="balanced median right-censored",
        zorder=5,
    )
    for cell in balanced_censored:
        axes[0].annotate(
            f"bal {cell['successes']}/{cell['runs']}",
            (float(cell["n"]) * 0.985, BASE_BUDGET),
            xytext=(0, -12),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=6.5,
            color=colors["balanced"],
        )

    greedy = [cell for cell in cells if cell["scheduler"] == "greedy_fair_tie"]
    axes[0].scatter(
        [float(cell["n"]) * 1.015 for cell in greedy],
        [BASE_BUDGET] * len(greedy),
        marker="^",
        s=65,
        color="#C82423",
        label="greedy median right-censored",
        zorder=4,
    )
    for cell in greedy:
        axes[0].annotate(
            f"greedy {cell['successes']}/{cell['runs']}",
            (float(cell["n"]) * 1.015, BASE_BUDGET),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=6.5,
            color="#A11B1B",
        )
    axes[0].axhline(
        BASE_BUDGET,
        color="#C82423",
        linestyle=":",
        linewidth=1.2,
        label="5M base ceiling (balanced/greedy)",
    )
    projection = analysis["escape_projection"]
    projected = projection["points"]
    axes[0].plot(
        [point["n"] for point in projected],
        [point["projected_escape_time"] for point in projected],
        "--",
        color="#6F4C9B",
        linewidth=1.7,
        label="E-3 escape projection (not direct runs)",
    )
    last = projected[-1]
    axes[0].annotate(
        f"≈{last['projected_escape_time']:.1e}",
        (last["n"], last["projected_escape_time"]),
        xytext=(-4, 5),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color="#6F4C9B",
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set(
        xlabel="problem size n (log scale)",
        ylabel="evaluations (log scale)",
        title="Finite-scale completion under a fixed budget",
    )
    axes[0].set_xticks(
        [point["n"] for point in projected],
        [f"{point['n'] / 1000:.1f}k" for point in projected],
    )
    axes[0].legend(fontsize=7, loc="upper left")
    axes[0].grid(alpha=0.2, which="both")

    for scheduler, marker, color in (
        ("balanced", "o", colors["balanced"]),
        ("fair", "s", colors["fair"]),
        ("greedy_fair_tie", "^", "#C82423"),
    ):
        points = [cell for cell in cells if cell["scheduler"] == scheduler]
        axes[1].plot(
            [cell["n"] for cell in points],
            [cell["success_rate"] for cell in points],
            marker=marker,
            color=color,
            label="greedy" if scheduler == "greedy_fair_tie" else scheduler,
        )
    axes[1].axhline(0.2, color="gray", linestyle=":", linewidth=1, label="20% criterion")
    axes[1].set_xscale("log")
    axes[1].set(
        xlabel="problem size n (log scale)",
        ylabel="completion rate within registered cap",
        ylim=(-0.04, 1.05),
        title="Completion probability",
    )
    axes[1].set_xticks(
        [point["n"] for point in projected],
        [f"{point['n'] / 1000:.1f}k" for point in projected],
    )
    axes[1].legend(fontsize=8, loc="center right")
    axes[1].grid(alpha=0.2)
    fig.text(
        0.5,
        -0.01,
        "Dashed projection: E-3 slope anchored at ell=40, not direct completion-time data. Fair ell=40/60/80 rerun at 8M by the registered rule.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(figures / "v1c_budget_ceiling.png", bbox_inches="tight")
    plt.close(fig)

def analyse_old_v1c(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    source = [row for row in rows if row["experiment"] == "V1c"]
    cells = []
    for (ell, scheduler), group in sorted(
        _group(source, lambda row: (int(row["ell"]), row["scheduler"])).items()
    ):
        successes = sum(
            bool(row["t_hit"]) and int(row["t_hit"]) <= BASE_BUDGET for row in group
        )
        low, high = _wilson(successes, len(group))
        cells.append(
            {
                "ell": ell,
                "n": int(group[0]["n"]),
                "scheduler": scheduler,
                "runs": len(group),
                "successes_at_5m": successes,
                "success_rate_at_5m": successes / len(group),
                "wilson_low": low,
                "wilson_high": high,
            }
        )
    censored = [
        row for row in source if not row["t_hit"] or int(row["t_hit"]) > BASE_BUDGET
    ]
    greedy_successes = [
        row
        for row in source
        if row["scheduler"] == "greedy_fair_tie"
        and row["t_hit"]
        and int(row["t_hit"]) <= BASE_BUDGET
    ]
    return {
        "common_budget": BASE_BUDGET,
        "cells": cells,
        "censored_runs": len(censored),
        "censored_with_deep_lock": sum(int(row["ever_locked"]) > 0 for row in censored),
        "censored_by_scheduler": {
            scheduler: sum(row["scheduler"] == scheduler for row in censored)
            for scheduler in SCHEDULERS
        },
        "greedy_successes": len(greedy_successes),
        "greedy_successes_zero_close": sum(
            not any(event["event"] == "close" for event in json.loads(row["gate_events"]))
            for row in greedy_successes
        ),
        "greedy_zero_close_by_ell": {
            str(ell): sum(
                int(row["ell"]) == ell
                and not any(
                    event["event"] == "close"
                    for event in json.loads(row["gate_events"])
                )
                for row in greedy_successes
            )
            for ell, _ in ((40, 5_000), *SCALES)
        },
    }


def analyse_v1c_prime(
    rows: Sequence[dict[str, str]], old_rows: Sequence[dict[str, str]]
) -> dict[str, object]:
    source = [row for row in rows if row["experiment"] == "V1c-prime"]
    if not source:
        raise ValueError("V-1c-prime analysis requires raw rows")
    grouped = _group(source, lambda row: (int(row["ell"]), row["scheduler"]))
    cells: list[dict[str, object]] = []
    for (ell, scheduler), group in sorted(grouped.items()):
        successes = sum(int(row["success"]) for row in group)
        low, high = _wilson(successes, len(group))
        median_censored = successes <= len(group) / 2
        capped = sorted(
            int(row["t_hit"]) if int(row["success"]) else int(row["max_evaluations"])
            for row in group
        )
        # Censoring-aware 50% completion quantile (lower median): always an
        # attained completion time when more than half completed. A plain
        # even-sample median would average the 15th/16th values across the
        # restart gap -- a time at which no run ever completed.
        median = capped[(len(capped) - 1) // 2] if not median_censored else None
        ci = (
            _bootstrap_median_ci(capped, 91_000 + 100 * ell + SCHEDULERS.index(scheduler))
            if median is not None
            else (None, None)
        )
        cells.append(
            {
                "ell": ell,
                "L": int(group[0]["L"]),
                "n": int(group[0]["n"]),
                "b": int(group[0]["b"]),
                "scheduler": scheduler,
                "runs": len(group),
                "successes": successes,
                "success_rate": successes / len(group),
                "wilson_low": low,
                "wilson_high": high,
                "max_evaluations": int(group[0]["max_evaluations"]),
                "restart_interval": int(group[0]["restart_interval"]),
                "median_T": median,
                "median_ci_low": ci[0],
                "median_ci_high": ci[1],
                "median_is_right_censored": median_censored,
                "median_epoch_index_successes": (
                    statistics.median(
                        int(row["epoch_index"]) for row in group if row["epoch_index"]
                    )
                    if successes
                    else None
                ),
                "total_wall_seconds": sum(float(row["wall_seconds"]) for row in group),
            }
        )
    by_scheduler = {
        scheduler: [cell for cell in cells if cell["scheduler"] == scheduler]
        for scheduler in SCHEDULERS
    }
    scaling: dict[str, object] = {}
    for scheduler in ("balanced", "fair"):
        observed = [cell for cell in by_scheduler[scheduler] if cell["median_T"] is not None]
        if len(observed) >= 2:
            slope, intercept, r2 = _linear_fit(
                [math.log(float(cell["n"])) for cell in observed],
                [math.log(float(cell["median_T"])) for cell in observed],
            )
        else:
            slope, intercept, r2 = None, None, None
        scaling[scheduler] = {"log_log_slope": slope, "intercept": intercept, "r2": r2}
    ratios = []
    for ell, _ in SCALES:
        balanced = next(cell for cell in by_scheduler["balanced"] if cell["ell"] == ell)
        fair = next(cell for cell in by_scheduler["fair"] if cell["ell"] == ell)
        ratio = (
            float(fair["median_T"]) / float(balanced["median_T"])
            if fair["median_T"] is not None and balanced["median_T"] is not None
            else None
        )
        # Paired-seed estimator: seeds are paired by design, so the per-seed
        # ratio fair/balanced cancels shared instance difficulty; the marginal
        # ratio inherits the restart-gap skew of each marginal distribution.
        fair_by_seed = {
            int(row["seed"]): int(row["t_hit"])
            for row in source
            if row["scheduler"] == "fair" and int(row["ell"]) == ell and int(row["success"])
        }
        bal_by_seed = {
            int(row["seed"]): int(row["t_hit"])
            for row in source
            if row["scheduler"] == "balanced" and int(row["ell"]) == ell and int(row["success"])
        }
        paired = sorted(
            fair_by_seed[seed] / bal_by_seed[seed]
            for seed in fair_by_seed.keys() & bal_by_seed.keys()
        )
        paired_median = paired[(len(paired) - 1) // 2] if paired else None
        ratios.append(
            {
                "ell": ell,
                "fair_over_balanced_median": ratio,
                "fair_over_balanced_paired_median": paired_median,
                "paired_seed_count": len(paired),
            }
        )
    greedy_cells = by_scheduler["greedy_fair_tie"]
    greedy_rates = [float(cell["success_rate"]) for cell in greedy_cells]
    greedy_successes = [row for row in source if row["scheduler"] == "greedy_fair_tie" and int(row["success"])]
    successful_with_close = [
        {"ell": int(row["ell"]), "seed": int(row["seed"]), "close_events": int(row["successful_epoch_close_events"])}
        for row in greedy_successes
        if int(row["successful_epoch_close_events"]) > 0
    ]
    successful_after_deep_lock = [
        {"ell": int(row["ell"]), "seed": int(row["seed"])}
        for row in greedy_successes
        if int(row["successful_epoch_ever_locked"]) > 0
    ]
    mean_n = statistics.mean(float(cell["n"]) for cell in greedy_cells)
    mean_rate = statistics.mean(greedy_rates)
    trend = sum(
        (float(cell["n"]) - mean_n) * (float(cell["success_rate"]) - mean_rate)
        for cell in greedy_cells
    ) / sum((float(cell["n"]) - mean_n) ** 2 for cell in greedy_cells)
    strict_decrease = all(left > right for left, right in zip(greedy_rates, greedy_rates[1:]))
    large_rates_pass = all(
        float(cell["success_rate"]) <= 0.20 for cell in greedy_cells if int(cell["ell"]) >= 80
    )
    balanced_counts_pass = all(int(cell["successes"]) >= 29 for cell in by_scheduler["balanced"])
    fair_counts_pass = all(int(cell["successes"]) >= 29 for cell in by_scheduler["fair"])
    ratio_pass = all(
        item["fair_over_balanced_median"] is not None
        and 4 <= float(item["fair_over_balanced_median"]) <= 8
        for item in ratios
    )
    bal_failure_line = any(int(cell["successes"]) < 25 for cell in by_scheduler["balanced"])
    greedy_failure_line = trend > 0 or any(
        float(cell["success_rate"]) > 0.30 for cell in greedy_cells if int(cell["ell"]) >= 80
    )
    projection = _escape_projection()
    projection["points"] = [point for point in projection["points"] if int(point["ell"]) in {60, 80, 120}]
    old_audit = analyse_old_v1c(old_rows)
    criteria = {
        "balanced_each_at_least_29_of_30": balanced_counts_pass,
        "fair_each_at_least_29_of_30": fair_counts_pass,
        "fair_balanced_ratio_each_between_4_and_8": ratio_pass,
        "greedy_success_rate_strictly_decreases": strict_decrease,
        "greedy_ell_80_120_at_most_20_percent": large_rates_pass,
        "all_greedy_successful_epochs_have_zero_close_events": not successful_with_close,
        "no_greedy_deep_lock_escape_completion": not successful_after_deep_lock,
        "balanced_failure_line_triggered": bal_failure_line,
        "greedy_failure_line_triggered": greedy_failure_line,
    }
    return {
        "experiment": "V-1c-prime",
        "runs": len(source),
        "cells": cells,
        "runtime_scaling": scaling,
        "fair_over_balanced": ratios,
        "greedy": {
            "rates_by_ell": [
                {"ell": cell["ell"], "success_rate": cell["success_rate"]}
                for cell in greedy_cells
            ],
            "linear_rate_trend_per_n": trend,
            "successful_runs": len(greedy_successes),
            "successful_epochs_with_close_events": successful_with_close,
            "deep_lock_escape_completions": successful_after_deep_lock,
        },
        "escape_projection": projection,
        "escalated_cells": sorted(
            {
                (int(row["ell"]), row["scheduler"])
                for row in source
                if int(row["max_evaluations"]) == FAIR_ESCALATED_BUDGET
            }
        ),
        "criteria": criteria,
        "pass": (
            balanced_counts_pass
            and fair_counts_pass
            and ratio_pass
            and strict_decrease
            and large_rates_pass
            and not successful_with_close
            and not successful_after_deep_lock
            and not bal_failure_line
            and not greedy_failure_line
        ),
        "old_v1c_appendix_audit": old_audit,
    }

def make_prime_figure(analysis: dict[str, object], output_dir: Path) -> None:
    mpl_dir = output_dir / ".mplconfig"
    mpl_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors, styles = _paper_style()
    labels = {"balanced": "Balanced", "fair": "Round robin", "greedy_fair_tie": "Greedy"}
    figures = output_dir / "figures"
    figures.mkdir(exist_ok=True)
    cells = analysis["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.35), gridspec_kw={"width_ratios": (1.55, 1)})
    for scheduler in SCHEDULERS:
        points = [cell for cell in cells if cell["scheduler"] == scheduler]
        line, marker = styles[scheduler]
        axes[0].plot(
            [], [], color=colors[scheduler], linestyle=line, marker=marker, label=labels[scheduler]
        )
        observed = [cell for cell in points if not cell["median_is_right_censored"]]
        if observed:
            medians = [float(cell["median_T"]) for cell in observed]
            axes[0].errorbar(
                [cell["n"] for cell in observed],
                medians,
                yerr=[
                    [median - float(cell["median_ci_low"]) for median, cell in zip(medians, observed)],
                    [float(cell["median_ci_high"]) - median for median, cell in zip(medians, observed)],
                ],
                color=colors[scheduler],
                linestyle=line,
                marker=marker,
                capsize=2,
            )
        censored = [cell for cell in points if cell["median_is_right_censored"]]
        for cell in censored:
            cap = int(cell["max_evaluations"])
            axes[0].scatter(
                [cell["n"]], [cap], marker=marker, facecolors="none", edgecolors=colors[scheduler], s=28, zorder=5
            )
            axes[0].annotate(
                "",
                xy=(cell["n"], cap * 1.28),
                xytext=(cell["n"], cap * 1.03),
                arrowprops={"arrowstyle": "-|>", "color": colors[scheduler], "lw": 0.8},
            )
            axes[0].text(
                cell["n"],
                cap * 1.36,
                r"$\uparrow$",
                color=colors[scheduler],
                ha="center",
                va="bottom",
                fontsize=8,
            )
            axes[0].annotate(
                f"{cell['successes']}/{cell['runs']}",
                (cell["n"], cap),
                xytext=(0, -12),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
    axes[0].axhline(BASE_BUDGET, color="0.45", lw=0.8)
    axes[0].text(15_500, BASE_BUDGET * 1.06, "budget", color="0.35", ha="right", fontsize=7)
    projected = analysis["escape_projection"]["points"]
    axes[0].plot(
        [point["n"] for point in projected],
        [point["projected_escape_time"] for point in projected],
        color="black",
        linestyle="--",
        linewidth=0.9,
    )
    axes[0].annotate(
        "projection from measured escape law",
        xy=(10_567, 2.44e6),
        xytext=(11_150, 1.8e7),
        arrowprops={"arrowstyle": "-", "color": "black", "lw": 0.6},
        fontsize=7,
        ha="center",
    )
    axes[0].annotate(
        r"$7.9\times10^8$",
        (15_847, 7.93e8),
        xytext=(-3, -3),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=7,
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"problem size $n$")
    axes[0].set_ylabel(r"median $T$ (evaluations)")
    axes[0].set_xticks(
        [point["n"] for point in projected],
        [f"{point['n'] / 1000:.1f}k" for point in projected],
    )
    from matplotlib.ticker import NullFormatter

    axes[0].xaxis.set_minor_formatter(NullFormatter())
    axes[0].legend(loc="upper left", ncol=1)

    for scheduler in SCHEDULERS:
        points = [cell for cell in cells if cell["scheduler"] == scheduler]
        values = [float(cell["success_rate"]) for cell in points]
        line, marker = styles[scheduler]
        axes[1].errorbar(
            [cell["n"] for cell in points],
            values,
            yerr=[
                [max(0.0, value - float(cell["wilson_low"])) for value, cell in zip(values, points)],
                [max(0.0, float(cell["wilson_high"]) - value) for value, cell in zip(values, points)],
            ],
            color=colors[scheduler],
            linestyle=line,
            marker=marker,
            capsize=2,
            label=labels[scheduler],
        )
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"problem size $n$")
    axes[1].set_ylabel("success rate")
    axes[1].set_ylim(-0.04, 1.08)
    axes[1].set_xticks(
        [point["n"] for point in projected],
        [f"{point['n'] / 1000:.1f}k" for point in projected],
    )
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    for axis, label in zip(axes, ("(a)", "(b)")):
        axis.text(0.02, 0.03, label, transform=axis.transAxes, fontsize=8)
        axis.grid(alpha=0.18, linewidth=0.4)
    fig.tight_layout(w_pad=1.1)
    for suffix in ("pdf", "png"):
        fig.savefig(figures / f"v1c_prime_budget_ceiling.{suffix}", dpi=300 if suffix == "png" else None)
    plt.close(fig)

def make_old_negative_figure(analysis: dict[str, object], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors, _ = _paper_style()
    old = analysis["old_v1c_appendix_audit"]
    cells = old["cells"]
    figures = output_dir / "figures"
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.15))
    sizes = sorted({int(cell["n"]) for cell in cells})
    width = 0.22
    x = list(range(len(sizes)))
    for index, scheduler in enumerate(SCHEDULERS):
        points = [cell for cell in cells if cell["scheduler"] == scheduler]
        values = [float(cell["success_rate_at_5m"]) for cell in points]
        positions = [value + (index - 1) * width for value in x]
        axes[0].bar(
            positions,
            values,
            width,
            color=colors[scheduler],
            alpha=0.82,
            edgecolor="black",
            linewidth=0.35,
            hatch={
                "balanced": "",
                "fair": "//",
                "greedy_fair_tie": "xx",
            }[scheduler],
            label={"balanced": "Balanced", "fair": "Round robin", "greedy_fair_tie": "Greedy"}[scheduler],
        )
        axes[0].errorbar(
            positions,
            values,
            yerr=[
                [max(0.0, value - float(cell["wilson_low"])) for value, cell in zip(values, points)],
                [max(0.0, float(cell["wilson_high"]) - value) for value, cell in zip(values, points)],
            ],
            fmt="none",
            color="black",
            lw=0.7,
            capsize=1.5,
        )
    axes[0].set_xticks(x, [f"{value / 1000:.1f}k" for value in sizes], rotation=25)
    axes[0].set_xlabel(r"problem size $n$")
    axes[0].set_ylabel("success rate at 5M")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=3,
        columnspacing=0.8,
        handletextpad=0.4,
    )

    censored = old["censored_by_scheduler"]
    heights = [int(censored[scheduler]) for scheduler in SCHEDULERS]
    axes[1].bar(range(3), heights, color=[colors[scheduler] for scheduler in SCHEDULERS], alpha=0.82)
    axes[1].scatter(range(3), heights, marker="x", color="black", s=20)
    axes[1].set_xticks(range(3), ["Balanced", "Round\nrobin", "Greedy"])
    axes[1].set_ylabel("censored runs")
    axes[1].text(1, max(heights) * 0.60, "146/146\nhad a deep lock", ha="center", fontsize=7)
    axes[1].text(
        0.5,
        0.96,
        r"$\times$ deep-lock subset",
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontsize=7,
    )

    zero_close = old["greedy_zero_close_by_ell"]
    ell_values = (40, 60, 80, 120)
    values = [int(zero_close[str(ell)]) for ell in ell_values]
    axes[2].bar(range(4), values, color=colors["greedy_fair_tie"], alpha=0.82)
    axes[2].set_xticks(range(4), [str(ell) for ell in ell_values])
    axes[2].set_xlabel(r"block length $\ell$")
    axes[2].set_ylabel("successful greedy runs\nwith zero gate closures")
    axes[2].text(1.5, max(values) * 0.80, "48/48 successes:\nzero gate closures", ha="center", fontsize=7)
    for axis, label in zip(axes, ("(a)", "(b)", "(c)")):
        axis.text(0.02, 0.95, label, transform=axis.transAxes, va="top", fontsize=8)
        axis.grid(axis="y", alpha=0.15, linewidth=0.4)
    fig.tight_layout(w_pad=0.9)
    for suffix in ("pdf", "png"):
        fig.savefig(figures / f"v1c_honest_negative.{suffix}", dpi=300 if suffix == "png" else None)
    plt.close(fig)
