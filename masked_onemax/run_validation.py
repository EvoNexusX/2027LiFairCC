from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
from typing import Iterable, Sequence
from common import _bootstrap_geometric_ks, _decode, _discrete_ks, _group, _linear_fit, _read_csv, _wilson, _write_csv
from trials import build_trials, run_trials


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "theory_validation_results"


def analyse(rows: Sequence[dict[str, str]], output_dir: Path) -> dict[str, object]:
    analysis: dict[str, object] = {
        "V1": _analyse_v1(rows),
        "V2": _analyse_v2(rows),
        "V3": _analyse_v3(rows),
        "V4": _analyse_v4(rows),
        "V5": _analyse_v5(rows),
        "V6": _analyse_v6(rows),
    }
    with (output_dir / "analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(analysis, handle, ensure_ascii=False, indent=2, allow_nan=False)
    summary_rows = _summary_rows(rows)
    _write_csv(
        output_dir / "summary.csv",
        summary_rows,
        (
            "experiment",
            "setting",
            "variant",
            "scheduler",
            "runs",
            "successes",
            "success_rate",
            "wilson_low",
            "wilson_high",
            "median_evaluations",
            "door_close_rate",
            "deep_lock_rate",
        ),
    )
    _make_plots(rows, analysis, output_dir)
    return analysis


def _analyse_v1(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    source = HERE / "v2_results" / "e2_scale_runs.csv"
    old = _read_csv(source)
    medians: dict[str, list[dict[str, float]]] = {"fair": [], "balanced": []}
    for strategy in medians:
        groups: dict[int, list[int]] = defaultdict(list)
        for row in old:
            if row["strategy"] == strategy and int(row["success"]):
                groups[int(row["L"])].append(int(row["t_hit"]))
        for large_size, values in sorted(groups.items()):
            n = large_size + 3 * 41
            medians[strategy].append(
                {"L": large_size, "n": n, "median_T": statistics.median(values)}
            )
    scaling: dict[str, object] = {}
    for strategy, values in medians.items():
        slope, intercept, r2 = _linear_fit(
            [math.log(item["n"]) for item in values],
            [math.log(item["median_T"]) for item in values],
        )
        scaling[strategy] = {
            "points": values,
            "slope": slope,
            "intercept": intercept,
            "r2": r2,
            "slope_pass": 0.9 <= slope <= 1.2,
        }
    fair_by_l = {item["L"]: item["median_T"] for item in medians["fair"]}
    bal_by_l = {item["L"]: item["median_T"] for item in medians["balanced"]}
    ratios = [fair_by_l[size] / bal_by_l[size] for size in sorted(fair_by_l)]
    predicted = 4 * (1 - 0.25)
    gap_pass = max(abs(value / predicted - 1) for value in ratios) < 0.2

    new_rows = [row for row in rows if row["experiment"] == "V1b"]
    ell_points: list[dict[str, float]] = []
    for ell, group in _group(new_rows, lambda row: int(row["ell"])).items():
        observed = [int(row["t_hit"] or row["max_evaluations"]) for row in group]
        ell_points.append(
            {
                "ell": ell,
                "median_T_or_cap": statistics.median(observed),
                "censor_rate": sum(int(row["censored"]) for row in group)
                / len(group),
            }
        )
    ell_points.sort(key=lambda item: item["ell"])
    slope, intercept, r2 = _linear_fit(
        [item["ell"] for item in ell_points],
        [math.log(item["median_T_or_cap"]) for item in ell_points],
    )
    barrier_pass = r2 >= 0.95 and 0.098 <= slope <= 0.182
    return {
        "n_scaling": {
            "source": str(source.relative_to(HERE)),
            "strategies": scaling,
            "fair_over_balanced": ratios,
            "predicted_gap": predicted,
            "gap_pass": gap_pass,
            "overall_pass": all(
                value["slope_pass"] for value in scaling.values()  # type: ignore[union-attr]
            )
            and gap_pass,
        },
        "barrier_scaling": {
            "points": ell_points,
            "slope": slope,
            "intercept": intercept,
            "r2": r2,
            "pass": barrier_pass,
            "note": "Uses fair-tie contribution greedy; censored medians use the cap.",
        },
    }


def _analyse_v2(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    v2 = [row for row in rows if row["experiment"] == "V2"]
    cells = _cell_summaries(v2)
    ordinary = (
        "greedy_fair_tie",
        "fair",
        "balanced",
        "minimum_guarantee",
    )
    disagreements = 0
    comparable = 0
    by_key = {
        (row["setting"], row["scheduler"], int(row["seed"])): row
        for row in v2
        if row["variant"] == "B" and row["scheduler"] in ordinary
    }
    settings = sorted({row["setting"] for row in v2})
    for setting in settings:
        seeds = sorted(
            {
                int(row["seed"])
                for row in v2
                if row["setting"] == setting and row["variant"] == "B"
            }
        )
        for seed in seeds:
            scheduler_rows = [by_key.get((setting, scheduler, seed)) for scheduler in ordinary]
            if any(row is None for row in scheduler_rows):
                continue
            decoded = [_early_deep_vector(row) for row in scheduler_rows if row]
            for victim in range(len(decoded[0])):
                values = [item[victim] for item in decoded]
                if all(value is not None for value in values):
                    comparable += 1
                    disagreements += int(len(set(values)) != 1)

    seq_rates: dict[str, float] = {}
    for setting in settings:
        group = [
            row
            for row in v2
            if row["setting"] == setting
            and row["variant"] == "C-star"
            and row["scheduler"] == "seq"
        ]
        seq_rates[setting] = _rate(group)

    exposure: list[dict[str, object]] = []
    for row in v2:
        if row["variant"] != "C-star" or row["scheduler"] == "seq":
            continue
        owners = _decode(row, "owners")
        initial = _decode(row, "initial_small_ones")
        service = _decode(row, "prefix_service_times")
        events = _decode(row, "gate_events")
        ell = int(row["ell"])
        h = math.floor(0.2 * ell)
        for victim in range(1, int(row["k"])):
            owner = owners[victim - 1]
            if owner == 0 or len(service[victim]) < h:
                continue
            victim_time = service[victim][h - 1]
            q = sum(time <= victim_time for time in service[owner])
            owner_size = ell + owners.count(owner)
            theoretical = 1 - (1 - 1 / owner_size) ** q
            closed = any(
                event["event"] == "close"
                and event["victim"] == victim
                and event["evaluations"] <= victim_time
                for event in events
            )
            exposure.append(
                {
                    "setting": row["setting"],
                    "scheduler": row["scheduler"],
                    "good_initial": initial[victim - 1] <= ell / 2 + ell / 32,
                    "q": q,
                    "theoretical_reference": theoretical,
                    "closed": closed,
                }
            )
    exposure_summary: dict[str, dict[str, float]] = {}
    for key, group in _group(
        exposure, lambda item: f"{item['setting']}|{item['scheduler']}"
    ).items():
        good = [item for item in group if item["good_initial"]]
        exposure_summary[key] = {
            "edges": len(good),
            "mean_q": _mean(float(item["q"]) for item in good),
            "mean_theoretical_reference": _mean(
                float(item["theoretical_reference"]) for item in good
            ),
            "observed_close_rate_before_h": _mean(
                float(bool(item["closed"])) for item in good
            ),
        }
    return {
        "cells": cells,
        "B_local_clock_invariance": {
            "comparable_block_windows": comparable,
            "disagreements": disagreements,
            "pass": comparable > 0 and disagreements == 0,
        },
        "C_star_SEQ_success_rate": seq_rates,
        "C_star_SEQ_target_pass": all(rate >= 0.9 for rate in seq_rates.values()),
        "D_double_prime_exposure": exposure_summary,
    }


def _analyse_v3(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    v3 = [row for row in rows if row["experiment"] == "V3"]
    points: list[dict[str, float]] = []
    for m_hard, group in _group(v3, lambda row: int(row["M_hard"])).items():
        successes = sum(int(row["success"]) for row in group)
        observed = successes / len(group)
        fitted = observed if successes else 0.5 / (len(group) + 1)
        points.append(
            {
                "M_hard": m_hard,
                "runs": len(group),
                "successes": successes,
                "success_rate": observed,
                "rate_for_log_fit": fitted,
            }
        )
    points.sort(key=lambda item: item["M_hard"])
    slope, intercept, r2 = _linear_fit(
        [item["M_hard"] for item in points],
        [math.log(item["rate_for_log_fit"]) for item in points],
    )
    ell = 40
    m = math.floor(0.09 * ell)
    c_ell = 1 - (ell / (ell + 1)) ** m
    for item in points:
        item["theory_main_term"] = (1 - c_ell) ** item["M_hard"]
    linearity_pass = r2 >= 0.9
    slope_pass = math.log(0.4) <= slope <= math.log(0.65)
    return {
        "points": points,
        "slope": slope,
        "intercept": intercept,
        "r2": r2,
        "c_ell": c_ell,
        "linearity_pass": linearity_pass,
        "heuristic_slope_pass": slope_pass,
        "pass": linearity_pass and slope_pass,
        "zero_cell_correction": "0.5/(n+1), only if a cell has zero successes",
    }


def _analyse_v4(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    v4 = [row for row in rows if row["experiment"] == "V4"]
    rates: dict[str, float] = {}
    for key, group in _group(
        v4, lambda row: f"{row['setting']}|{row['scheduler']}"
    ).items():
        rates[key] = _rate(group)
    original = rates.get("original|greedy_fair_tie", math.nan)
    symmetric = rates.get("symmetric|greedy_fair_tie", math.nan)
    return {
        "success_rates": rates,
        "greedy_improvement_percentage_points": 100 * (symmetric - original),
        "pass": symmetric - original >= 0.30,
        "gate_threshold_preserved": True,
    }


def _analyse_v5(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    v5 = [row for row in rows if row["experiment"] == "V5"]
    result: dict[str, object] = {}
    for scheduler, group in _group(v5, lambda row: row["scheduler"]).items():
        depths: list[float] = []
        unlock_times: list[int] = []
        for row in group:
            pending: dict[int, dict[str, object]] = {}
            weight = float(row["weight"])
            for event in _decode(row, "gate_events"):
                if event["event"] == "close":
                    pending[event["victim"]] = event
                    depths.append(weight - event["om_at_event"])
                elif event["victim"] in pending:
                    close = pending.pop(event["victim"])
                    unlock_times.append(event["evaluations"] - close["evaluations"])
        result[scheduler] = {
            "runs": len(group),
            "success_rate": _rate(group),
            "close_events": len(depths),
            "median_depth": _median_or_none(depths),
            "shallow_fraction_depth_le_3": (
                sum(value <= 3 for value in depths) / len(depths) if depths else None
            ),
            "observed_unlocks": len(unlock_times),
            "median_unlock_evaluations": _median_or_none(unlock_times),
        }
    return {"exploratory": True, "schedulers": result}


def _analyse_v6(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    source = [
        row
        for row in rows
        if row["experiment"] == "V2"
        and row["setting"] == "main-k4"
        and row["variant"] == "B"
        and row["scheduler"] == "fair"
    ]
    clocks: list[int] = []
    violations = 0
    early_events = 0
    censored = 0
    for row in source:
        first = _decode(row, "first_gate_proposal_local_index")
        initial = _decode(row, "initial_small_ones")
        resources = _decode(row, "resources")
        events = _decode(row, "gate_events")
        ell = int(row["ell"])
        m = math.floor(0.09 * ell)
        for victim, clock in enumerate(first, start=1):
            if clock is None:
                censored += int(resources[victim] < int(row["max_evaluations"]))
                continue
            clocks.append(clock)
            if clock <= m and initial[victim - 1] <= ell / 2 + ell / 32:
                close = next(
                    (
                        event
                        for event in events
                        if event["event"] == "close"
                        and event["victim"] == victim
                        and event["owner_local_evaluation"] == clock
                    ),
                    None,
                )
                early_events += 1
                if close is None or close["om_at_event"] > 5 * ell / 8:
                    violations += 1
    p = 1 / 41
    statistic = _discrete_ks(clocks, p) if clocks else math.nan
    p_value = _bootstrap_geometric_ks(
        len(clocks), p, statistic, simulations=2_000, seed=61_400
    ) if clocks else math.nan
    return {
        "source_rows": len(source),
        "gate_clocks": len(clocks),
        "right_censored": censored,
        "sample_mean": _mean(clocks),
        "geometric_mean": 1 / p,
        "ks_statistic": statistic,
        "bootstrap_p_value": p_value,
        "geometric_fit_not_rejected": p_value >= 0.05,
        "early_good_initial_events": early_events,
        "deep_window_violations": violations,
        "deep_window_pass": early_events > 0 and violations == 0,
    }


def _cell_summaries(rows: Sequence[dict[str, str]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for key, group in _group(
        rows,
        lambda row: (row["setting"], row["variant"], row["scheduler"]),
    ).items():
        closes = sum(_door_count(row, "close") for row in group)
        doors = sum(int(row["k"]) - 1 for row in group)
        deep = sum(_nonnull_count(row, "tau_lock") for row in group)
        successes = sum(int(row["success"]) for row in group)
        low, high = _wilson(successes, len(group))
        output.append(
            {
                "setting": key[0],
                "variant": key[1],
                "scheduler": key[2],
                "runs": len(group),
                "success_rate": successes / len(group),
                "wilson_low": low,
                "wilson_high": high,
                "door_close_rate": closes / doors,
                "deep_lock_rate": deep / doors,
            }
        )
    return sorted(
        output,
        key=lambda item: (item["setting"], item["variant"], item["scheduler"]),
    )


def _summary_rows(rows: Sequence[dict[str, str]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for key, group in _group(
        rows,
        lambda row: (
            row["experiment"],
            row["setting"],
            row["variant"],
            row["scheduler"],
        ),
    ).items():
        successes = sum(int(row["success"]) for row in group)
        low, high = _wilson(successes, len(group))
        doors = sum(int(row["k"]) - 1 for row in group)
        output.append(
            {
                "experiment": key[0],
                "setting": key[1],
                "variant": key[2],
                "scheduler": key[3],
                "runs": len(group),
                "successes": successes,
                "success_rate": successes / len(group),
                "wilson_low": low,
                "wilson_high": high,
                "median_evaluations": statistics.median(
                    int(row["evaluations"]) for row in group
                ),
                "door_close_rate": sum(_door_count(row, "close") for row in group)
                / doors,
                "deep_lock_rate": sum(_nonnull_count(row, "tau_lock") for row in group)
                / doors,
            }
        )
    return sorted(
        output,
        key=lambda item: (
            item["experiment"],
            item["setting"],
            item["variant"],
            item["scheduler"],
        ),
    )


def _make_plots(
    rows: Sequence[dict[str, str]], analysis: dict[str, object], output_dir: Path
) -> None:
    mpl_dir = output_dir / ".mplconfig"
    mpl_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = output_dir / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "font.size": 9})

    v1 = analysis["V1"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    for strategy, marker in (("fair", "o"), ("balanced", "s")):
        points = v1["n_scaling"]["strategies"][strategy]["points"]
        axes[0].loglog(
            [item["n"] for item in points],
            [item["median_T"] for item in points],
            marker=marker,
            label=strategy,
        )
    axes[0].set(xlabel="n", ylabel="median T", title="V-1a runtime scaling")
    axes[0].legend()
    points = v1["barrier_scaling"]["points"]
    axes[1].semilogy(
        [item["ell"] for item in points],
        [item["median_T_or_cap"] for item in points],
        marker="o",
    )
    axes[1].set(xlabel="ell", ylabel="median T or cap", title="V-1b barrier scan")
    fig.tight_layout()
    fig.savefig(figures / "v1_runtime_scaling.png")
    plt.close(fig)

    cells = analysis["V2"]["cells"]
    schedulers = [
        "greedy_fair_tie",
        "fair",
        "balanced",
        "minimum_guarantee",
        "seq",
    ]
    variants = ["A", "B", "C-star", "C-pair"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for axis, setting in zip(axes, ("main-k4", "stress-k8")):
        matrix = [
            [
                next(
                    item["success_rate"]
                    for item in cells
                    if item["setting"] == setting
                    and item["variant"] == variant
                    and item["scheduler"] == scheduler
                )
                for scheduler in schedulers
            ]
            for variant in variants
        ]
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        axis.set_xticks(range(len(schedulers)), ["G", "RR", "Bal", "Min", "SEQ"], rotation=30)
        axis.set_yticks(range(len(variants)), variants)
        axis.set_title(setting)
        for y, values in enumerate(matrix):
            for x, value in enumerate(values):
                axis.text(x, y, f"{value:.2f}", ha="center", va="center", color="white" if value < 0.55 else "black")
    fig.colorbar(image, ax=axes, label="success rate", shrink=0.85)
    fig.savefig(figures / "v2_ownership_matrix.png", bbox_inches="tight")
    plt.close(fig)

    points = analysis["V3"]["points"]
    fig, axis = plt.subplots(figsize=(4.4, 3.2))
    axis.plot([p["M_hard"] for p in points], [p["success_rate"] for p in points], "o-", label="observed")
    axis.plot(
        [p["M_hard"] for p in points],
        [
            math.exp(
                analysis["V3"]["intercept"]
                + analysis["V3"]["slope"] * p["M_hard"]
            )
            for p in points
        ],
        ":",
        label="empirical log fit",
    )
    axis.plot([p["M_hard"] for p in points], [p["theory_main_term"] for p in points], "--", label="theory main term")
    axis.set(xlabel="M_hard", ylabel="success rate", ylim=(-0.03, 1.03), title="V-3 ownership dose response")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "v3_dose_response.png")
    plt.close(fig)

    rates = analysis["V4"]["success_rates"]
    fig, axis = plt.subplots(figsize=(4.6, 3.2))
    labels = ["original\ngreedy", "symmetric\ngreedy", "original\nbal", "symmetric\nbal"]
    values = [
        rates.get("original|greedy_fair_tie", 0),
        rates.get("symmetric|greedy_fair_tie", 0),
        rates.get("original|balanced", 0),
        rates.get("symmetric|balanced", 0),
    ]
    axis.bar(labels, values)
    axis.set(ylabel="success rate", ylim=(0, 1), title="V-4 visibility switch")
    fig.tight_layout()
    fig.savefig(figures / "v4_visibility_switch.png")
    plt.close(fig)

    sched = analysis["V5"]["schedulers"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    names = list(sched)
    axes[0].bar(names, [sched[name]["success_rate"] for name in names])
    axes[0].set(ylabel="success rate", ylim=(0, 1), title="V-5 cycle success")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(names, [sched[name]["shallow_fraction_depth_le_3"] or 0 for name in names])
    axes[1].set(ylabel="fraction", ylim=(0, 1), title="shallow closes (depth <= 3)")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(figures / "v5_shallow_lock.png")
    plt.close(fig)

    source = [
        row
        for row in rows
        if row["experiment"] == "V2"
        and row["setting"] == "main-k4"
        and row["variant"] == "B"
        and row["scheduler"] == "fair"
    ]
    clocks = [
        value
        for row in source
        for value in _decode(row, "first_gate_proposal_local_index")
        if value is not None
    ]
    fig, axis = plt.subplots(figsize=(4.6, 3.2))
    x_values = list(range(1, max(clocks, default=1) + 1))
    p = 1 / 41
    axis.semilogy(
        x_values,
        [sum(value >= x for value in clocks) / len(clocks) for x in x_values],
        label="observed survival",
    )
    axis.semilogy(
        x_values,
        [(1 - p) ** (x - 1) for x in x_values],
        label="Geom(1/41) survival",
    )
    axis.set(xlabel="owner-local proposal index", ylabel="P(first proposal >= x)", title="V-6 self-clock")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "v6_self_clock.png")
    plt.close(fig)


def _early_deep_vector(row: dict[str, str]) -> list[bool | None]:
    ell = int(row["ell"])
    m = math.floor(0.09 * ell)
    resources = _decode(row, "resources")
    initial = _decode(row, "initial_small_ones")
    events = _decode(row, "gate_events")
    output: list[bool | None] = []
    for victim in range(1, int(row["k"])):
        if resources[victim] < m or initial[victim - 1] > ell / 2 + ell / 32:
            output.append(None)
            continue
        output.append(
            any(
                event["event"] == "close"
                and event["victim"] == victim
                and event["victim_local_evaluation"] <= m
                and event["om_at_event"] <= 5 * ell / 8
                for event in events
            )
        )
    return output


def _rate(rows: Sequence[dict[str, str]]) -> float:
    return sum(int(row["success"]) for row in rows) / len(rows) if rows else math.nan


def _door_count(row: dict[str, str], event_name: str) -> int:
    return len(
        {
            event["victim"]
            for event in _decode(row, "gate_events")
            if event["event"] == event_name
        }
    )


def _nonnull_count(row: dict[str, str], field: str) -> int:
    return sum(value is not None for value in _decode(row, field))


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return statistics.mean(values) if values else math.nan


def _median_or_none(values: Sequence[float | int]) -> float | None:
    return statistics.median(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="small smoke matrix")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--base-seed", type=int, default=27_071_400)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir or (
        HERE / "theory_validation_results_quick" if args.quick else DEFAULT_OUTPUT
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw_runs.csv"
    trials = build_trials(args.quick, args.base_seed)
    if args.analyse_only:
        rows = _read_csv(raw_path)
        if not rows:
            raise SystemExit(f"no raw runs found at {raw_path}")
    else:
        rows = run_trials(trials, raw_path, max(1, args.workers))
    if len(rows) != len(trials):
        raise RuntimeError(f"expected {len(trials)} rows, found {len(rows)}")
    analysis = analyse(rows, output_dir)
    metadata_path = output_dir / "metadata.json"
    if args.analyse_only and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["analysis_regenerated_at_utc"] = datetime.now(
            timezone.utc
        ).isoformat()
        metadata["analysis_sections"] = list(analysis)
    else:
        metadata = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "quick": args.quick,
            "base_seed": args.base_seed,
            "simulation_workers": args.workers,
            "expected_rows": len(trials),
            "observed_rows": len(rows),
            "counts_by_experiment": dict(
                Counter(row["experiment"] for row in rows)
            ),
            "dropped_rows": 0,
            "historical_v1a_source": "v2_results/e2_scale_runs.csv",
            "analysis_sections": list(analysis),
        }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    print(f"finished: {output_dir}")


if __name__ == "__main__":
    main()
