from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
from statistics import median
from typing import Iterable, Sequence
from common import RUN_FIELDS
from maskom import RestartResult, RunResult, MaskOMConfig, mean, run_once, run_with_restarts


EXPERIMENTS = ("E1", "E2", "E3", "E4", "E6", "E8", "E9")
STRATEGY_LABELS = {
    "greedy": "greedy",
    "greedy_fair_tie": "greedy-fair-tie",
    "fair": "fair",
    "balanced": "balanced",
    "minimum_guarantee": "minimum-guarantee",
    "ucb": "UCB-bonus",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS)
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "v2_results",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.replicates <= 0:
        raise ValueError("replicates must be positive")
    replicates = min(args.replicates, 2) if args.quick else args.replicates
    args.output_dir.mkdir(parents=True, exist_ok=True)

    selected = set(args.experiments)
    all_rows: list[dict[str, object]] = []
    if "E1" in selected:
        rows, calibration = run_e1(replicates, args.seed, args.quick)
        _write_rows(args.output_dir / "e1_restart_runs.csv", rows, RUN_FIELDS)
        (args.output_dir / "e1_calibration.json").write_text(
            json.dumps(calibration, indent=2), encoding="utf-8"
        )
        all_rows.extend(rows)
    if "E2" in selected:
        rows = run_e2(replicates, args.seed, args.quick)
        _write_rows(args.output_dir / "e2_scale_runs.csv", rows, RUN_FIELDS)
        all_rows.extend(rows)
    if "E4" in selected:
        rows = run_e4(replicates, args.seed, args.quick)
        _write_rows(args.output_dir / "e4_speed_runs.csv", rows, RUN_FIELDS)
        all_rows.extend(rows)
    if "E6" in selected:
        rows = run_e6(replicates, args.seed, args.quick)
        _write_rows(args.output_dir / "e6_scheduler_runs.csv", rows, RUN_FIELDS)
        all_rows.extend(rows)
    if "E8" in selected:
        rows = run_e8(replicates, args.seed, args.quick)
        _write_rows(args.output_dir / "e8_kappa_runs.csv", rows, RUN_FIELDS)
        all_rows.extend(rows)
    if "E9" in selected:
        rows = run_e9(replicates, args.seed, args.quick)
        _write_rows(args.output_dir / "e9_batch_runs.csv", rows, RUN_FIELDS)
        all_rows.extend(rows)
    if "E3" in selected:
        escape_rows = run_e3(replicates, args.seed, args.quick)
        _write_rows(
            args.output_dir / "e3_escape_runs.csv",
            escape_rows,
            [
                "experiment",
                "setting",
                "seed",
                "ell",
                "weight_ratio",
                "barrier_width",
                "cap",
                "escaped",
                "steps",
            ],
        )

    if all_rows:
        _write_rows(args.output_dir / "all_runs.csv", all_rows, RUN_FIELDS)
        _write_summary(args.output_dir / "summary.csv", all_rows)
        _write_speed_pairs(args.output_dir / "e4_paired_speedup.csv", all_rows)
        _write_jain_pairs(args.output_dir / "e7_jain_prediction.csv", all_rows)

    metadata = {
        "experiments": args.experiments,
        "replicates": replicates,
        "base_seed": args.seed,
        "quick": args.quick,
        "initial_solution_is_evaluation_one": True,
        "paired_seeds": True,
        "ucb_default_coefficient": "W",
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"finished: {args.output_dir}")


def base_config(**overrides: object) -> MaskOMConfig:
    values: dict[str, object] = {
        "k": 4,
        "ell": 40,
        "large_block_size": 5_000,
        "batch_size": 8,
        "kappa": 0.25,
    }
    values.update(overrides)
    return MaskOMConfig(**values)  # type: ignore[arg-type]


def paired_seeds(base_seed: int, offset: int, replicates: int) -> range:
    return range(base_seed + offset, base_seed + offset + replicates)


def run_e1(
    replicates: int, base_seed: int, quick: bool
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    calibration: dict[str, object] = {}
    sizes = [5_000] if quick else [5_000, 20_000]
    for size_index, large_size in enumerate(sizes):
        config = base_config(large_block_size=large_size)
        seeds = list(paired_seeds(base_seed, 1_000_000 + 10_000 * size_index, replicates))
        calibration_runs: dict[str, dict[int, RunResult]] = {}
        medians: dict[str, float] = {}
        for strategy in ("balanced", "fair"):
            results = {
                seed: run_once(config, strategy, seed, 100 * large_size)
                for seed in seeds
            }
            successful = [result.evaluations for result in results.values() if result.success]
            if not successful:
                raise RuntimeError(f"E1 calibration produced no {strategy} successes")
            calibration_runs[strategy] = results
            medians[strategy] = median(successful)

        common_interval = max(1, math.ceil(2 * medians["balanced"]))
        theory_intervals = {
            "balanced": math.ceil(
                8 * config.large_subproblem_size * math.log(config.total_bits)
            ),
            "fair": math.ceil(
                8 * config.k * config.large_subproblem_size * math.log(config.total_bits)
            ),
        }
        calibration[str(large_size)] = {
            "balanced_median_success_fes": medians["balanced"],
            "fair_median_success_fes": medians["fair"],
            "common_restart_interval": common_interval,
            "theory_restart_intervals": theory_intervals,
        }

        common_cap = 5 * common_interval
        setting = f"L={large_size}"
        for strategy in ("greedy", "fair", "balanced"):
            for seed in seeds:
                cached = calibration_runs.get(strategy, {}).get(seed)
                ordinary = (
                    cached
                    if cached is not None and cached.success
                    else run_once(config, strategy, seed, common_cap)
                )
                rows.append(
                    result_row(
                        "E1", setting, "ordinary", config, strategy, seed, common_cap, ordinary
                    )
                )
                restarted = run_with_restarts(
                    config, strategy, seed, common_interval, common_cap
                )
                rows.append(
                    restart_row(
                        "E1",
                        setting,
                        "restart-common",
                        config,
                        strategy,
                        seed,
                        common_cap,
                        restarted,
                    )
                )

        for strategy in ("fair", "balanced"):
            interval = theory_intervals[strategy]
            for seed in seeds:
                restarted = run_with_restarts(
                    config, strategy, seed, interval, 5 * interval
                )
                rows.append(
                    restart_row(
                        "E1",
                        setting,
                        "restart-theory",
                        config,
                        strategy,
                        seed,
                        5 * interval,
                        restarted,
                    )
                )
    return rows, calibration


def run_e2(replicates: int, base_seed: int, quick: bool) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    sizes = [2_500, 5_000] if quick else [2_500, 5_000, 10_000, 20_000, 40_000, 80_000]
    for index, large_size in enumerate(sizes):
        config = base_config(large_block_size=large_size)
        seeds = paired_seeds(base_seed, 2_000_000 + 10_000 * index, replicates)
        for seed in seeds:
            for strategy in ("greedy_fair_tie", "fair", "balanced"):
                result = run_once(config, strategy, seed, 100 * large_size)
                rows.append(
                    result_row(
                        "E2", f"L={large_size}", "ordinary", config, strategy, seed,
                        100 * large_size, result
                    )
                )
    return rows


def run_e4(replicates: int, base_seed: int, quick: bool) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    k_values = [3, 4] if quick else list(range(3, 9))
    kappas = [0.1, 0.25] if quick else [0.1, 0.25, 0.4]
    group = 0
    for k in k_values:
        for kappa in kappas:
            config = base_config(k=k, kappa=kappa)
            seeds = paired_seeds(base_seed, 4_000_000 + 10_000 * group, replicates)
            for seed in seeds:
                for strategy in ("fair", "balanced"):
                    result = run_once(config, strategy, seed, 750_000)
                    rows.append(
                        result_row(
                            "E4", f"k={k},kappa={kappa:g}", "ordinary", config,
                            strategy, seed, 750_000, result
                        )
                    )
            group += 1
    return rows


def run_e6(replicates: int, base_seed: int, quick: bool) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    ratios = [0.75] if quick else [0.75, 0.8]
    for index, ratio in enumerate(ratios):
        config = base_config(weight_value=ratio * 40 + 0.5)
        seeds = paired_seeds(base_seed, 6_000_000 + 10_000 * index, replicates)
        for seed in seeds:
            for strategy in ("balanced", "minimum_guarantee", "ucb", "fair"):
                result = run_once(config, strategy, seed, 500_000)
                rows.append(
                    result_row(
                        "E6", f"W/ell={ratio:g}", "ordinary", config, strategy,
                        seed, 500_000, result
                    )
                )
    return rows


def run_e8(replicates: int, base_seed: int, quick: bool) -> list[dict[str, object]]:

    rows: list[dict[str, object]] = []
    kappas = [0.15] if quick else [0.05, 0.15, 0.2]
    for index, kappa in enumerate(kappas):
        config = base_config(kappa=kappa)
        seeds = paired_seeds(base_seed, 8_000_000 + 10_000 * index, replicates)
        for seed in seeds:
            result = run_once(config, "balanced", seed, 500_000)
            rows.append(
                result_row(
                    "E8", f"kappa={kappa:g}", "ordinary", config, "balanced",
                    seed, 500_000, result
                )
            )
    return rows


def run_e9(replicates: int, base_seed: int, quick: bool) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    batches = [4, 16] if quick else [4, 8, 16, 32, 64]
    for index, batch_size in enumerate(batches):
        config = base_config(batch_size=batch_size)
        seeds = paired_seeds(base_seed, 9_000_000 + 10_000 * index, replicates)
        for seed in seeds:
            result = run_once(config, "greedy_fair_tie", seed, 500_000)
            rows.append(
                result_row(
                    "E9", f"b={batch_size}", "ordinary", config,
                    "greedy_fair_tie", seed, 500_000, result
                )
            )
    return rows


def run_e3(
    replicates: int, base_seed: int, quick: bool
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    ell_values = [16, 40] if quick else [16, 24, 40, 64, 96]
    ratios = [0.6, 0.75] if quick else [0.55, 0.6, 0.65, 0.7, 0.75]
    fixed_replicates = 20 if quick else max(300, 10 * replicates)
    grid_replicates = 10 if quick else max(120, 4 * replicates)
    for ell_index, ell in enumerate(ell_values):
        for ratio_index, ratio in enumerate(ratios):
            count = fixed_replicates if ratio == 0.75 else grid_replicates
            cap = 2_000 if quick else (100_000 if ratio == 0.75 else 50_000)
            target = math.ceil(ratio * ell + 0.5)
            barrier = target - ell // 2
            for replicate in range(count):
                seed = (
                    base_seed
                    + 3_000_000
                    + 100_000 * ell_index
                    + 10_000 * ratio_index
                    + replicate
                )
                steps = simulate_locked_escape(ell, target, seed, cap)
                rows.append(
                    {
                        "experiment": "E3",
                        "setting": f"ell={ell},W/ell={ratio:g}",
                        "seed": seed,
                        "ell": ell,
                        "weight_ratio": ratio,
                        "barrier_width": barrier,
                        "cap": cap,
                        "escaped": int(steps is not None),
                        "steps": steps if steps is not None else cap,
                    }
                )
    return rows


def simulate_locked_escape(
    ell: int, defense_line: int, seed: int, cap: int
) -> int | None:

    rng = random.Random(seed)
    ones = ell // 2
    for step in range(1, cap + 1):
        if rng.randrange(ell) < ell - ones:
            ones += 1
        else:
            ones -= 1
        if ones >= defense_line:
            return step
    return None


def result_row(
    experiment: str,
    setting: str,
    mode: str,
    config: MaskOMConfig,
    strategy: str,
    seed: int,
    max_evaluations: int,
    result: RunResult,
) -> dict[str, object]:
    return _row_from_result(
        experiment,
        setting,
        mode,
        config,
        strategy,
        seed,
        max_evaluations,
        "",
        1,
        result.t_hit if result.success else "",
        result,
        result.evaluations,
        result.success,
    )


def restart_row(
    experiment: str,
    setting: str,
    mode: str,
    config: MaskOMConfig,
    strategy: str,
    seed: int,
    max_evaluations: int,
    result: RestartResult,
) -> dict[str, object]:
    final_epoch = result.epoch_results[-1]
    return _row_from_result(
        experiment,
        setting,
        mode,
        config,
        strategy,
        seed,
        max_evaluations,
        result.restart_interval,
        result.epoch_count,
        result.successful_epoch_evaluations or "",
        final_epoch,
        result.evaluations,
        result.success,
    )


def _row_from_result(
    experiment: str,
    setting: str,
    mode: str,
    config: MaskOMConfig,
    strategy: str,
    seed: int,
    max_evaluations: int,
    restart_interval: object,
    epoch_count: int,
    successful_epoch_evaluations: object,
    final_epoch: RunResult,
    evaluations: int,
    success: bool,
) -> dict[str, object]:
    return {
        "experiment": experiment,
        "setting": setting,
        "mode": mode,
        "strategy": STRATEGY_LABELS[strategy],
        "seed": seed,
        "k": config.k,
        "ell": config.ell,
        "L": config.large_block_size,
        "b": config.batch_size,
        "kappa": config.kappa,
        "weight": config.weight,
        "weight_ratio": config.weight / config.ell,
        "lambda_value": config.effective_lambda,
        "ucb_coefficient": config.effective_ucb_coefficient,
        "max_evaluations": max_evaluations,
        "restart_interval": restart_interval,
        "success": int(success),
        "evaluations": evaluations,
        "epoch_count": epoch_count,
        "successful_epoch_evaluations": successful_epoch_evaluations,
        "normalized_fitness": f"{final_epoch.normalized_fitness:.12f}",
        "jain_index": f"{final_epoch.jain_index:.12f}",
        "ever_locked": final_epoch.ever_locked,
        "finally_locked": final_epoch.finally_locked,
        "small_max_starvation_evaluations": max(
            final_epoch.maximum_starvation_by_block[1:]
        ),
        "small_max_starvation_batches": max(
            final_epoch.maximum_starvation_batches_by_block[1:]
        ),
        "resources": _encode(final_epoch.resources),
        "t_hit": final_epoch.t_hit or "",
        "tau_grab": _encode(final_epoch.tau_grab),
        "tau_lock": _encode(final_epoch.tau_lock),
        "tau_def": _encode(final_epoch.tau_def),
        "tau_unlock": _encode(final_epoch.tau_unlock),
    }


def _encode(values: Sequence[object]) -> str:
    return ";".join("" if value is None else str(value) for value in values)


def _write_rows(
    path: Path, rows: Iterable[dict[str, object]], fieldnames: Sequence[str]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    groups: dict[tuple[str, str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (
            str(row["experiment"]),
            str(row["setting"]),
            str(row["mode"]),
            str(row["strategy"]),
        )
        groups.setdefault(key, []).append(row)
    summary: list[dict[str, object]] = []
    for key, group in sorted(groups.items()):
        successes = sum(int(row["success"]) for row in group)
        low, high = wilson_interval(successes, len(group))
        deep_locks = sum(int(row["ever_locked"]) > 0 for row in group)
        lock_low, lock_high = wilson_interval(deep_locks, len(group))
        success_fes = [
            int(row["evaluations"]) for row in group if int(row["success"])
        ]
        summary.append(
            {
                "experiment": key[0],
                "setting": key[1],
                "mode": key[2],
                "strategy": key[3],
                "runs": len(group),
                "success_rate": f"{successes / len(group):.6f}",
                "success_ci_low": f"{low:.6f}",
                "success_ci_high": f"{high:.6f}",
                "median_fes_success": f"{median(success_fes):.1f}" if success_fes else "",
                "mean_capped_fes": f"{mean(int(row['evaluations']) for row in group):.1f}",
                "deep_lock_rate": f"{deep_locks / len(group):.6f}",
                "deep_lock_ci_low": f"{lock_low:.6f}",
                "deep_lock_ci_high": f"{lock_high:.6f}",
                "final_lock_rate": f"{mean(int(row['finally_locked']) > 0 for row in group):.6f}",
                "mean_small_starvation_batches": f"{mean(int(row['small_max_starvation_batches']) for row in group):.2f}",
                "mean_jain": f"{mean(float(row['jain_index']) for row in group):.6f}",
            }
        )
    _write_rows(path, summary, list(summary[0]))


def _write_speed_pairs(path: Path, rows: list[dict[str, object]]) -> None:
    e4 = [row for row in rows if row["experiment"] == "E4"]
    by_setting_seed: dict[tuple[str, int], dict[str, dict[str, object]]] = {}
    for row in e4:
        key = (str(row["setting"]), int(row["seed"]))
        by_setting_seed.setdefault(key, {})[str(row["strategy"])] = row
    pairs: list[dict[str, object]] = []
    for (setting, seed), strategies in sorted(by_setting_seed.items()):
        fair = strategies.get("fair")
        balanced = strategies.get("balanced")
        if fair is None or balanced is None:
            continue
        if not int(fair["success"]) or not int(balanced["success"]):
            continue
        predicted = int(fair["k"]) * (1 - float(fair["kappa"]))
        pairs.append(
            {
                "setting": setting,
                "seed": seed,
                "k": fair["k"],
                "kappa": fair["kappa"],
                "fair_fes": fair["evaluations"],
                "balanced_fes": balanced["evaluations"],
                "measured_speedup": int(fair["evaluations"]) / int(balanced["evaluations"]),
                "predicted_speedup": predicted,
            }
        )
    fields = list(pairs[0]) if pairs else [
        "setting", "seed", "k", "kappa", "fair_fes", "balanced_fes",
        "measured_speedup", "predicted_speedup"
    ]
    _write_rows(path, pairs, fields)


def _write_jain_pairs(path: Path, rows: list[dict[str, object]]) -> None:
    selected = [
        row
        for row in rows
        if row["experiment"] == "E4" and row["strategy"] == "balanced"
    ]
    output: list[dict[str, object]] = []
    for row in selected:
        config = base_config(k=int(row["k"]), kappa=float(row["kappa"]))
        predicted = predicted_jain(config)
        output.append(
            {
                "setting": row["setting"],
                "seed": row["seed"],
                "k": row["k"],
                "kappa": row["kappa"],
                "predicted_jain": predicted,
                "measured_jain": row["jain_index"],
                "success": row["success"],
            }
        )
    fields = list(output[0]) if output else [
        "setting", "seed", "k", "kappa", "predicted_jain", "measured_jain", "success"
    ]
    _write_rows(path, output, fields)


def predicted_jain(config: MaskOMConfig) -> float:
    demands = [
        config.large_subproblem_size
        * math.log(max(2, config.large_subproblem_size))
    ]
    demands.extend(
        [config.ell * math.log(max(2, config.ell))] * (config.k - 1)
    )
    steady_shares = (1 - config.kappa,) + (
        config.kappa / (config.k - 1),
    ) * (config.k - 1)
    normalized = [share / demand for share, demand in zip(steady_shares, demands)]
    return sum(normalized) ** 2 / (config.k * sum(value * value for value in normalized))


def wilson_interval(successes: int, runs: int) -> tuple[float, float]:
    z = 1.959963984540054
    proportion = successes / runs
    denominator = 1 + z * z / runs
    center = (proportion + z * z / (2 * runs)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / runs + z * z / (4 * runs * runs)
        )
        / denominator
    )
    return center - half_width, center + half_width


if __name__ == "__main__":
    main()
