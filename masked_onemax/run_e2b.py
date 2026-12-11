from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
from typing import Sequence

from common import RUN_FIELDS
from maskom import MaskOMConfig, RunResult, run_once

STRATEGY_LABELS = {
    "greedy": "greedy",
    "greedy_fair_tie": "greedy-fair-tie",
    "fair": "fair",
    "balanced": "balanced",
    "minimum_guarantee": "minimum-guarantee",
    "ucb": "UCB-bonus",
}


def _encode(values: Sequence[object]) -> str:
    return ";".join("" if value is None else str(value) for value in values)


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


SETTINGS = ((8, 320), (16, 640), (32, 1280))
MAX_EVALUATIONS = 2_000_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--quick", action="store_true")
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
    seeds = [args.seed + 12_000_000 + index for index in range(replicates)]
    settings = SETTINGS[:2] if args.quick else SETTINGS
    rows: list[dict[str, object]] = []

    for batch_size, ell in settings:
        config = MaskOMConfig(
            k=4,
            ell=ell,
            large_block_size=20_000,
            batch_size=batch_size,
            kappa=0.25,
        )
        setting = f"b={batch_size},ell={ell}"
        for seed in seeds:
            result = run_once(
                config,
                "greedy_fair_tie",
                seed=seed,
                max_evaluations=MAX_EVALUATIONS,
            )
            rows.append(
                result_row(
                    "E2b",
                    setting,
                    "ordinary",
                    config,
                    "greedy_fair_tie",
                    seed,
                    MAX_EVALUATIONS,
                    result,
                )
            )

    write_rows(args.output_dir / "e2b_coupled_runs.csv", rows, RUN_FIELDS)
    summary = summarize(rows)
    write_rows(
        args.output_dir / "e2b_coupled_summary.csv",
        summary,
        list(summary[0]),
    )
    lock_rates = [float(row["deep_lock_rate"]) for row in summary]
    metadata = {
        "experiment": "E-2b coupled b-ell trend",
        "replicates": replicates,
        "paired_seeds_across_all_settings": True,
        "base_seed": args.seed,
        "seed_offset": 12_000_000,
        "max_evaluations": MAX_EVALUATIONS,
        "settings": [
            {"batch_size": batch_size, "ell": ell}
            for batch_size, ell in settings
        ],
        "ell_over_b": 40,
        "deep_lock_rate_monotone_non_decreasing": all(
            left <= right for left, right in zip(lock_rates, lock_rates[1:])
        ),
        "quick": args.quick,
    }
    (args.output_dir / "e2b_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"finished: {args.output_dir}")


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for batch_size, ell in SETTINGS:
        group = [
            row for row in rows
            if int(row["b"]) == batch_size and int(row["ell"]) == ell
        ]
        if not group:
            continue
        successes = sum(int(row["success"]) for row in group)
        locks = sum(int(row["ever_locked"]) > 0 for row in group)
        success_low, success_high = wilson_interval(successes, len(group))
        lock_low, lock_high = wilson_interval(locks, len(group))
        successful_fes = [
            int(row["evaluations"]) for row in group if int(row["success"])
        ]
        output.append(
            {
                "b": batch_size,
                "ell": ell,
                "ell_over_b": ell / batch_size,
                "runs": len(group),
                "success_rate": f"{successes / len(group):.6f}",
                "success_ci_low": f"{success_low:.6f}",
                "success_ci_high": f"{success_high:.6f}",
                "deep_lock_rate": f"{locks / len(group):.6f}",
                "deep_lock_ci_low": f"{lock_low:.6f}",
                "deep_lock_ci_high": f"{lock_high:.6f}",
                "median_fes_success": (
                    f"{median(successful_fes):.1f}" if successful_fes else ""
                ),
                "max_evaluations": MAX_EVALUATIONS,
            }
        )
    return output


def write_rows(
    path: Path, rows: list[dict[str, object]], fieldnames: list[str]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
