from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median
from maskom import RunResult, MaskOMConfig, mean, run_once


CORE_STRATEGIES = ("greedy_fair_tie", "fair", "balanced")
EXPERIMENTS = ("scale", "lambda", "kappa", "weight", "k", "tie")


@dataclass(frozen=True)
class FormalCase:
    experiment: str
    setting: str
    setting_value: float
    strategy: str
    config: MaskOMConfig
    max_evaluations: int
    seed_offset: int


@dataclass(frozen=True)
class RecordedRun:
    case: FormalCase
    result: RunResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=EXPERIMENTS,
        default=list(EXPERIMENTS),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "formal_results",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.replicates <= 0:
        raise ValueError("replicates must be positive")
    replicates = min(args.replicates, 2) if args.quick else args.replicates
    cases = build_cases(set(args.experiments), quick=args.quick)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records: list[RecordedRun] = []
    for case in cases:
        for replicate in range(replicates):
            seed = args.seed + case.seed_offset + replicate
            result = run_once(
                case.config,
                case.strategy,
                seed=seed,
                max_evaluations=case.max_evaluations,
            )
            records.append(RecordedRun(case, result))

    _write_runs(args.output_dir / "formal_runs.csv", records)
    _write_summary(args.output_dir / "formal_summary.csv", records)
    metadata = {
        "candidate": {
            "claim": "high-probability runtime separation",
            "main_greedy": "greedy_fair_tie",
            "jain_role": "descriptive only",
        },
        "experiments": args.experiments,
        "replicates": replicates,
        "base_seed": args.seed,
        "quick": args.quick,
        "case_count": len(cases),
    }
    (args.output_dir / "formal_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"finished: {args.output_dir}")


def build_cases(selected: set[str], quick: bool = False) -> list[FormalCase]:
    cases: list[FormalCase] = []
    group = 0

    def add_group(
        experiment: str,
        setting: str,
        setting_value: float,
        config: MaskOMConfig,
        strategies: tuple[str, ...],
        max_evaluations: int,
    ) -> None:
        nonlocal group
        for strategy in strategies:
            cases.append(
                FormalCase(
                    experiment=experiment,
                    setting=setting,
                    setting_value=setting_value,
                    strategy=strategy,
                    config=config,
                    max_evaluations=max_evaluations,
                    seed_offset=group * 10_000,
                )
            )
        group += 1

    if "scale" in selected:
        values = [2_500, 5_000] if quick else [2_500, 5_000, 10_000, 20_000]
        for large_size in values:
            config = _base_config(large_block_size=large_size)
            add_group(
                "scale",
                f"L={large_size}",
                float(large_size),
                config,
                CORE_STRATEGIES,
                100 * large_size,
            )

    if "lambda" in selected:
        factors = [0.5, 1.0, 2.0] if quick else [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
        for factor in factors:
            base = _base_config()
            config = _base_config(lambda_value=factor * base.proof_lambda_threshold)
            add_group(
                "lambda",
                f"factor={factor:g}",
                factor,
                config,
                ("balanced",),
                500_000,
            )

    if "kappa" in selected:
        values = [0.1, 0.25] if quick else [0.05, 0.1, 0.15, 0.2, 0.25]
        for kappa in values:
            config = _base_config(kappa=kappa)
            add_group(
                "kappa",
                f"kappa={kappa:g}",
                kappa,
                config,
                ("balanced",),
                500_000,
            )

    if "weight" in selected:
        ratios = [0.45, 0.75, 0.85] if quick else [0.45, 0.55, 0.65, 0.75, 0.85]
        for ratio in ratios:
            config = _base_config(weight_value=ratio * 40 + 0.5)
            add_group(
                "weight",
                f"W/ell~{ratio:g}",
                ratio,
                config,
                CORE_STRATEGIES,
                500_000,
            )

    if "k" in selected:
        values = [3, 5] if quick else [3, 4, 5, 6]
        for k in values:
            config = _base_config(k=k)
            add_group(
                "k",
                f"k={k}",
                float(k),
                config,
                CORE_STRATEGIES,
                600_000,
            )

    if "tie" in selected:
        config = _base_config()
        add_group(
            "tie",
            "default",
            0.0,
            config,
            ("greedy", "greedy_fair_tie"),
            500_000,
        )

    return cases


def _base_config(**overrides: object) -> MaskOMConfig:
    values: dict[str, object] = {
        "k": 4,
        "ell": 40,
        "large_block_size": 5_000,
        "batch_size": 8,
        "kappa": 0.25,
    }
    values.update(overrides)
    return MaskOMConfig(**values)  # type: ignore[arg-type]


def _write_runs(path: Path, records: list[RecordedRun]) -> None:
    fieldnames = [
        "experiment",
        "setting",
        "setting_value",
        "strategy",
        "seed",
        "success",
        "evaluations",
        "max_evaluations",
        "normalized_fitness",
        "jain_index",
        "ever_locked",
        "finally_locked",
        "maximum_starvation",
        "k",
        "ell",
        "L",
        "b",
        "kappa",
        "lambda_value",
        "weight",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            case = record.case
            result = record.result
            writer.writerow(
                {
                    "experiment": case.experiment,
                    "setting": case.setting,
                    "setting_value": case.setting_value,
                    "strategy": case.strategy,
                    "seed": result.seed,
                    "success": result.success,
                    "evaluations": result.evaluations,
                    "max_evaluations": case.max_evaluations,
                    "normalized_fitness": result.normalized_fitness,
                    "jain_index": result.jain_index,
                    "ever_locked": result.ever_locked,
                    "finally_locked": result.finally_locked,
                    "maximum_starvation": result.maximum_starvation,
                    "k": case.config.k,
                    "ell": case.config.ell,
                    "L": case.config.large_block_size,
                    "b": case.config.batch_size,
                    "kappa": case.config.kappa,
                    "lambda_value": case.config.effective_lambda,
                    "weight": case.config.weight,
                }
            )


def _write_summary(path: Path, records: list[RecordedRun]) -> None:
    grouped: dict[tuple[str, str, float, str, int], list[RunResult]] = {}
    for record in records:
        case = record.case
        key = (
            case.experiment,
            case.setting,
            case.setting_value,
            case.strategy,
            case.max_evaluations,
        )
        grouped.setdefault(key, []).append(record.result)

    fieldnames = [
        "experiment",
        "setting",
        "setting_value",
        "strategy",
        "runs",
        "success_rate",
        "success_ci_low",
        "success_ci_high",
        "median_fes_success",
        "q90_fes_success",
        "par2",
        "mean_final_fitness",
        "mean_jain_index",
        "final_lock_rate",
        "mean_maximum_starvation",
        "max_evaluations",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for key, group in sorted(grouped.items()):
            experiment, setting, setting_value, strategy, max_evaluations = key
            successes = sum(result.success for result in group)
            success_times = sorted(
                result.evaluations for result in group if result.success
            )
            ci_low, ci_high = _wilson_interval(successes, len(group))
            penalized = [
                result.evaluations if result.success else 2 * max_evaluations
                for result in group
            ]
            writer.writerow(
                {
                    "experiment": experiment,
                    "setting": setting,
                    "setting_value": setting_value,
                    "strategy": strategy,
                    "runs": len(group),
                    "success_rate": f"{successes / len(group):.6f}",
                    "success_ci_low": f"{ci_low:.6f}",
                    "success_ci_high": f"{ci_high:.6f}",
                    "median_fes_success": (
                        f"{median(success_times):.1f}" if success_times else ""
                    ),
                    "q90_fes_success": (
                        f"{_quantile(success_times, 0.9):.1f}"
                        if success_times
                        else ""
                    ),
                    "par2": f"{mean(penalized):.1f}",
                    "mean_final_fitness": (
                        f"{mean(r.normalized_fitness for r in group):.6f}"
                    ),
                    "mean_jain_index": (
                        f"{mean(r.jain_index for r in group):.6f}"
                    ),
                    "final_lock_rate": (
                        f"{mean(r.finally_locked > 0 for r in group):.6f}"
                    ),
                    "mean_maximum_starvation": (
                        f"{mean(r.maximum_starvation for r in group):.1f}"
                    ),
                    "max_evaluations": max_evaluations,
                }
            )


def _wilson_interval(successes: int, total: int) -> tuple[float, float]:
    z = 1.96
    probability = successes / total
    denominator = 1 + z * z / total
    center = (probability + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            probability * (1 - probability) / total + z * z / (4 * total**2)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _quantile(values: list[int], probability: float) -> float:
    index = max(0, math.ceil(probability * len(values)) - 1)
    return float(values[index])


if __name__ == "__main__":
    main()
