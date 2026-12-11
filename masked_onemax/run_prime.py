from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Iterable, Sequence
from common import ROW_FIELDS, _group, _quantile, _read_csv, _wilson, _write_csv
from maskom import MaskOMConfig, run_with_restarts
from trials import BASE_BUDGET, SCALES, SCHEDULERS, analyse_v1c_prime, make_old_negative_figure, make_prime_figure


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "theory_validation_extensions"
ESCALATED_BUDGET = 8_000_000
PRIME_FIELDS = (
    "n",
    "T_hit",
    "restart_interval",
    "epoch_index",
    "epoch_count",
    "successful_epoch_evaluations",
    "epochs_with_deep_lock",
    "total_deep_locked_gates",
    "total_close_events",
    "successful_epoch_close_events",
    "successful_epoch_ever_locked",
    "epoch_records",
    "om_at_grab",
    "wall_seconds",
) + ROW_FIELDS


@dataclass(frozen=True)
class PrimeTrial:
    setting: str
    scheduler: str
    seed: int
    config: MaskOMConfig
    restart_interval: int
    max_evaluations: int

    @property
    def key(self) -> tuple[str, str, str, str, str]:
        return ("V1c-prime", self.setting, "A", self.scheduler, str(self.seed))


def restart_intervals(config: MaskOMConfig) -> dict[str, int]:
    balanced = math.ceil(
        8 * config.large_subproblem_size * math.log(config.total_bits)
    )
    return {
        "balanced": balanced,
        "greedy_fair_tie": balanced,
        "fair": min(8 * balanced, BASE_BUDGET),
    }


def build_v1c_prime_trials(
    quick: bool,
    base_seed: int = 27_071_400,
    escalated_cells: Iterable[tuple[int, str]] = (),
) -> list[PrimeTrial]:
    replicates = 3 if quick else 30
    quick_budget = 1_500_000
    escalated = set(escalated_cells)
    seed_offset = 950_000 if quick else 900_000
    trials: list[PrimeTrial] = []
    for ell, large_size in SCALES:
        config = MaskOMConfig(
            k=8,
            ell=ell,
            large_block_size=large_size,
            batch_size=math.ceil(ell / 5),
            kappa=0.25,
            independent_block_streams=True,
        )
        intervals = restart_intervals(config)
        for offset in range(replicates):
            for scheduler in SCHEDULERS:
                budget = (
                    quick_budget
                    if quick
                    else (
                        ESCALATED_BUDGET
                        if (ell, scheduler) in escalated
                        else BASE_BUDGET
                    )
                )
                trials.append(
                    PrimeTrial(
                        setting=f"ell={ell},L={large_size}",
                        scheduler=scheduler,
                        seed=base_seed + seed_offset + offset,
                        config=config,
                        restart_interval=intervals[scheduler],
                        max_evaluations=budget,
                    )
                )
    return trials


def _epoch_seeds(seed: int, count: int) -> list[int]:
    generator = random.Random(seed)
    return [seed] + [generator.getrandbits(64) for _ in range(count - 1)]


def _run_prime_trial(trial: PrimeTrial) -> dict[str, object]:
    started = time.perf_counter()
    restarted = run_with_restarts(
        trial.config,
        trial.scheduler,
        trial.seed,
        trial.restart_interval,
        trial.max_evaluations,
    )
    elapsed = time.perf_counter() - started
    final_epoch = restarted.epoch_results[-1]
    epoch_seeds = _epoch_seeds(trial.seed, restarted.epoch_count)
    epoch_records: list[dict[str, object]] = []
    offset = 0
    for index, (epoch_seed, epoch) in enumerate(
        zip(epoch_seeds, restarted.epoch_results), start=1
    ):
        events = []
        for event in epoch.gate_events:
            payload = asdict(event)
            payload["global_evaluations"] = offset + event.evaluations
            events.append(payload)
        epoch_records.append(
            {
                "epoch_index": index,
                "seed": epoch_seed,
                "start_evaluation": offset + 1,
                "evaluations": epoch.evaluations,
                "success": int(epoch.success),
                "t_hit": epoch.t_hit,
                "ever_locked": epoch.ever_locked,
                "finally_locked": epoch.finally_locked,
                "tau_grab": epoch.tau_grab,
                "tau_lock": epoch.tau_lock,
                "tau_def": epoch.tau_def,
                "tau_unlock": epoch.tau_unlock,
                "initial_small_ones": epoch.initial_small_ones,
                "gate_events": events,
            }
        )
        offset += epoch.evaluations
    final_events = [asdict(event) for event in final_epoch.gate_events]
    om_at_grab: list[int | None] = [None] * (trial.config.k - 1)
    for event in final_events:
        victim = int(event["victim"]) - 1
        if event["event"] == "close" and om_at_grab[victim] is None:
            om_at_grab[victim] = int(event["om_at_event"])
    successful = restarted.success
    successful_epoch = final_epoch if successful else None
    total_close_events = sum(
        event["event"] == "close"
        for epoch in epoch_records
        for event in epoch["gate_events"]
    )
    config = trial.config
    return {
        "n": config.total_bits,
        "T_hit": restarted.evaluations if successful else "",
        "restart_interval": trial.restart_interval,
        "epoch_index": restarted.epoch_count if successful else "",
        "epoch_count": restarted.epoch_count,
        "successful_epoch_evaluations": (
            restarted.successful_epoch_evaluations or ""
        ),
        "epochs_with_deep_lock": sum(
            epoch.ever_locked > 0 for epoch in restarted.epoch_results
        ),
        "total_deep_locked_gates": sum(
            epoch.ever_locked for epoch in restarted.epoch_results
        ),
        "total_close_events": total_close_events,
        "successful_epoch_close_events": (
            sum(event.event == "close" for event in successful_epoch.gate_events)
            if successful_epoch is not None
            else ""
        ),
        "successful_epoch_ever_locked": (
            successful_epoch.ever_locked if successful_epoch is not None else ""
        ),
        "epoch_records": _json(epoch_records),
        "om_at_grab": _json(om_at_grab),
        "wall_seconds": f"{elapsed:.6f}",
        "experiment": "V1c-prime",
        "setting": trial.setting,
        "variant": "A",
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
        "M_hard": 0,
        "max_evaluations": trial.max_evaluations,
        "success": int(successful),
        "censored": int(not successful),
        "evaluations": restarted.evaluations,
        "t_hit": restarted.evaluations if successful else "",
        "normalized_fitness": f"{final_epoch.normalized_fitness:.12f}",
        "jain_index": f"{final_epoch.jain_index:.12f}",
        "ever_locked": final_epoch.ever_locked,
        "finally_locked": final_epoch.finally_locked,
        "initial_small_ones": _json(final_epoch.initial_small_ones),
        "resources": _json(final_epoch.resources),
        "tau_grab": _json(final_epoch.tau_grab),
        "tau_lock": _json(final_epoch.tau_lock),
        "tau_def": _json(final_epoch.tau_def),
        "tau_unlock": _json(final_epoch.tau_unlock),
        "lock_executor": _json(final_epoch.lock_executor),
        "om_at_lock": _json(final_epoch.om_at_lock),
        "first_gate_proposal_local_index": _json(
            final_epoch.first_gate_proposal_local_index
        ),
        "first_gate_proposal_evaluations": _json(
            final_epoch.first_gate_proposal_evaluations
        ),
        "first_service_evaluations": _json(final_epoch.first_service_evaluations),
        "prefix_service_times": _json(final_epoch.prefix_service_times),
        "gate_events": _json(final_events),
    }


def run_prime_trials(
    trials: Sequence[PrimeTrial],
    path: Path,
    workers: int,
    replace_cells: Iterable[tuple[int, str]] = (),
) -> list[dict[str, str]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    replace = set(replace_cells)
    existing = _read_csv(path)
    if replace:
        existing = [
            row
            for row in existing
            if (int(row["ell"]), row["scheduler"]) not in replace
        ]
        _write_csv(path, existing, PRIME_FIELDS)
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
        writer = csv.DictWriter(handle, fieldnames=PRIME_FIELDS)
        if not existing:
            writer.writeheader()

        def store(row: dict[str, object], number: int) -> None:
            writer.writerow(row)
            handle.flush()

        if workers == 1:
            for number, trial in enumerate(pending, start=1):
                store(_run_prime_trial(trial), number)
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(_run_prime_trial, trial): trial
                    for trial in pending
                }
                for number, future in enumerate(as_completed(futures), start=1):
                    store(future.result(), number)
    rows = _read_csv(path)
    rows.sort(key=lambda row: (int(row["ell"]), row["scheduler"], int(row["seed"])))
    _write_csv(path, rows, PRIME_FIELDS)
    return rows


def analyse_old_v1c(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    source = [row for row in rows if row["experiment"] == "V1c"]
    cells = []
    for (ell, scheduler), group in sorted(
        _group(source, lambda row: (int(row["ell"]), row["scheduler"])).items()
    ):
        successes = sum(bool(row["t_hit"]) and int(row["t_hit"]) <= BASE_BUDGET for row in group)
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
                and not any(event["event"] == "close" for event in json.loads(row["gate_events"]))
                for row in greedy_successes
            )
            for ell, _ in ((40, 5_000), *SCALES)
        },
    }


def _bootstrap_median_ci(values: Sequence[int], seed: int, simulations: int = 10_000) -> tuple[float, float]:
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


def write_outputs(
    analysis: dict[str, object], rows: Sequence[dict[str, str]], output_dir: Path
) -> None:
    with (output_dir / "v1c_prime_analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(analysis, handle, ensure_ascii=False, indent=2, allow_nan=False)
    _write_csv(output_dir / "v1c_prime_summary.csv", analysis["cells"], tuple(analysis["cells"][0]))
    make_prime_figure(analysis, output_dir)
    make_old_negative_figure(analysis, output_dir)
    escalated = [tuple(item) for item in analysis["escalated_cells"]]
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "final_rows": len(rows),
        "initial_registered_runs": len(rows),
        "replacement_runs": 30 * len(escalated),
        "executed_runs_including_replacements": len(rows) + 30 * len(escalated),
        "total_evaluations_in_final_rows": sum(int(row["evaluations"]) for row in rows),
        "total_wall_seconds_in_final_rows": sum(float(row["wall_seconds"]) for row in rows),
        "counts_by_scheduler": dict(Counter(row["scheduler"] for row in rows)),
        "dropped_rows": 0,
        "paired_seeds": True,
        "base_budget": BASE_BUDGET,
        "escalated_budget": ESCALATED_BUDGET,
        "escalated_cells": escalated,
    }
    with (output_dir / "v1c_prime_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--base-seed", type=int, default=27_071_400)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir or (
        HERE / "theory_validation_extensions_quick" if args.quick else DEFAULT_OUTPUT
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "v1c_prime_raw_runs.csv"
    if args.analyse_only:
        rows = _read_csv(raw_path)
        if not rows:
            raise SystemExit(f"no V-1c-prime raw runs found at {raw_path}")
    else:
        trials = build_v1c_prime_trials(args.quick, args.base_seed)
        rows = run_prime_trials(trials, raw_path, max(1, args.workers))
        if not args.quick:
            trigger_cells = sorted(
                {
                    (int(row["ell"]), row["scheduler"])
                    for row in rows
                    if row["scheduler"] in {"balanced", "fair"}
                    and int(row["censored"])
                    and int(row["max_evaluations"]) == BASE_BUDGET
                }
            )
            if trigger_cells:
                trials = build_v1c_prime_trials(False, args.base_seed, trigger_cells)
                rows = run_prime_trials(
                    trials,
                    raw_path,
                    max(1, args.workers),
                    replace_cells=trigger_cells,
                )
    expected = len(build_v1c_prime_trials(args.quick, args.base_seed))
    if len(rows) != expected:
        raise RuntimeError(f"expected {expected} V-1c-prime rows, found {len(rows)}")
    old_rows = _read_csv(output_dir / "v1c_raw_runs.csv")
    if not old_rows and not args.quick:
        raise RuntimeError("old V-1c rows are required for appendix A7")
    if not old_rows:
        old_rows = _read_csv(DEFAULT_OUTPUT / "v1c_raw_runs.csv")
    analysis = analyse_v1c_prime(rows, old_rows)
    write_outputs(analysis, rows, output_dir)
    print(f"finished: {output_dir}")


if __name__ == "__main__":
    main()
