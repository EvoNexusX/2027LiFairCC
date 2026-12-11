from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Iterable, Sequence
from common import ROW_FIELDS, _read_csv, _write_csv
from trials import BASE_BUDGET, FAIR_ESCALATED_BUDGET, Trial, _run_trial, analyse_v1c, build_v1c_trials, make_v1c_plot


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "theory_validation_extensions"
V1C_FIELDS = ("n", "T_hit", "om_at_grab", "wall_seconds") + ROW_FIELDS


def _run_timed_trial(trial: Trial) -> dict[str, object]:
    started = time.perf_counter()
    row = _run_trial(trial)
    elapsed = time.perf_counter() - started
    events = json.loads(str(row["gate_events"]))
    om_at_grab: list[int | None] = [None] * (trial.config.k - 1)
    for event in events:
        victim = int(event["victim"]) - 1
        if event["event"] == "close" and om_at_grab[victim] is None:
            om_at_grab[victim] = int(event["om_at_event"])
    return {
        "n": trial.config.total_bits,
        "T_hit": row["t_hit"],
        "om_at_grab": json.dumps(om_at_grab, separators=(",", ":")),
        "wall_seconds": f"{elapsed:.6f}",
        **row,
    }


def run_v1c_trials(
    trials: Sequence[Trial],
    path: Path,
    workers: int,
    replace_fair_ells: Iterable[int] = (),
) -> list[dict[str, str]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    replace = set(replace_fair_ells)
    existing = _read_csv(path)
    if replace:
        existing = [
            row
            for row in existing
            if not (
                row["scheduler"] == "fair" and int(row["ell"]) in replace
            )
        ]
        _write_csv(path, existing, V1C_FIELDS)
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
        writer = csv.DictWriter(handle, fieldnames=V1C_FIELDS)
        if not existing:
            writer.writeheader()

        def store(row: dict[str, object], number: int) -> None:
            writer.writerow(row)
            handle.flush()

        if workers == 1:
            for number, trial in enumerate(pending, start=1):
                store(_run_timed_trial(trial), number)
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(_run_timed_trial, trial): trial
                    for trial in pending
                }
                for number, future in enumerate(as_completed(futures), start=1):
                    store(future.result(), number)

    rows = _read_csv(path)
    rows.sort(
        key=lambda row: (
            int(row["ell"]),
            row["scheduler"],
            int(row["seed"]),
        )
    )
    _write_csv(path, rows, V1C_FIELDS)
    return rows


def write_v1c_outputs(
    analysis: dict[str, object], rows: Sequence[dict[str, str]], output_dir: Path
) -> None:
    with (output_dir / "v1c_analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(analysis, handle, ensure_ascii=False, indent=2, allow_nan=False)
    summary = analysis["cells"]
    _write_csv(
        output_dir / "v1c_summary.csv",
        summary,
        tuple(summary[0]),
    )
    make_v1c_plot(analysis, output_dir)
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs": len(rows),
        "initial_registered_runs": len(rows),
        "fair_replacement_runs": 30
        * len(analysis["fair_budget_escalation_ells"]),
        "executed_runs_including_replacements": len(rows)
        + 30 * len(analysis["fair_budget_escalation_ells"]),
        "total_evaluations_in_final_rows": sum(
            int(row["evaluations"]) for row in rows
        ),
        "total_wall_seconds_in_final_rows": sum(
            float(row["wall_seconds"]) for row in rows
        ),
        "counts_by_scheduler": dict(Counter(row["scheduler"] for row in rows)),
        "dropped_rows": 0,
        "paired_seeds": True,
        "base_budget": BASE_BUDGET,
        "fair_escalated_budget": FAIR_ESCALATED_BUDGET,
        "fair_budget_escalation_ells": analysis["fair_budget_escalation_ells"],
        "strict_greedy_optional_ablation_run": False,
    }
    with (output_dir / "v1c_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--base-seed", type=int, default=27_071_400)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir or (
        HERE / "theory_validation_extensions_quick"
        if args.quick
        else DEFAULT_OUTPUT
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "v1c_raw_runs.csv"
    if args.analyse_only:
        rows = _read_csv(raw_path)
        if not rows:
            raise SystemExit(f"no V-1c raw runs found at {raw_path}")
    else:
        trials = build_v1c_trials(args.quick, args.base_seed)
        rows = run_v1c_trials(trials, raw_path, max(1, args.workers))
        if not args.quick:
            fair_censored_ells = sorted(
                {
                    int(row["ell"])
                    for row in rows
                    if row["scheduler"] == "fair" and int(row["censored"])
                }
            )
            if fair_censored_ells:
                trials = build_v1c_trials(
                    args.quick, args.base_seed, fair_censored_ells
                )
                rows = run_v1c_trials(
                    trials,
                    raw_path,
                    max(1, args.workers),
                    replace_fair_ells=fair_censored_ells,
                )
    expected = len(build_v1c_trials(args.quick, args.base_seed))
    if len(rows) != expected:
        raise RuntimeError(f"expected {expected} V-1c rows, found {len(rows)}")
    analysis = analyse_v1c(rows)
    write_v1c_outputs(analysis, rows, output_dir)
    print(f"finished: {output_dir}")


if __name__ == "__main__":
    main()
