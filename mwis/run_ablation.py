from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from ablation_arms import (
    ARM_BALANCED,
    ARM_BALANCED_BAD,
    ARM_GREEDY,
    ARM_PARALLEL,
    ARM_RR,
    ARM_SEQ,
    ARM_SEQ_BAD,
    ARMS,
    run_all_arms,
)
from engine_basic import read_graph
from stats import _wilcoxon_greater


HERE = Path(__file__).resolve().parent
ENGINE = HERE / "ablation_arms.py"
UNIFIED = HERE / "results/unified"
DEFAULT_OUTPUT = HERE / "results/ablation"
DEPENDENCIES = (
    HERE / "blackbox_search.py",
    HERE / "pvbb_search.py",
    HERE / "scheduler_arms.py",
    HERE / "sequential_arms.py",
    HERE / "unified_portfolio.py",
    HERE / "graph.py",
    HERE / "engine_basic.py",
)
TOL = 1e-9


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{time.time_ns()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    values = list(rows)
    if not values:
        raise ValueError(f"no rows for {path}")
    fields: list[str] = []
    for row in values:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _load_source_freeze(root: Path) -> dict[str, object]:
    path = root / "FROZEN_SPEC.json"
    digest = (root / "FROZEN_SPEC.sha256").read_text(encoding="utf-8").strip()
    if _sha256(path) != digest:
        raise ValueError(f"source freeze drifted: {root.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _safe(value: object) -> str:
    return str(value).replace(":", "-").replace("/", "-")


def _shard(values: Sequence[object], index: int, count: int) -> list[object]:
    if count <= 0 or not 0 <= index < count:
        raise ValueError("shard requires count > 0 and 0 <= index < count")
    return list(values[index::count])


def command_freeze(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    cache = output / "cache"
    if cache.exists() and any(cache.rglob("*.json")):
        raise SystemExit("cache exists; refusing to rewrite freeze")
    unified = _load_source_freeze(UNIFIED)
    if len(unified["planted_instances"]) != 5:
        raise ValueError("planted inventory drifted")
    if len(unified["search_seeds"]) != 10 or int(unified["total_budget"]) != 30_000:
        raise ValueError("controlled budget or seeds drifted")
    frozen = {
        "schema_version": 1,
        "frozen_before_optimization": True,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "engine_sha256": _sha256(ENGINE),
        "runner_sha256": _sha256(HERE / "run_ablation.py"),
        "dependency_sha256": {path.name: _sha256(path) for path in DEPENDENCIES},
        "unified_frozen_spec_sha256": _sha256(UNIFIED / "FROZEN_SPEC.json"),
        "controlled_raw_sha256": _sha256(UNIFIED / "controlled_raw.csv"),
        "planted_instances": unified["planted_instances"],
        "search_seeds": unified["search_seeds"],
        "total_budget": unified["total_budget"],
        "arms": list(ARMS),
        "budget_split": {"probe": 300, "main": 21_000, "shadow": 8_700},
        "parallel_parameters": {"rho": 0.6, "lambda": 1.0},
        "statistical_unit": "graph_seed_mean_over_10_search_seeds",
        "same_level_relative_margin": 0.01,
        "expected": {"groups": 50, "cells": 350, "gate_records": 2_450},
    }
    path = output / "FROZEN_SPEC.json"
    _write_json(path, frozen)
    (output / "FROZEN_SPEC.sha256").write_text(_sha256(path) + "\n", encoding="utf-8")
    print(f"finished: {output}")


def _load_frozen(output: Path) -> dict[str, object]:
    path = output / "FROZEN_SPEC.json"
    digest = output / "FROZEN_SPEC.sha256"
    if not path.exists() or not digest.exists():
        raise SystemExit("freeze before running")
    if _sha256(path) != digest.read_text(encoding="utf-8").strip():
        raise SystemExit("frozen spec hash drifted")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    checks = {
        "engine_sha256": ENGINE,
        "runner_sha256": HERE / "run_ablation.py",
        "unified_frozen_spec_sha256": UNIFIED / "FROZEN_SPEC.json",
        "controlled_raw_sha256": UNIFIED / "controlled_raw.csv",
    }
    for field, source in checks.items():
        if _sha256(source) != frozen[field]:
            raise SystemExit(f"critical input drifted: {field}")
    for source in DEPENDENCIES:
        if _sha256(source) != frozen["dependency_sha256"][source.name]:
            raise SystemExit(f"dependency drifted: {source.name}")
    for instance in frozen["planted_instances"]:
        graph_path = HERE / str(instance["graph_path"])
        if _sha256(graph_path) != instance["graph_sha256"]:
            raise SystemExit(f"graph drifted: {graph_path}")
    return frozen


def _task(task: tuple[dict[str, object], int, int]) -> dict[str, object]:
    instance, seed, budget = task
    graph = read_graph(HERE / str(instance["graph_path"]))
    rows = []
    for index, result in enumerate(run_all_arms(graph, seed, budget), 1):
        rows.append(
            {
                "graph_seed": int(instance["graph_seed"]),
                "instance_id": f"planted:{instance['graph_seed']}",
                "seed": seed,
                "row": index,
                "arm": result["arm"],
                "decomposition": result["decomposition"],
                "known_value": float(instance["dseq_value"]),
                "final_score": float(result["final_score"]),
                "main_branch_score": float(result["main_branch_score"]),
                "shadow_score": result.get("shadow_score"),
                "triggered": result.get("triggered"),
                "shadow_safe": result.get("shadow_safe"),
                "probe_evaluations": int(result["probe_evaluations"]),
                "main_evaluations": int(result["main_evaluations"]),
                "shadow_evaluations": int(result["shadow_evaluations"]),
                "evaluations": int(result["evaluations"]),
                "protective_order": ";".join(
                    map(str, result.get("protective_order", []))
                ),
                "final_locked_count": int(result["final_locked_count"]),
                "predefence_holder_services": int(
                    result["predefence_holder_services"]
                ),
                "predefence_holder_allocations_unique": int(
                    result["predefence_holder_allocations_unique"]
                ),
                "defence_phase_gate_closures": int(
                    result["defence_phase_gate_closures"]
                ),
                "defended_gates": int(result["defended_gates"]),
                "event_scope": result["event_scope"],
                "event_ledger_json": json.dumps(
                    result["event_ledger"], ensure_ascii=False, separators=(",", ":")
                ),
                "attained_155": float(result["final_score"])
                + TOL
                >= float(instance["dseq_value"]),
            }
        )
    return {"rows": rows}


def _name(task: tuple[dict[str, object], int, int]) -> str:
    return f"T-planted-{_safe(task[0]['graph_seed'])}-seed-{task[1]}.json"


def _run_cached(
    tasks: Sequence[object],
    cache: Path,
    workers: int,
) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    pending = [task for task in tasks if not (cache / _name(task)).exists()]
    if workers == 1:
        for index, task in enumerate(pending, 1):
            _write_json(cache / _name(task), _task(task))
        return
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_task, task): task for task in pending}
        for index, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            _write_json(cache / _name(task), future.result())


def command_run(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    frozen = _load_frozen(output)
    tasks = [
        (instance, int(seed), int(frozen["total_budget"]))
        for instance in frozen["planted_instances"]
        for seed in frozen["search_seeds"]
    ]
    tasks = _shard(tasks, args.shard_index, args.shard_count)
    started = time.perf_counter()
    _run_cached(tasks, output / "cache/runs", args.workers)
    cached = list((output / "cache/runs").glob("*.json"))
    cells = sum(len(json.loads(path.read_text(encoding="utf-8"))["rows"]) for path in cached)
    manifest = {
        "frozen_spec_sha256": _sha256(output / "FROZEN_SPEC.json"),
        "groups": len(cached),
        "cells": cells,
        "workers": args.workers,
        "elapsed_seconds_this_invocation": time.perf_counter() - started,
    }
    name = "RUN_MANIFEST.json" if args.shard_count == 1 else f"RUN_MANIFEST_SHARD_{args.shard_index:02d}.json"
    _write_json(output / name, manifest)
    print(f"finished: {output}")


def _flatten(output: Path) -> list[dict[str, object]]:
    rows = []
    for path in sorted((output / "cache/runs").glob("*.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8"))["rows"])
    rows.sort(key=lambda row: (int(row["graph_seed"]), int(row["seed"]), int(row["row"])))
    return rows


def _group_means(rows: Sequence[dict[str, object]]) -> dict[str, dict[int, float]]:
    values: dict[str, dict[int, list[float]]] = {
        arm: {} for arm in ARMS
    }
    for row in rows:
        values[str(row["arm"])].setdefault(int(row["graph_seed"]), []).append(
            float(row["final_score"])
        )
    return {
        arm: {graph: statistics.mean(scores) for graph, scores in groups.items()}
        for arm, groups in values.items()
    }


def _test(
    left: dict[int, float], right: dict[int, float], graph_seeds: Sequence[int]
) -> dict[str, object]:
    return _wilcoxon_greater(
        [left[value] for value in graph_seeds],
        [right[value] for value in graph_seeds],
    )


def _quartiles(values: Sequence[float]) -> tuple[float, float]:
    quartiles = statistics.quantiles(values, n=4, method="inclusive")
    return quartiles[0], quartiles[2]


def _plot(path: Path, summary: Sequence[dict[str, object]]) -> None:
    fig, (score_ax, event_ax) = plt.subplots(
        1, 2, figsize=(11.0, 4.4), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )
    labels = [str(row["short_label"]) for row in summary]
    medians = [float(row["median_score"]) for row in summary]
    lower = [float(row["median_score"]) - float(row["q1_score"]) for row in summary]
    upper = [float(row["q3_score"]) - float(row["median_score"]) for row in summary]
    colors = ["#D55E00" if "bad" in str(row["arm"]) else "#0072B2" for row in summary]
    colors[3] = "#009E73"
    score_ax.bar(range(len(summary)), medians, color=colors, yerr=[lower, upper], capsize=3)
    score_ax.axhline(155.0, color="black", linestyle="--", linewidth=1, label="known optimum 155")
    score_ax.set_xticks(range(len(summary)), labels, rotation=24, ha="right")
    score_ax.set_ylabel("Final MWIS score (median, IQR)")
    score_ax.set_ylim(95, 159)
    score_ax.legend(frameon=False, loc="lower right")

    chosen = [summary[3], summary[6]]
    x = [0, 1]
    width = 0.36
    event_ax.bar(
        [value - width / 2 for value in x],
        [float(row["median_holder_services"]) for row in chosen],
        width,
        label="holder services",
        color="#CC79A7",
    )
    event_ax.bar(
        [value + width / 2 for value in x],
        [float(row["median_gate_closures"]) for row in chosen],
        width,
        label="gate closures",
        color="#E69F00",
    )
    event_ax.set_xticks(x, ["SEQ", "parallel"])
    event_ax.set_ylabel("Median pre-defence event count")
    event_ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def command_analyse(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    frozen = _load_frozen(output)
    rows = _flatten(output)
    expected = frozen["expected"]
    if len(rows) != int(expected["cells"]):
        raise ValueError(f"incomplete: {len(rows)}/{expected['cells']} cells")
    keys = {(int(row["graph_seed"]), int(row["seed"]), str(row["arm"])) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("duplicate graph/seed/arm key")
    groups = {(int(row["graph_seed"]), int(row["seed"])) for row in rows}
    if len(groups) != int(expected["groups"]):
        raise ValueError("group count drifted")
    for group in groups:
        present = {
            str(row["arm"])
            for row in rows
            if (int(row["graph_seed"]), int(row["seed"])) == group
        }
        if present != set(ARMS):
            raise ValueError(f"arm set drifted for {group}")
    if any(int(row["evaluations"]) != int(frozen["total_budget"]) for row in rows):
        raise ValueError("budget mismatch")
    shadowed = [row for row in rows if row["arm"] in {ARM_SEQ, ARM_SEQ_BAD, ARM_PARALLEL}]
    unsafe = [row for row in shadowed if not bool(row["shadow_safe"])]
    if unsafe:
        raise ValueError("shadow safety violation")

    unified = {
        (int(row["graph_seed"]), int(row["seed"])): float(row["final_score"])
        for row in _read_csv(UNIFIED / "controlled_raw.csv")
    }
    seq_rows = [row for row in rows if row["arm"] == ARM_SEQ]
    replay_mismatches = sum(
        not math.isclose(
            float(row["final_score"]),
            unified[(int(row["graph_seed"]), int(row["seed"]))],
            rel_tol=0.0,
            abs_tol=TOL,
        )
        for row in seq_rows
    )
    if replay_mismatches:
        raise ValueError(f"flagship replay mismatches the unified round: {replay_mismatches}")

    by_arm = {
        arm: [row for row in rows if row["arm"] == arm]
        for arm in ARMS
    }
    medians = {
        arm: statistics.median(float(row["final_score"]) for row in values)
        for arm, values in by_arm.items()
    }
    graph_seeds = sorted({int(row["graph_seed"]) for row in rows})
    means = _group_means(rows)
    p1_order = (ARM_GREEDY, ARM_RR, ARM_BALANCED, ARM_SEQ)
    p1 = {
        "pass": all(medians[left] < medians[right] - TOL for left, right in zip(p1_order, p1_order[1:]))
        and all(
            all(means[left][graph] < means[right][graph] - TOL for left, right in zip(p1_order, p1_order[1:]))
            for graph in graph_seeds
        )
        and sum(bool(row["attained_155"]) for row in by_arm[ARM_SEQ]) >= 45,
        "median_scores": {arm: medians[arm] for arm in p1_order},
        "all_five_groups_strictly_ordered": all(
            all(means[left][graph] < means[right][graph] - TOL for left, right in zip(p1_order, p1_order[1:]))
            for graph in graph_seeds
        ),
        "flagship_attained_155": sum(bool(row["attained_155"]) for row in by_arm[ARM_SEQ]),
    }

    test_seq_bad = _test(means[ARM_SEQ], means[ARM_SEQ_BAD], graph_seeds)
    test_bal_bad = _test(means[ARM_SEQ], means[ARM_BALANCED_BAD], graph_seeds)
    same_seq_bad = abs(medians[ARM_SEQ_BAD] - medians[ARM_GREEDY]) / medians[ARM_GREEDY]
    same_bal_bad = abs(medians[ARM_BALANCED_BAD] - medians[ARM_GREEDY]) / medians[ARM_GREEDY]
    p2 = {
        "pass": float(test_seq_bad["p_one_sided"]) < 0.05
        and float(test_bal_bad["p_one_sided"]) < 0.05
        and same_seq_bad <= float(frozen["same_level_relative_margin"]) + TOL
        and same_bal_bad <= float(frozen["same_level_relative_margin"]) + TOL,
        "test_flagship_gt_bad_flagship": test_seq_bad,
        "test_flagship_gt_bad_balanced": test_bal_bad,
        "bad_flagship_vs_greedy_relative_gap": same_seq_bad,
        "bad_balanced_vs_greedy_relative_gap": same_bal_bad,
    }

    test_parallel = _test(means[ARM_SEQ], means[ARM_PARALLEL], graph_seeds)
    seq_events_zero = all(
        int(row["predefence_holder_services"]) == 0
        and int(row["defence_phase_gate_closures"]) == 0
        for row in by_arm[ARM_SEQ]
    )
    parallel_group_events = {
        graph: {
            "mean_holder_services": statistics.mean(
                int(row["predefence_holder_services"])
                for row in by_arm[ARM_PARALLEL]
                if int(row["graph_seed"]) == graph
            ),
            "mean_gate_closures": statistics.mean(
                int(row["defence_phase_gate_closures"])
                for row in by_arm[ARM_PARALLEL]
                if int(row["graph_seed"]) == graph
            ),
        }
        for graph in graph_seeds
    }
    gate_services = []
    gate_closures = []
    for row in by_arm[ARM_PARALLEL]:
        for gate in json.loads(str(row["event_ledger_json"])):
            gate_services.append(int(gate["predefence_holder_services"]))
            gate_closures.append(int(gate["defence_phase_gate_closures"]))
    if len(set(gate_services)) > 1 and len(set(gate_closures)) > 1:
        correlation = spearmanr(gate_services, gate_closures, alternative="greater")
        correlation_result = {
            "identifiable": True,
            "rho": float(correlation.statistic),
            "p_one_sided": float(correlation.pvalue),
            "pass_if_identifiable": float(correlation.statistic) > 0
            and float(correlation.pvalue) < 0.05,
        }
    else:
        correlation_result = {
            "identifiable": False,
            "rho": None,
            "p_one_sided": None,
            "pass_if_identifiable": True,
            "reason": "at least one event variable is constant",
        }
    group_events_positive = all(
        value["mean_holder_services"] > 0 and value["mean_gate_closures"] > 0
        for value in parallel_group_events.values()
    )
    p3 = {
        "pass": float(test_parallel["p_one_sided"]) < 0.05
        and seq_events_zero
        and group_events_positive
        and bool(correlation_result["pass_if_identifiable"]),
        "test_flagship_gt_parallel": test_parallel,
        "seq_all_cells_zero_events": seq_events_zero,
        "parallel_all_groups_positive_events": group_events_positive,
        "parallel_group_events": parallel_group_events,
        "event_correlation": correlation_result,
    }

    summary = []
    short = {
        ARM_GREEDY: "greedy",
        ARM_RR: "RR",
        ARM_BALANCED: "balanced",
        ARM_SEQ: "SEQ",
        ARM_SEQ_BAD: "SEQ+bad",
        ARM_BALANCED_BAD: "BAL+bad",
        ARM_PARALLEL: "parallel",
    }
    for index, arm in enumerate(ARMS, 1):
        values = [float(row["final_score"]) for row in by_arm[arm]]
        q1, q3 = _quartiles(values)
        summary.append(
            {
                "row": index,
                "arm": arm,
                "short_label": short[arm],
                "decomposition": by_arm[arm][0]["decomposition"],
                "median_score": statistics.median(values),
                "q1_score": q1,
                "q3_score": q3,
                "attained_155": sum(bool(row["attained_155"]) for row in by_arm[arm]),
                "median_locked_gates": statistics.median(int(row["final_locked_count"]) for row in by_arm[arm]),
                "median_holder_services": statistics.median(int(row["predefence_holder_services"]) for row in by_arm[arm]),
                "median_gate_closures": statistics.median(int(row["defence_phase_gate_closures"]) for row in by_arm[arm]),
            }
        )
    _write_csv(output / "ablation_raw.csv", rows)
    _write_csv(output / "ablation_table.csv", summary)
    _plot(output / "ablation_scores.png", summary)

    analysis = {
        "counts": {
            "groups": len(groups),
            "cells": len(rows),
            "gate_records": len(rows) * 7,
            "shadowed_cells": len(shadowed),
            "shadow_safety_violations": len(unsafe),
            "flagship_replay_mismatches": replay_mismatches,
        },
        "P24-1": p1,
        "P24-2": p2,
        "P24-3": p3,
        "all_primary_pass": p1["pass"] and p2["pass"] and p3["pass"],
        "summary": summary,
    }
    _write_json(output / "ANALYSIS.json", analysis)
    print(f"finished: {output}")


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    sub = value.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    freeze.set_defaults(func=command_freeze)
    run = sub.add_parser("run")
    run.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--shard-index", type=int, default=0)
    run.add_argument("--shard-count", type=int, default=1)
    run.set_defaults(func=command_run)
    analyse = sub.add_parser("analyse")
    analyse.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    analyse.set_defaults(func=command_analyse)
    return value


if __name__ == "__main__":
    args = parser().parse_args()
    args.func(args)
