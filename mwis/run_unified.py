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
from typing import Callable, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from unified_portfolio import (
    probe_rank_audit,
    run_adaptive_seq_one,
    run_fixed_go_one,
    run_fixed_seq_one,
    run_greedy_trace,
    run_no_shadow_seq_one,
)
from engine_basic import read_graph
from stats import _holm_adjust, _wilcoxon_greater


HERE = Path(__file__).resolve().parent
ENGINE = HERE / "unified_portfolio.py"
BASELINE = HERE / "results/baseline"
SEQUENTIAL = HERE / "results/sequential"
DEFAULT_OUTPUT = HERE / "results/unified"

PAPER_FAMILIES = ("wdp", "kidney", "dimacs-weighted")
PUBLIC_INSTANCES = 186
TRIGGERED_INSTANCES = 80
SEARCH_SEED_COUNT = 10
PUBLIC_ARM_COUNT = 4
AUDIT_ROWS = PUBLIC_INSTANCES * SEARCH_SEED_COUNT
PUBLIC_CELLS = AUDIT_ROWS * PUBLIC_ARM_COUNT


def _paper_scope(instances):
    return [item for item in instances if item["family"] in PAPER_FAMILIES]

DEPENDENCIES = (
    HERE / "blackbox_search.py",
    HERE / "order_portfolio.py",
    HERE / "scheduler_arms.py",
    HERE / "sequential_arms.py",
)
ARM_FIXED_SEQ = "victim-first(1%)-fixed-shadow"
ARM_FIXED_GO = "GO(1%)-fixed-shadow"
ARM_ADAPTIVE = "victim-first(1%)-adaptive-shadow"
ARM_NO_SHADOW = "victim-first(1%)-no-shadow"
PUBLIC_ARMS = (ARM_FIXED_SEQ, ARM_FIXED_GO, ARM_ADAPTIVE, ARM_NO_SHADOW)
TOL = 1e-12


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


def _truth(value: object) -> bool:
    return str(value).lower() == "true"


def _safe(value: str) -> str:
    return value.replace(":", "-").replace("/", "-")


def _shard(values: Sequence[object], index: int, count: int) -> list[object]:
    if count <= 0 or not 0 <= index < count:
        raise ValueError("shard requires count > 0 and 0 <= index < count")
    return list(values[index::count])


def _load_source_freeze(root: Path) -> dict[str, object]:
    path = root / "FROZEN_SPEC.json"
    digest = (root / "FROZEN_SPEC.sha256").read_text(encoding="utf-8").strip()
    if _sha256(path) != digest:
        raise ValueError(f"source freeze drifted: {root.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def command_freeze(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    cache = output / "cache"
    if cache.exists() and any(cache.rglob("*.json")):
        raise SystemExit("cache exists; refusing to rewrite freeze")
    sequential = _load_source_freeze(SEQUENTIAL)
    public_instances = _paper_scope(sequential["instances"])
    kept_ids = {str(item["instance_id"]) for item in public_instances}
    triggered_instances = [
        item for item in sequential["triggered_instances"] if str(item) in kept_ids
    ]
    if len(public_instances) != PUBLIC_INSTANCES:
        raise ValueError("public inventory drifted")
    if len(triggered_instances) != TRIGGERED_INSTANCES:
        raise ValueError("triggered inventory drifted")
    if len(sequential["planted_instances"]) != 5:
        raise ValueError("planted inventory drifted")
    dependency_hashes = {path.name: _sha256(path) for path in DEPENDENCIES}
    frozen = {
        "schema_version": 1,
        "frozen_before_optimization": True,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "engine_sha256": _sha256(ENGINE),
        "runner_sha256": _sha256(HERE / "run_unified.py"),
        "dependency_sha256": dependency_hashes,
        "sequential_frozen_spec_sha256": _sha256(SEQUENTIAL / "FROZEN_SPEC.json"),
        "controlled_raw_sha256": _sha256(SEQUENTIAL / "controlled_raw.csv"),
        "instances": public_instances,
        "planted_instances": sequential["planted_instances"],
        "triggered_instances": triggered_instances,
        "search_seeds": sequential["search_seeds"],
        "total_budget": sequential["total_budget"],
        "probe_fractions": [0.005, 0.01, 0.03],
        "fixed_budget_split": {"probe": 300, "main": 21000, "shadow": 8700},
        "no_shadow_budget_split": {"probe": 300, "main": 29700},
        "adaptive_shadow_cap": 8700,
        "a1a_relative_gap_threshold": 0.01,
        "a1b_last_improvement_threshold": 0.10,
        "p23_2_relative_margin": -0.01,
        "expected": {
            "audit_groups": AUDIT_ROWS,
            "public_groups": AUDIT_ROWS,
            "public_cells": PUBLIC_CELLS,
            "controlled_cells": 50,
        },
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
        "runner_sha256": HERE / "run_unified.py",
        "sequential_frozen_spec_sha256": SEQUENTIAL / "FROZEN_SPEC.json",
        "controlled_raw_sha256": SEQUENTIAL / "controlled_raw.csv",
    }
    for field, source in checks.items():
        if _sha256(source) != frozen[field]:
            raise SystemExit(f"critical input drifted: {field}")
    for source in DEPENDENCIES:
        if _sha256(source) != frozen["dependency_sha256"][source.name]:
            raise SystemExit(f"dependency drifted: {source.name}")
    for instance in frozen["instances"] + frozen["planted_instances"]:
        graph_path = HERE / instance["graph_path"]
        if _sha256(graph_path) != instance["graph_sha256"]:
            raise SystemExit(f"graph drifted: {graph_path}")
    return frozen


def _run_cached(
    tasks: Sequence[object],
    cache: Path,
    worker: Callable[[object], object],
    name_fn: Callable[[object], str],
    workers: int,
    label: str,
) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    pending = [task for task in tasks if not (cache / name_fn(task)).exists()]
    if workers == 1:
        for index, task in enumerate(pending, 1):
            _write_json(cache / name_fn(task), worker(task))
        return
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(worker, task): task for task in pending}
        for index, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            _write_json(cache / name_fn(task), future.result())


def _baseline_rows() -> dict[tuple[str, int], dict[str, object]]:
    result: dict[tuple[str, int], dict[str, object]] = {}
    for row in _read_csv(BASELINE / "baseline_raw.csv"):
        result[(row["instance_id"], int(row["seed"]))] = {
            "greedy": float(row["greedy_score"]),
            "balanced": float(row["balanced_score"]),
            "multistart": float(row["multistart_score"]),
            "GO3": float(row["order_score"]),
            "go3_triggered": _truth(row["order_triggered"]),
            "go3_branch": float(row["order_branch_score"]),
            "go3_shadow": float(row["shadow_score"]),
        }
    if len(result) != AUDIT_ROWS:
        raise ValueError(f"baseline pairing drifted: {len(result)}")
    return result


def _audit_task(task: tuple[dict[str, object], int, int]) -> dict[str, object]:
    instance, seed, budget = task
    graph = read_graph(HERE / instance["graph_path"])
    rank = probe_rank_audit(graph, seed, budget)
    trace = run_greedy_trace(graph, seed, budget)
    return {
        "dataset": instance["dataset"],
        "family": instance["family"],
        "source_subfamily": instance["source_subfamily"],
        "instance_id": instance["instance_id"],
        "behavior_triggered": instance["behavior_triggered"],
        "seed": seed,
        "tau_1_vs_3": rank["tau_1_vs_3"],
        "tau_1_vs_0_5": rank["tau_1_vs_0_5"],
        "orders": rank["orders"],
        "estimates": rank["estimates"],
        "probe_evaluations": rank["evaluations"],
        "full_greedy_trace_score": trace["final_score"],
        "full_greedy_trace_evaluations": trace["evaluations"],
        "last_improvement_evaluation": trace["last_improvement_evaluation"],
    }


def _audit_name(task: tuple[dict[str, object], int, int]) -> str:
    return f"A-{_safe(task[0]['instance_id'])}-seed-{task[1]}.json"


def _flatten_rows(cache: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(cache.glob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        rows.extend(value["rows"] if "rows" in value else [value])
    return rows


def _relative(left: float, right: float) -> float:
    return (left - right) / max(abs(right), TOL)


def _mean_by_instance(
    rows: Sequence[dict[str, object]], field: str
) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["instance_id"]), []).append(float(row[field]))
    return {key: statistics.mean(values) for key, values in grouped.items()}


def _test(
    left: dict[str, float], right: dict[str, float], ids: Sequence[str]
) -> dict[str, object]:
    return _wilcoxon_greater([left[key] for key in ids], [right[key] for key in ids])


def _plot_tau(path: Path, summary: Sequence[dict[str, object]]) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    values = [
        [float(row["mean_tau_1_vs_3"]) for row in summary],
        [float(row["mean_tau_1_vs_0_5"]) for row in summary],
    ]
    ax.boxplot(values, tick_labels=["1% vs 3%", "1% vs 0.5%"], showfliers=False)
    ax.axhline(0.8, color="#D55E00", linestyle="--", label="registered threshold 0.8")
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Instance-mean Kendall tau")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _analyse_audits(output: Path, frozen: dict[str, object]) -> dict[str, object]:
    rows = _flatten_rows(output / "cache/audit")
    if len(rows) != AUDIT_ROWS:
        raise ValueError(f"audit incomplete: {len(rows)}/{AUDIT_ROWS}")
    baseline = _baseline_rows()
    for row in rows:
        key = (str(row["instance_id"]), int(row["seed"]))
        if not math.isclose(
            float(row["full_greedy_trace_score"]),
            float(baseline[key]["greedy"]),
            rel_tol=0.0,
            abs_tol=TOL,
        ):
            raise AssertionError(f"greedy trace mismatch: {key}")
    rows.sort(key=lambda row: (row["instance_id"], row["seed"]))
    _write_csv(output / "audit_raw.csv", rows)

    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["instance_id"]), []).append(row)
    summary = []
    rescue_left: dict[str, float] = {}
    rescue_right: dict[str, float] = {}
    for instance_id, values in sorted(grouped.items()):
        gaps = []
        last_fractions = []
        adopted_gaps = []
        reclaim = []
        exact = 0
        for row in values:
            key = (instance_id, int(row["seed"]))
            base = baseline[key]
            full_greedy = float(base["greedy"])
            shadow_score = float(base["go3_shadow"])
            gaps.append((full_greedy - shadow_score) / max(abs(full_greedy), TOL))
            exact += math.isclose(
                float(base["greedy"]),
                float(base["go3_shadow"]),
                rel_tol=0.0,
                abs_tol=TOL,
            )
            last = int(row["last_improvement_evaluation"])
            last_fractions.append(last / int(frozen["total_budget"]))
            if not bool(base["go3_triggered"]):
                adopted_gaps.append(
                    _relative(float(base["go3_branch"]), float(base["go3_shadow"]))
                )
            else:
                reclaim.append(max(0, 8100 - last))
        if adopted_gaps:
            rescue_left[instance_id] = 0.0
            rescue_right[instance_id] = statistics.mean(adopted_gaps)
        summary.append(
            {
                "instance_id": instance_id,
                "dataset": values[0]["dataset"],
                "family": values[0]["family"],
                "behavior_triggered": values[0]["behavior_triggered"],
                "mean_tau_1_vs_3": statistics.mean(float(row["tau_1_vs_3"]) for row in values),
                "mean_tau_1_vs_0_5": statistics.mean(float(row["tau_1_vs_0_5"]) for row in values),
                "mean_full_vs_shadow_relative_gap": statistics.mean(gaps),
                "mean_last_improvement_fraction": statistics.mean(last_fractions),
                "exact_full_shadow_cells": exact,
                "shadow_adoptions": len(adopted_gaps),
                "mean_order_minus_shadow_if_adopted": "" if not adopted_gaps else statistics.mean(adopted_gaps),
                "mean_reclaimable_evaluations_if_order": "" if not reclaim else statistics.mean(reclaim),
            }
        )
    _write_csv(output / "audit_instance_summary.csv", summary)
    _plot_tau(output / "probe_tau.png", summary)

    tau13 = statistics.median(float(row["mean_tau_1_vs_3"]) for row in summary)
    tau105 = statistics.median(float(row["mean_tau_1_vs_0_5"]) for row in summary)
    p230 = {"pass": min(tau13, tau105) >= 0.8, "median_tau_1_vs_3": tau13, "median_tau_1_vs_0_5": tau105}
    a1_gap = statistics.median(float(row["mean_full_vs_shadow_relative_gap"]) for row in summary)
    a1_last = statistics.median(float(row["mean_last_improvement_fraction"]) for row in summary)
    exact_cells = sum(int(row["exact_full_shadow_cells"]) for row in summary)
    a1 = {
        "P23-A1a": {"pass": a1_gap <= float(frozen["a1a_relative_gap_threshold"]), "median_relative_gap": a1_gap, "exact_cell_rate": exact_cells / len(rows)},
        "P23-A1b": {"pass": a1_last <= float(frozen["a1b_last_improvement_threshold"]), "median_last_improvement_fraction": a1_last},
        "replay_validation": {"rows": len(rows), "score_mismatches": 0},
    }
    adopted_rows = sum(not bool(baseline[(str(row["instance_id"]), int(row["seed"]))]["go3_triggered"]) for row in rows)
    rescue_ids = sorted(rescue_left)
    rescue_test = _test(rescue_left, rescue_right, rescue_ids)
    rescue_median = statistics.median(rescue_right.values())
    reclaim_values = [
        float(row["mean_reclaimable_evaluations_if_order"])
        for row in summary
        if row["mean_reclaimable_evaluations_if_order"] != ""
    ]
    a2 = {
        "pass": rescue_median < 0 and float(rescue_test["p_one_sided"]) < 0.05,
        "shadow_adoption_cells": adopted_rows,
        "shadow_adoption_rate": adopted_rows / len(rows),
        "instances_with_shadow_adoption": len(rescue_ids),
        "median_instance_order_minus_shadow_relative": rescue_median,
        "test_shadow_gt_order": rescue_test,
        "median_reclaimable_evaluations_upper_bound": statistics.median(reclaim_values) if reclaim_values else 0.0,
    }
    analysis = {"P23-0": p230, **a1, "P23-A2": a2}
    _write_json(output / "AUDIT_ANALYSIS.json", analysis)
    return analysis


def command_audit(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    frozen = _load_frozen(output)
    tasks = [
        (instance, int(seed), int(frozen["total_budget"]))
        for instance in frozen["instances"]
        for seed in frozen["search_seeds"]
    ]
    tasks = _shard(tasks, args.shard_index, args.shard_count)
    _run_cached(tasks, output / "cache/audit", _audit_task, _audit_name, args.workers, "audit")
    if args.shard_count == 1:
        _analyse_audits(output, frozen)
        print(f"finished: {output}")
    else:
        print(f"audit shard {args.shard_index + 1}/{args.shard_count} complete")


def _result_row(meta: dict[str, object], result: dict[str, object]) -> dict[str, object]:
    stops = list(result.get("stops", []))
    return {
        **meta,
        "arm": result["arm"],
        "triggered": result.get("triggered"),
        "chosen_policy": result.get("chosen_policy"),
        "final_score": result["final_score"],
        "main_branch_score": result["main_branch_score"],
        "shadow_score": result.get("shadow_score"),
        "shadow_safe": result.get("shadow_safe"),
        "probe_evaluations": result["probe_evaluations"],
        "main_evaluations": result["main_evaluations"],
        "shadow_evaluations": result["shadow_evaluations"],
        "shadow_cap": result.get("shadow_cap"),
        "shadow_stopped_on_stall": result.get("shadow_stopped_on_stall"),
        "shadow_last_improvement_evaluation": result.get("shadow_last_improvement_evaluation"),
        "defence_evaluations": result.get("defence_evaluations", 0),
        "completion_evaluations": result.get("completion_evaluations", 0),
        "block_cap": result.get("block_cap", 0),
        "stalled_blocks": sum(row["reason"] == "stalled" for row in stops),
        "capped_blocks": sum(row["reason"] == "block-cap" for row in stops),
        "evaluations": result["evaluations"],
    }


def _public_task(task: tuple[dict[str, object], int, int]) -> dict[str, object]:
    instance, seed, budget = task
    graph = read_graph(HERE / instance["graph_path"])
    meta = {
        "dataset": instance["dataset"],
        "family": instance["family"],
        "source_subfamily": instance["source_subfamily"],
        "instance_id": instance["instance_id"],
        "behavior_triggered": instance["behavior_triggered"],
        "seed": seed,
    }
    results = (
        run_fixed_seq_one(graph, seed, budget),
        run_fixed_go_one(graph, seed, budget),
        run_adaptive_seq_one(graph, seed, budget),
        run_no_shadow_seq_one(graph, seed, budget),
    )
    return {"rows": [_result_row(meta, result) for result in results]}


def _public_name(task: tuple[dict[str, object], int, int]) -> str:
    return f"V-{_safe(task[0]['instance_id'])}-seed-{task[1]}.json"


def _controlled_task(task: tuple[dict[str, object], int, int]) -> dict[str, object]:
    instance, seed, budget = task
    graph = read_graph(HERE / instance["graph_path"])
    result = run_fixed_seq_one(graph, seed, budget)
    return {
        "graph_seed": instance["graph_seed"],
        "instance_id": f"planted:{instance['graph_seed']}",
        "seed": seed,
        "known_value": instance["dseq_value"],
        **_result_row({}, result),
        "attained_155": float(result["final_score"]) + TOL >= float(instance["dseq_value"]),
    }


def _controlled_name(task: tuple[dict[str, object], int, int]) -> str:
    return f"T-planted-{task[0]['graph_seed']}-seed-{task[1]}.json"


def command_run(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    frozen = _load_frozen(output)
    budget = int(frozen["total_budget"])
    seeds = list(map(int, frozen["search_seeds"]))
    public = [(instance, seed, budget) for instance in frozen["instances"] for seed in seeds]
    controlled = [(instance, seed, budget) for instance in frozen["planted_instances"] for seed in seeds]
    public = _shard(public, args.shard_index, args.shard_count)
    controlled = _shard(controlled, args.shard_index, args.shard_count)
    started = time.perf_counter()
    _run_cached(public, output / "cache/public", _public_task, _public_name, args.workers, "public")
    _run_cached(controlled, output / "cache/controlled", _controlled_task, _controlled_name, args.workers, "controlled")
    manifest = {
        "frozen_spec_sha256": _sha256(output / "FROZEN_SPEC.json"),
        "audit_groups": len(list((output / "cache/audit").glob("*.json"))),
        "public_groups": len(list((output / "cache/public").glob("*.json"))),
        "controlled_cells": len(list((output / "cache/controlled").glob("*.json"))),
        "workers": args.workers,
        "elapsed_seconds_this_invocation": time.perf_counter() - started,
    }
    manifest_path = output / "RUN_MANIFEST.json" if args.shard_count == 1 else output / f"RUN_MANIFEST_SHARD_{args.shard_index:02d}.json"
    _write_json(manifest_path, manifest)
    print(f"finished: {output}")


def _plot_public(
    path: Path,
    arm_means: dict[str, dict[str, float]],
    greedy: dict[str, float],
    all_ids: Sequence[str],
    triggered_ids: Sequence[str],
) -> None:
    labels = ["SEQ fixed", "GO fixed", "SEQ adaptive", "SEQ no shadow"]
    arms = [ARM_FIXED_SEQ, ARM_FIXED_GO, ARM_ADAPTIVE, ARM_NO_SHADOW]
    all_values = [
        100 * statistics.median(_relative(arm_means[arm][key], greedy[key]) for key in all_ids)
        for arm in arms
    ]
    triggered_values = [
        100 * statistics.median(
            _relative(arm_means[arm][key], greedy[key]) for key in triggered_ids
        )
        for arm in arms
    ]
    positions = list(range(len(arms)))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.bar([value - width / 2 for value in positions], all_values, width, label=f"all {PUBLIC_INSTANCES}")
    ax.bar([value + width / 2 for value in positions], triggered_values, width, label=f"frozen triggered {TRIGGERED_INSTANCES}")
    ax.axhline(0, color="#777777", linewidth=0.8)
    ax.set_xticks(positions, labels, rotation=12, ha="right")
    ax.set_ylabel("Median relative gain vs greedy (%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def command_analyse(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    frozen = _load_frozen(output)
    audit = _analyse_audits(output, frozen)
    public = _flatten_rows(output / "cache/public")
    controlled = _flatten_rows(output / "cache/controlled")
    if len(public) != PUBLIC_CELLS or len(controlled) != 50:
        raise ValueError(f"incomplete cells: {len(public)}/{PUBLIC_CELLS} public, {len(controlled)}/50 controlled")
    public.sort(key=lambda row: (row["instance_id"], row["seed"], row["arm"]))
    controlled.sort(key=lambda row: (row["instance_id"], row["seed"]))
    _write_csv(output / "public_raw.csv", public)
    _write_csv(output / "controlled_raw.csv", controlled)

    baseline = _baseline_rows()
    all_ids = [str(row["instance_id"]) for row in frozen["instances"]]
    triggered_ids = list(map(str, frozen["triggered_instances"]))
    baseline_means = {
        arm: {
            instance_id: statistics.mean(
                float(baseline[(instance_id, int(seed))][arm])
                for seed in frozen["search_seeds"]
            )
            for instance_id in all_ids
        }
        for arm in ("greedy", "balanced", "multistart", "GO3")
    }
    arm_means = {
        arm: _mean_by_instance([row for row in public if row["arm"] == arm], "final_score")
        for arm in PUBLIC_ARMS
    }
    if any(set(values) != set(all_ids) for values in arm_means.values()):
        raise AssertionError("public arm inventory mismatch")

    instance_summary = []
    for instance in frozen["instances"]:
        key = str(instance["instance_id"])
        instance_summary.append(
            {
                "instance_id": key,
                "dataset": instance["dataset"],
                "family": instance["family"],
                "behavior_triggered": instance["behavior_triggered"],
                "greedy_mean": baseline_means["greedy"][key],
                "balanced_mean": baseline_means["balanced"][key],
                "multistart_mean": baseline_means["multistart"][key],
                "GO3_mean": baseline_means["GO3"][key],
                "fixed_SEQ1_mean": arm_means[ARM_FIXED_SEQ][key],
                "fixed_GO1_mean": arm_means[ARM_FIXED_GO][key],
                "adaptive_SEQ1_mean": arm_means[ARM_ADAPTIVE][key],
                "no_shadow_SEQ1_mean": arm_means[ARM_NO_SHADOW][key],
            }
        )
    _write_csv(output / "instance_summary.csv", instance_summary)
    _plot_public(
        output / "public_relative_gains.png",
        arm_means,
        baseline_means["greedy"],
        all_ids,
        triggered_ids,
    )

    superiority = {
        "P23-1_SEQ1_gt_greedy_triggered": _test(
            arm_means[ARM_FIXED_SEQ], baseline_means["greedy"], triggered_ids
        ),
        "P23-3_SEQ1_gt_multistart_triggered": _test(
            arm_means[ARM_FIXED_SEQ], baseline_means["multistart"], triggered_ids
        ),
        "P23-6_adaptive_gt_fixed_all": _test(
            arm_means[ARM_ADAPTIVE], arm_means[ARM_FIXED_SEQ], all_ids
        ),
        "P23-7_fixed_gt_no_shadow_all": _test(
            arm_means[ARM_FIXED_SEQ], arm_means[ARM_NO_SHADOW], all_ids
        ),
    }
    adjusted = _holm_adjust([float(value["p_one_sided"]) for value in superiority.values()])
    for test, p_holm in zip(superiority.values(), adjusted):
        test["p_holm"] = p_holm

    p1_relative = statistics.median(
        _relative(arm_means[ARM_FIXED_SEQ][key], baseline_means["greedy"][key])
        for key in triggered_ids
    )
    p1_test = superiority["P23-1_SEQ1_gt_greedy_triggered"]
    p1 = {
        "pass": p1_relative > 0 and float(p1_test["p_holm"]) < 0.05,
        "median_relative_difference": p1_relative,
        "test": p1_test,
    }

    p2_relative = statistics.median(
        _relative(arm_means[ARM_FIXED_SEQ][key], baseline_means["GO3"][key])
        for key in all_ids
    )
    go1_relative = statistics.median(
        _relative(arm_means[ARM_FIXED_GO][key], baseline_means["GO3"][key])
        for key in all_ids
    )
    p2 = {
        "pass": p2_relative >= float(frozen["p23_2_relative_margin"]),
        "median_SEQ1_vs_GO3": p2_relative,
        "registered_margin": frozen["p23_2_relative_margin"],
        "fallback_GO1_vs_GO3": go1_relative,
        "fallback_GO1_holds_margin": go1_relative >= float(frozen["p23_2_relative_margin"]),
    }

    p3_relative = statistics.median(
        _relative(arm_means[ARM_FIXED_SEQ][key], baseline_means["multistart"][key])
        for key in triggered_ids
    )
    p3_test = superiority["P23-3_SEQ1_gt_multistart_triggered"]
    p3 = {
        "pass": p3_relative > 0 and float(p3_test["p_holm"]) < 0.05,
        "median_relative_difference": p3_relative,
        "test": p3_test,
    }

    shadowed = [row for row in public if row["arm"] != ARM_NO_SHADOW]
    unsafe = [
        f"{row['instance_id']}:{row['arm']}@{row['seed']}"
        for row in shadowed
        if not bool(row["shadow_safe"])
        or float(row["final_score"]) + TOL < float(row["shadow_score"])
    ]
    p4 = {"pass": not unsafe, "audited_cells": len(shadowed), "violations": unsafe}

    attained = sum(bool(row["attained_155"]) for row in controlled)
    p5 = {"pass": attained >= 45, "attained_155": attained, "cells": len(controlled)}

    p6_relative = statistics.median(
        _relative(arm_means[ARM_ADAPTIVE][key], arm_means[ARM_FIXED_SEQ][key])
        for key in all_ids
    )
    p6_reverse = _test(arm_means[ARM_FIXED_SEQ], arm_means[ARM_ADAPTIVE], all_ids)
    p6 = {
        "pass": p6_relative >= -TOL and float(p6_reverse["p_one_sided"]) >= 0.05,
        "median_relative_difference": p6_relative,
        "advantage_test": superiority["P23-6_adaptive_gt_fixed_all"],
        "reverse_test": p6_reverse,
    }

    p7_relative_all = statistics.median(
        _relative(arm_means[ARM_FIXED_SEQ][key], arm_means[ARM_NO_SHADOW][key])
        for key in all_ids
    )
    p7_relative_triggered = statistics.median(
        _relative(arm_means[ARM_FIXED_SEQ][key], arm_means[ARM_NO_SHADOW][key])
        for key in triggered_ids
    )
    nontriggered_ids = [key for key in all_ids if key not in set(triggered_ids)]
    p7_relative_nontriggered = statistics.median(
        _relative(arm_means[ARM_FIXED_SEQ][key], arm_means[ARM_NO_SHADOW][key])
        for key in nontriggered_ids
    )
    p7_test = superiority["P23-7_fixed_gt_no_shadow_all"]
    p7 = {
        "pass": p7_relative_all > 0 and float(p7_test["p_holm"]) < 0.05,
        "median_fixed_vs_no_shadow_all": p7_relative_all,
        "median_fixed_vs_no_shadow_triggered": p7_relative_triggered,
        "median_fixed_vs_no_shadow_nontriggered": p7_relative_nontriggered,
        "test": p7_test,
    }

    isolation = {
        "median_SEQ1_vs_GO1_all": statistics.median(
            _relative(arm_means[ARM_FIXED_SEQ][key], arm_means[ARM_FIXED_GO][key])
            for key in all_ids
        ),
        "median_SEQ1_vs_GO1_triggered": statistics.median(
            _relative(arm_means[ARM_FIXED_SEQ][key], arm_means[ARM_FIXED_GO][key])
            for key in triggered_ids
        ),
    }
    adaptive_rows = [row for row in public if row["arm"] == ARM_ADAPTIVE]
    adaptive_audit = {
        "stall_stop_rate": statistics.mean(bool(row["shadow_stopped_on_stall"]) for row in adaptive_rows),
        "median_shadow_evaluations": statistics.median(int(row["shadow_evaluations"]) for row in adaptive_rows),
        "median_main_evaluations": statistics.median(int(row["main_evaluations"]) for row in adaptive_rows),
    }
    primary_all_pass = all(value["pass"] for value in (p1, p2, p3, p4, p5))
    if primary_all_pass:
        interpretation = "unified: victim-first(1%) is the single flagship"
    elif not p2["pass"] and p2["fallback_GO1_holds_margin"]:
        interpretation = "half-unified: GO(1%) preserves the public return, victim-first remains controlled-only"
    else:
        interpretation = "not unified: retain the existing two-track account"

    analysis = {
        "counts": {
            "instances": len(all_ids),
            "triggered_instances": len(triggered_ids),
            "audit_rows": AUDIT_ROWS,
            "public_cells": len(public),
            "controlled_cells": len(controlled),
        },
        **audit,
        "P23-1": p1,
        "P23-2": p2,
        "P23-3": p3,
        "P23-4": p4,
        "P23-5": p5,
        "P23-6": p6,
        "P23-7": p7,
        "discipline_isolation": isolation,
        "adaptive_shadow_audit": adaptive_audit,
        "primary_P23_1_to_5_all_pass": primary_all_pass,
        "interpretation": interpretation,
        "holm_family": list(superiority),
    }
    _write_json(output / "ANALYSIS.json", analysis)
    print(f"finished: {output}")


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    sub = value.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    freeze.set_defaults(function=command_freeze)
    audit = sub.add_parser("audit")
    audit.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    audit.add_argument("--workers", type=int, default=8)
    audit.add_argument("--shard-index", type=int, default=0)
    audit.add_argument("--shard-count", type=int, default=1)
    audit.set_defaults(function=command_audit)
    run = sub.add_parser("run")
    run.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run.add_argument("--workers", type=int, default=8)
    run.add_argument("--shard-index", type=int, default=0)
    run.add_argument("--shard-count", type=int, default=1)
    run.set_defaults(function=command_run)
    analyse = sub.add_parser("analyse")
    analyse.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    analyse.set_defaults(function=command_analyse)
    return value


if __name__ == "__main__":
    arguments = parser().parse_args()
    arguments.function(arguments)
