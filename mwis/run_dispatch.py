from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from dispatch_scan import (
    C0,
    SLOW_ARMS,
    SLOW_BALANCED,
    SLOW_BATCH,
    SLOW_EFFECTIVE_HOLDER_SIZE,
    SLOW_GREEDY,
    SLOW_PADDING_WEIGHT,
    SLOW_SEQ,
    divide_metrics,
    public_structure_profile,
    run_slow_arms,
)
from engine_basic import read_graph


if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

HERE = Path(__file__).resolve().parent
ENGINE = HERE / "dispatch_scan.py"
BASELINE = HERE / "results/baseline"
OWNERSHIP = HERE / "results/ownership"
BASELINE_DIMACS = HERE / "results/baseline_dimacs"
UNIFIED = HERE / "results/unified"
ABLATION = HERE / "results/ablation"
DEFAULT_OUTPUT = HERE / "results/dispatch"

PUBLIC_INSTANCES = 186
TRIGGERED_INSTANCES = 80
DEPENDENCIES = (
    HERE / "blackbox_search.py",
    HERE / "scheduler_arms.py",
    HERE / "sequential_arms.py",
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


def _truth(value: object) -> bool:
    return str(value).lower() == "true"


def _safe(value: object) -> str:
    return str(value).replace(":", "-").replace("/", "-")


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
    if (output / "cache").exists() and any((output / "cache").rglob("*.json")):
        raise SystemExit("cache exists; refusing to rewrite freeze")
    unified = _load_source_freeze(UNIFIED)
    if len(unified["instances"]) != PUBLIC_INSTANCES:
        raise ValueError("public inventory drifted")
    if len(unified["triggered_instances"]) != TRIGGERED_INSTANCES:
        raise ValueError("triggered inventory drifted")
    if len(unified["planted_instances"]) < 3:
        raise ValueError("planted inventory is too small")
    frozen = {
        "schema_version": 1,
        "frozen_before_analysis_or_optimization": True,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "engine_sha256": _sha256(ENGINE),
        "runner_sha256": _sha256(HERE / "run_dispatch.py"),
        "dependency_sha256": {path.name: _sha256(path) for path in DEPENDENCIES},
        "source_sha256": {
            "baseline_raw": _sha256(BASELINE / "baseline_raw.csv"),
            "ownership_frozen": _sha256(OWNERSHIP / "FROZEN_SPEC.json"),
            "ownership_summary": _sha256(OWNERSHIP / "ownership_freeze_summary.csv"),
            "baseline_dimacs_raw": _sha256(BASELINE_DIMACS / "baseline_raw.csv"),
            "unified_frozen": _sha256(UNIFIED / "FROZEN_SPEC.json"),
            "unified_public_raw": _sha256(UNIFIED / "public_raw.csv"),
            "unified_analysis": _sha256(UNIFIED / "ANALYSIS.json"),
            "ablation_frozen": _sha256(ABLATION / "FROZEN_SPEC.json"),
            "ablation_analysis": _sha256(ABLATION / "ANALYSIS.json"),
        },
        "instances": unified["instances"],
        "triggered_instances": unified["triggered_instances"],
        "public_search_seeds": unified["search_seeds"],
        "total_budget": unified["total_budget"],
        "C0": C0,
        "m_i_definition": "victim_block_size_times_min_weight_sorted_defence_vertices_to_gate_weight",
        "dispatch_tie_margin": 0.01,
        "slow_instances": unified["planted_instances"][:3],
        "slow_search_seeds": list(range(800, 810)),
        "slow_arms": list(SLOW_ARMS),
        "slow_batch": SLOW_BATCH,
        "slow_effective_holder_size": SLOW_EFFECTIVE_HOLDER_SIZE,
        "slow_padding_weight": SLOW_PADDING_WEIGHT,
        "slow_budget_split": {"probe": 300, "main": 21_000, "shadow": 8_700},
        "p25_3_attainment_threshold": 27,
        "expected": {
            "scan_instances": PUBLIC_INSTANCES,
            "dispatch_instances": TRIGGERED_INSTANCES,
            "slow_groups": 30,
            "slow_cells": 90,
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
        "runner_sha256": HERE / "run_dispatch.py",
    }
    for field, source in checks.items():
        if _sha256(source) != frozen[field]:
            raise SystemExit(f"critical input drifted: {field}")
    for source in DEPENDENCIES:
        if _sha256(source) != frozen["dependency_sha256"][source.name]:
            raise SystemExit(f"dependency drifted: {source.name}")
    source_paths = {
        "baseline_raw": BASELINE / "baseline_raw.csv",
        "ownership_frozen": OWNERSHIP / "FROZEN_SPEC.json",
        "ownership_summary": OWNERSHIP / "ownership_freeze_summary.csv",
        "baseline_dimacs_raw": BASELINE_DIMACS / "baseline_raw.csv",
        "unified_frozen": UNIFIED / "FROZEN_SPEC.json",
        "unified_public_raw": UNIFIED / "public_raw.csv",
        "unified_analysis": UNIFIED / "ANALYSIS.json",
        "ablation_frozen": ABLATION / "FROZEN_SPEC.json",
        "ablation_analysis": ABLATION / "ANALYSIS.json",
    }
    for field, source in source_paths.items():
        if _sha256(source) != frozen["source_sha256"][field]:
            raise SystemExit(f"source drifted: {field}")
    for instance in frozen["instances"] + frozen["slow_instances"]:
        source = HERE / str(instance["graph_path"])
        if _sha256(source) != instance["graph_sha256"]:
            raise SystemExit(f"graph drifted: {instance['graph_path']}")
    return frozen


def _scan_task(instance: dict[str, object]) -> dict[str, object]:
    graph = read_graph(HERE / str(instance["graph_path"]))
    divide = divide_metrics(graph, C0)
    profile = public_structure_profile(graph)
    return {
        "dataset": instance["dataset"],
        "family": instance["family"],
        "source_subfamily": instance["source_subfamily"],
        "instance_id": instance["instance_id"],
        "behavior_triggered": bool(instance["behavior_triggered"]),
        **{field: value for field, value in divide.items() if field != "gate_records"},
        **profile,
        "gate_records": divide["gate_records"],
    }


def _scan_name(instance: dict[str, object]) -> str:
    return f"S-{_safe(instance['instance_id'])}.json"


def _slow_task(task: tuple[dict[str, object], int, int]) -> dict[str, object]:
    instance, seed, budget = task
    graph = read_graph(HERE / str(instance["graph_path"]))
    rows = []
    for result in run_slow_arms(
        graph,
        seed,
        budget,
        holder=int(instance["holder_blocks"][0]),
        effective_holder_size=SLOW_EFFECTIVE_HOLDER_SIZE,
    ):
        rows.append(
            {
                "graph_seed": int(instance["graph_seed"]),
                "instance_id": f"slow-planted:{instance['graph_seed']}",
                "seed": seed,
                "arm": result["arm"],
                "core_score": float(result["core_score"]),
                "objective_score": float(result["objective_score"]),
                "known_core_value": float(instance["dseq_value"]),
                "attained_155": float(result["core_score"]) + TOL
                >= float(instance["dseq_value"]),
                "selected_padding": int(result["selected_padding"]),
                "final_locked_count": int(result["final_locked_count"]),
                "gate_closures": int(result["gate_closures"]),
                "resources": ";".join(map(str, result["resources"])),
                "probe_evaluations": int(result["probe_evaluations"]),
                "main_evaluations": int(result["main_evaluations"]),
                "shadow_evaluations": int(result["shadow_evaluations"]),
                "evaluations": int(result["evaluations"]),
                "triggered": result.get("triggered"),
                "shadow_safe": result.get("shadow_safe"),
                "effective_holder_size": int(result["effective_holder_size"]),
                "protective_order": ";".join(map(str, result.get("protective_order", []))),
                "victim_order": ";".join(map(str, result.get("victim_order", []))),
                "main_core_score": result.get("main_core_score"),
                "shadow_core_score": result.get("shadow_core_score"),
            }
        )
    return {"rows": rows}


def _slow_name(task: tuple[dict[str, object], int, int]) -> str:
    return f"T-slow-{task[0]['graph_seed']}-seed-{task[1]}.json"


def _run_cached(
    tasks: Sequence[object],
    cache: Path,
    worker,
    name_fn,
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


def command_scan(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    frozen = _load_frozen(output)
    tasks = _shard(frozen["instances"], args.shard_index, args.shard_count)
    started = time.perf_counter()
    _run_cached(
        tasks,
        output / "cache/scan",
        _scan_task,
        _scan_name,
        args.workers,
        "structure scan",
    )
    manifest = {
        "frozen_spec_sha256": _sha256(output / "FROZEN_SPEC.json"),
        "scan_instances": len(list((output / "cache/scan").glob("*.json"))),
        "workers": args.workers,
        "elapsed_seconds_this_invocation": time.perf_counter() - started,
    }
    name = "SCAN_MANIFEST.json" if args.shard_count == 1 else f"SCAN_MANIFEST_SHARD_{args.shard_index:02d}.json"
    _write_json(output / name, manifest)
    print(f"finished: {output}")


def command_run(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    frozen = _load_frozen(output)
    tasks = [
        (instance, int(seed), int(frozen["total_budget"]))
        for instance in frozen["slow_instances"]
        for seed in frozen["slow_search_seeds"]
    ]
    tasks = _shard(tasks, args.shard_index, args.shard_count)
    started = time.perf_counter()
    _run_cached(
        tasks,
        output / "cache/slow",
        _slow_task,
        _slow_name,
        args.workers,
        "slow-clock groups",
    )
    cached = list((output / "cache/slow").glob("*.json"))
    cells = sum(len(json.loads(path.read_text(encoding="utf-8"))["rows"]) for path in cached)
    manifest = {
        "frozen_spec_sha256": _sha256(output / "FROZEN_SPEC.json"),
        "slow_groups": len(cached),
        "slow_cells": cells,
        "workers": args.workers,
        "elapsed_seconds_this_invocation": time.perf_counter() - started,
    }
    name = "RUN_MANIFEST.json" if args.shard_count == 1 else f"RUN_MANIFEST_SHARD_{args.shard_index:02d}.json"
    _write_json(output / name, manifest)
    print(f"finished: {output}")


def _load_scan(output: Path) -> list[dict[str, object]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((output / "cache/scan").glob("*.json"))
    ]


def _load_slow(output: Path) -> list[dict[str, object]]:
    rows = []
    for path in sorted((output / "cache/slow").glob("*.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8"))["rows"])
    rows.sort(key=lambda row: (int(row["graph_seed"]), int(row["seed"]), SLOW_ARMS.index(str(row["arm"]))))
    return rows


def _public_means() -> tuple[dict[str, float], dict[str, float]]:
    balanced: dict[str, list[float]] = {}
    for source in (BASELINE / "baseline_raw.csv", BASELINE_DIMACS / "baseline_raw.csv"):
        for row in _read_csv(source):
            balanced.setdefault(row["instance_id"], []).append(float(row["balanced_score"]))
    seq: dict[str, list[float]] = {}
    for row in _read_csv(UNIFIED / "public_raw.csv"):
        if row["arm"] == "victim-first(1%)-fixed-shadow":
            seq.setdefault(row["instance_id"], []).append(float(row["final_score"]))
    balanced_mean = {key: statistics.mean(values) for key, values in balanced.items()}
    seq_mean = {key: statistics.mean(values) for key, values in seq.items()}
    if len(balanced_mean) != PUBLIC_INSTANCES or len(seq_mean) != PUBLIC_INSTANCES:
        raise ValueError("public outcome inventory drifted")
    if any(len(values) != 10 for values in balanced.values()) or any(len(values) != 10 for values in seq.values()):
        raise ValueError("public outcomes are not ten-seed means")
    return balanced_mean, seq_mean


def _quartiles(values: Sequence[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], values[0]
    result = statistics.quantiles(values, n=4, method="inclusive")
    return result[0], result[2]


def _profile_rows(dispatch: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    metrics = (
        "min_block_size",
        "median_block_size",
        "max_block_size",
        "block_size_cv",
        "contested_density",
        "median_suppressor_block_size",
        "median_suppressor_block_fraction",
        "M_hard",
        "M_soft",
    )
    regimes = {
        "order-win": [row for row in dispatch if row["outcome"] == "order-win"],
        "tie": [row for row in dispatch if row["outcome"] == "tie"],
        "balanced-win": [row for row in dispatch if row["outcome"] == "balanced-win"],
        "share-sufficient": [row for row in dispatch if row["outcome"] != "order-win"],
    }
    rows = []
    for regime, values in regimes.items():
        for metric in metrics:
            observed = [float(row[metric]) for row in values if row[metric] is not None]
            q1, q3 = (None, None) if not observed else _quartiles(observed)
            rows.append(
                {
                    "regime": regime,
                    "instances": len(values),
                    "metric": metric,
                    "observed": len(observed),
                    "median": None if not observed else statistics.median(observed),
                    "q1": q1,
                    "q3": q3,
                }
            )
    return rows


def _plot_m(path: Path, scan: Sequence[dict[str, object]]) -> None:
    hard = Counter(int(row["M_hard"]) for row in scan)
    soft = Counter(int(row["M_soft"]) for row in scan)
    domain = sorted(set(hard) | set(soft))
    x = list(range(len(domain)))
    width = 0.38
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar([value - width / 2 for value in x], [hard[v] for v in domain], width, label="M_hard")
    ax.bar([value + width / 2 for value in x], [soft[v] for v in domain], width, label="M_soft")
    ax.set_xticks(x, domain)
    ax.set_xlabel("Mismatch count M(a)")
    ax.set_ylabel("Public instances")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_profiles(path: Path, profiles: Sequence[dict[str, object]]) -> None:
    chosen = ("median_block_size", "contested_density", "median_suppressor_block_size")
    labels = ("Median block size", "Contested-node density", "Median suppressor size")
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.8))
    for ax, metric, label in zip(axes, chosen, labels):
        values = {
            row["regime"]: row["median"]
            for row in profiles
            if row["metric"] == metric and row["regime"] in {"order-win", "share-sufficient"}
        }
        names = ["order-win", "share-sufficient"]
        ax.bar(names, [0.0 if values[name] is None else float(values[name]) for name in names])
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_slow(path: Path, rows: Sequence[dict[str, object]]) -> None:
    grouped = {arm: [float(row["core_score"]) for row in rows if row["arm"] == arm] for arm in SLOW_ARMS}
    medians = [statistics.median(grouped[arm]) for arm in SLOW_ARMS]
    errors = []
    for arm, median in zip(SLOW_ARMS, medians):
        q1, q3 = _quartiles(grouped[arm])
        errors.append((median - q1, q3 - median))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(
        range(3),
        medians,
        yerr=[[value[0] for value in errors], [value[1] for value in errors]],
        capsize=3,
    )
    ax.axhline(155.0, color="black", linestyle="--", linewidth=1, label="core optimum 155")
    ax.set_xticks(range(3), SLOW_ARMS)
    ax.set_ylabel("Core MWIS score (median, IQR)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_tree(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box = dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#555555")
    leaf = dict(boxstyle="round,pad=0.35", facecolor="#EAF4F8", edgecolor="#2A6F97")
    nodes = {
        "q1": (0.50, 0.90, "Q1  Divide check\nM_hard > 0?"),
        "q2": (0.50, 0.67, "Q2  Fast other-holder clock\nM_soft > 0 / observable fast clock?"),
        "q3": (0.50, 0.43, "Q3  Defence reachable and slow clock\nG4 / certificate holds?"),
        "d": (0.15, 0.67, "Repair Divide first\nbad divide: 102.5"),
        "s": (0.85, 0.47, "Use victim-first + shadow\n155 controlled; public gain"),
        "b": (0.32, 0.14, "Use balanced\nslow clock; LLM reversible"),
        "f": (0.72, 0.14, "Guarded fallback / abstain\nNatural G4 failure; shadow safety"),
    }
    for key in ("q1", "q2", "q3"):
        x, y, text = nodes[key]
        ax.text(x, y, text, ha="center", va="center", bbox=box)
    for key in ("d", "s", "b", "f"):
        x, y, text = nodes[key]
        ax.text(x, y, text, ha="center", va="center", bbox=leaf)

    def arrow(start, end, label, offset=(0, 0)):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color="#555555", lw=1.4))
        ax.text((start[0] + end[0]) / 2 + offset[0], (start[1] + end[1]) / 2 + offset[1], label, ha="center", va="center")

    arrow((0.45, 0.85), (0.22, 0.72), "yes", (-0.02, 0.02))
    arrow((0.50, 0.85), (0.50, 0.73), "no", (0.03, 0.00))
    arrow((0.57, 0.62), (0.78, 0.51), "yes", (0.02, 0.02))
    arrow((0.50, 0.61), (0.50, 0.49), "no", (0.03, 0.00))
    arrow((0.46, 0.38), (0.35, 0.20), "yes", (-0.03, 0.00))
    arrow((0.54, 0.38), (0.68, 0.20), "no", (0.03, 0.00))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def command_analyse(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    frozen = _load_frozen(output)
    scan = _load_scan(output)
    slow = _load_slow(output)
    expected = frozen["expected"]
    if len(scan) != int(expected["scan_instances"]):
        raise ValueError(f"scan incomplete: {len(scan)}/{expected['scan_instances']}")
    if len({str(row["instance_id"]) for row in scan}) != len(scan):
        raise ValueError("scan contains duplicate instances")
    if len(slow) != int(expected["slow_cells"]):
        raise ValueError(f"slow run incomplete: {len(slow)}/{expected['slow_cells']}")
    if len({(int(row["graph_seed"]), int(row["seed"]), str(row["arm"])) for row in slow}) != len(slow):
        raise ValueError("slow run contains duplicate cells")
    if any(int(row["evaluations"]) != int(frozen["total_budget"]) for row in slow):
        raise ValueError("slow-clock budget mismatch")
    seq_slow = [row for row in slow if row["arm"] == SLOW_SEQ]
    if any(not bool(row["shadow_safe"]) for row in seq_slow):
        raise ValueError("slow victim-first shadow safety violation")

    hard_zero = sum(int(row["M_hard"]) == 0 for row in scan)
    gate_instances = [row for row in scan if int(row["gate_count"]) > 0]
    hard_zero_gated = sum(int(row["M_hard"]) == 0 for row in gate_instances)
    p1 = {
        "pass": hard_zero / len(scan) >= 0.90,
        "hard_zero_instances": hard_zero,
        "instances": len(scan),
        "hard_zero_rate": hard_zero / len(scan),
        "gated_instances": len(gate_instances),
        "hard_zero_gated_instances": hard_zero_gated,
        "hard_zero_gated_rate": 1.0 if not gate_instances else hard_zero_gated / len(gate_instances),
        "total_gates": sum(int(row["gate_count"]) for row in scan),
        "total_M_hard": sum(int(row["M_hard"]) for row in scan),
        "total_M_soft": sum(int(row["M_soft"]) for row in scan),
    }
    distributions = []
    pairs = Counter((int(row["M_hard"]), int(row["M_soft"])) for row in scan)
    for (hard, soft), count in sorted(pairs.items()):
        distributions.append(
            {
                "M_hard": hard,
                "M_soft": soft,
                "instances": count,
                "fraction": count / len(scan),
            }
        )

    balanced, seq = _public_means()
    triggered = set(map(str, frozen["triggered_instances"]))
    scan_by_id = {str(row["instance_id"]): row for row in scan}
    dispatch = []
    margin = float(frozen["dispatch_tie_margin"])
    for instance_id in sorted(triggered):
        base = balanced[instance_id]
        order = seq[instance_id]
        relative = (order - base) / max(abs(base), TOL)
        outcome = "order-win" if relative > margin + TOL else "balanced-win" if relative < -margin - TOL else "tie"
        dispatch.append(
            {
                **{field: value for field, value in scan_by_id[instance_id].items() if field != "gate_records"},
                "balanced_mean": base,
                "VICTIM_FIRST_mean": order,
                "order_minus_balanced": order - base,
                "relative_difference": relative,
                "outcome": outcome,
            }
        )
    if len(dispatch) != int(expected["dispatch_instances"]):
        raise ValueError("dispatch inventory drifted")
    eligible = [row for row in dispatch if row["median_suppressor_block_size"] is not None]
    if len(eligible) >= 3:
        predictor = [-float(row["median_suppressor_block_size"]) for row in eligible]
        response = [float(row["relative_difference"]) for row in eligible]
        if len(set(predictor)) > 1 and len(set(response)) > 1:
            test = spearmanr(predictor, response, alternative="greater")
            rho = float(test.statistic)
            p_value = float(test.pvalue)
            identifiable = math.isfinite(rho) and math.isfinite(p_value)
        else:
            rho = p_value = math.nan
            identifiable = False
    else:
        rho = p_value = math.nan
        identifiable = False
    p2 = {
        "pass": identifiable and rho > 0 and p_value < 0.05,
        "eligible_instances": len(eligible),
        "triggered_instances": len(dispatch),
        "coverage": len(eligible) / len(dispatch),
        "rho_minus_suppressor_size_vs_order_gain": None if not identifiable else rho,
        "p_one_sided": None if not identifiable else p_value,
        "outcome_counts": dict(Counter(str(row["outcome"]) for row in dispatch)),
        "median_relative_difference": statistics.median(float(row["relative_difference"]) for row in dispatch),
        "fallback_interpretation": None
        if identifiable and rho > 0 and p_value < 0.05
        else "theory-level dispatch rule; practical default victim-first with greedy shadow",
    }
    profiles = _profile_rows(dispatch)

    slow_by_arm = {arm: [row for row in slow if row["arm"] == arm] for arm in SLOW_ARMS}
    attained = {arm: sum(bool(row["attained_155"]) for row in values) for arm, values in slow_by_arm.items()}
    median_core = {arm: statistics.median(float(row["core_score"]) for row in values) for arm, values in slow_by_arm.items()}
    threshold = int(frozen["p25_3_attainment_threshold"])
    p3 = {
        "pass": attained[SLOW_BALANCED] >= threshold
        and attained[SLOW_SEQ] >= threshold
        and (len(slow_by_arm[SLOW_GREEDY]) - attained[SLOW_GREEDY]) >= threshold
        and median_core[SLOW_SEQ] + TOL >= median_core[SLOW_BALANCED],
        "attained_155": attained,
        "median_core_score": median_core,
        "registered_threshold": threshold,
        "seq_shadow_safety_violations": sum(not bool(row["shadow_safe"]) for row in seq_slow),
    }
    slow_summary = []
    for arm in SLOW_ARMS:
        values = [float(row["core_score"]) for row in slow_by_arm[arm]]
        q1, q3 = _quartiles(values)
        slow_summary.append(
            {
                "arm": arm,
                "cells": len(values),
                "median_core_score": statistics.median(values),
                "q1_core_score": q1,
                "q3_core_score": q3,
                "attained_155": attained[arm],
                "median_locked_gates": statistics.median(int(row["final_locked_count"]) for row in slow_by_arm[arm]),
                "median_holder_resource": statistics.median(int(str(row["resources"]).split(";")[0]) for row in slow_by_arm[arm]),
            }
        )

    unified_analysis = json.loads((UNIFIED / "ANALYSIS.json").read_text(encoding="utf-8"))
    ablation_analysis = json.loads((ABLATION / "ANALYSIS.json").read_text(encoding="utf-8"))
    evidence = [
        {
            "leaf": "divide-repair",
            "condition": "M_hard > 0",
            "action": "repair ownership before scheduling",
            "controlled_evidence": "bad divide: victim-first and balanced both 102.5",
            "public_or_llm_evidence": f"public hard-zero check {p1['hard_zero_rate']:.1%}",
        },
        {
            "leaf": "sequence",
            "condition": "M_hard=0 and fast other-holder clock",
            "action": "victim-first(1%) with greedy shadow",
            "controlled_evidence": "sequential 155 vs parallel 147.5",
            "public_or_llm_evidence": f"triggered median +{100*unified_analysis['P23-1']['median_relative_difference']:.2f}% vs greedy",
        },
        {
            "leaf": "share",
            "condition": "M_hard=M_soft=0, G4 reachable, slow holder clock",
            "action": "balanced minimum-share guarantee",
            "controlled_evidence": f"slow clock balanced {attained[SLOW_BALANCED]}/30 at 155",
            "public_or_llm_evidence": "LLM rewrite is reversible; place in share branch",
        },
        {
            "leaf": "guarded-fallback",
            "condition": "G4/certificate fails or structure unreadable",
            "action": "bounded guard then fallback; retain shadow",
            "controlled_evidence": "natural G4 failure is outside D-seq guarantee",
            "public_or_llm_evidence": f"shadow safety violations {len(unified_analysis['P23-4']['violations'])}",
        },
    ]

    scan_rows = []
    gate_rows = []
    for row in scan:
        scan_rows.append({field: value for field, value in row.items() if field != "gate_records"})
        gate_rows.extend(
            {
                "instance_id": row["instance_id"],
                "family": row["family"],
                **gate,
            }
            for gate in row["gate_records"]
        )
    _write_csv(output / "divide_scan.csv", scan_rows)
    if gate_rows:
        _write_csv(output / "divide_gate_records.csv", gate_rows)
    _write_csv(output / "m_distribution.csv", distributions)
    _write_csv(output / "dispatch_instance.csv", dispatch)
    _write_csv(output / "regime_profiles.csv", profiles)
    _write_csv(output / "slow_clock_raw.csv", slow)
    _write_csv(output / "slow_clock_summary.csv", slow_summary)
    _write_csv(output / "evidence_table.csv", evidence)
    _plot_m(output / "m_distribution.png", scan)
    _plot_profiles(output / "regime_profiles.png", profiles)
    _plot_slow(output / "slow_clock.png", slow)
    _plot_tree(output / "dispatch_tree.png")

    analysis = {
        "counts": {
            "scan_instances": len(scan),
            "dispatch_instances": len(dispatch),
            "slow_groups": len({(row['graph_seed'], row['seed']) for row in slow}),
            "slow_cells": len(slow),
            "divide_gate_records": len(gate_rows),
        },
        "P25-1": p1,
        "P25-2": p2,
        "P25-3": p3,
        "all_registered_pass": p1["pass"] and p2["pass"] and p3["pass"],
        "m_distribution": distributions,
        "slow_summary": slow_summary,
        "ablation_primary_pass_reference": ablation_analysis["all_primary_pass"],
    }
    _write_json(output / "ANALYSIS.json", analysis)

    print(f"finished: {output}")


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    sub = value.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    freeze.set_defaults(func=command_freeze)
    scan = sub.add_parser("scan")
    scan.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    scan.add_argument("--workers", type=int, default=1)
    scan.add_argument("--shard-index", type=int, default=0)
    scan.add_argument("--shard-count", type=int, default=1)
    scan.set_defaults(func=command_scan)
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
