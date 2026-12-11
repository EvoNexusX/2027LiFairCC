from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Iterable, Sequence

from graph import GraphSpec, MWISConfig, run_mwis


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "results" / "planted"
CORE_ARMS = ("A1", "A2", "A3", "A4", "A5", "A6")


@dataclass(frozen=True)
class RunCase:
    experiment: str
    config: MWISConfig

    @property
    def case_id(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        digest = hashlib.blake2b(payload.encode(), digest_size=7).hexdigest()
        graph = self.config.graph.name.replace("/", "-")
        return (
            f"{self.experiment}-{graph}-{self.config.arm}-"
            f"{self.config.scheduler}-{self.config.optimizer}-"
            f"s{self.config.seed}-{digest}"
        )


def graph_catalogue() -> dict[str, GraphSpec]:
    return {
        "planted": GraphSpec(
            "planted-k8-m12", "planted", 8, 12, 4.5, 64
        ),
        "unit_disk": GraphSpec(
            "unitdisk-k6-m5", "unit_disk", 6, 5, 3.5, 30
        ),
        "sbm": GraphSpec(
            "sbm-k8-m12", "sbm", 8, 12, 4.5, 64,
            auxiliary_per_community=10, boundary_density=0.015,
        ),
        "ba": GraphSpec(
            "ba-k8-m12", "ba", 8, 12, 4.5, 64,
            auxiliary_per_community=10,
        ),
        "heterogeneous": GraphSpec(
            "planted-heterogeneous-k8", "planted", 8, 12, 4.5, 4,
            center_weight=8.0,
            peripheral_sizes=(6, 8, 10, 14, 18, 22, 26),
        ),
    }


def _case(
    experiment: str,
    graph: GraphSpec,
    arm: str,
    seed: int,
    budget: int,
    scheduler: str = "balanced",
    optimizer: str = "local",
    proposal: str = "best",
    exchange_radius: int = 3,
) -> RunCase:
    return RunCase(
        experiment,
        MWISConfig(
            graph=graph,
            arm=arm,
            scheduler=scheduler,
            optimizer=optimizer,
            proposal=proposal,
            seed=seed,
            graph_seed=seed,
            max_evaluations=budget,
            exchange_radius=exchange_radius,
        ),
    )


def build_cases(profile: str, budget_override: int | None = None) -> list[RunCase]:
    graphs = graph_catalogue()
    cases: list[RunCase] = []

    if profile == "smoke":
        budget = budget_override or 5_000
        return [_case("smoke", graphs["planted"], arm, 0, budget) for arm in CORE_ARMS]

    if profile == "pilot":
        budget = budget_override or 15_000
        for seed in range(3):
            cases.extend(
                _case("core", graphs["planted"], arm, seed, budget)
                for arm in CORE_ARMS
            )
            for arm in ("A1", "A4"):
                cases.extend(
                    _case("scheduler", graphs["planted"], arm, seed, budget, scheduler=scheduler)
                    for scheduler in ("greedy", "rr")
                )
            cases.extend(
                _case("dimension", graphs["planted"], arm, seed, budget)
                for arm in ("A1D", "A4D")
            )
            cases.extend(
                _case(
                    "heterogeneous", graphs["heterogeneous"], arm, seed, budget,
                    scheduler="rr",
                )
                for arm in CORE_ARMS
            )
        return cases

    if profile not in {"formal", "full"}:
        raise ValueError(f"unknown profile: {profile}")

    budget = budget_override or 30_000
    for graph in (graphs["planted"], graphs["unit_disk"], graphs["sbm"]):
        for seed in range(30):
            cases.extend(_case("core", graph, arm, seed, budget) for arm in CORE_ARMS)

    for seed in range(30):
        cases.extend(
            _case(
                "heterogeneous", graphs["heterogeneous"], arm, seed, budget,
                scheduler="rr",
            )
            for arm in CORE_ARMS
        )

    for seed in range(30):
        for arm in ("A1", "A4"):
            cases.extend(
                _case("scheduler", graphs["planted"], arm, seed, budget, scheduler=scheduler)
                for scheduler in ("greedy", "rr")
            )

    for seed in range(30):
        cases.extend(
            _case("dimension", graphs["planted"], arm, seed, budget)
            for arm in ("A1D", "A4D")
        )

    for seed in range(20):
        cases.extend(
            _case("random_proposal", graphs["planted"], arm, seed, budget, proposal="random")
            for arm in ("A1", "A4", "A5")
        )
    for seed in range(15):
        for optimizer in ("ea", "exchange"):
            cases.extend(
                _case("optimizer", graphs["planted"], arm, seed, budget, optimizer=optimizer)
                for arm in ("A1", "A4", "A5")
            )

    for gate_weight in (3.5, 6.5, 9.5):
        graph = replace(graphs["planted"], name=f"dose-W{gate_weight:g}", gate_weight=gate_weight)
        for seed in range(10):
            cases.extend(
                _case("dose", graph, arm, seed, budget)
                for arm in ("A1", "A4", "A5")
            )
    for condition in ("b0_weight", "no_gate"):
        graph = replace(
            graphs["planted"], name=f"b0-{condition}", condition=condition
        )
        for seed in range(10):
            cases.extend(
                _case("boundary", graph, arm, seed, budget)
                for arm in ("A1", "A4", "A5")
            )

    if profile == "full":
        for gate_weight in (3.5, 6.5, 9.5):
            graph = replace(
                graphs["planted"], name=f"radius-W{gate_weight:g}", gate_weight=gate_weight
            )
            for radius in range(2, 11):
                for seed in range(10):
                    cases.extend(
                        _case(
                            "radius", graph, arm, seed, budget,
                            optimizer="exchange", exchange_radius=radius,
                        )
                        for arm in ("A1", "A4", "A5")
                    )
        for gate_weight in (3.5, 6.5, 9.5):
            coupled_m = math.ceil(2.5 * gate_weight)
            graph = replace(
                graphs["planted"],
                name=f"dose-coupled-W{gate_weight:g}-m{coupled_m}",
                gate_weight=gate_weight,
                m=coupled_m,
            )
            for seed in range(10):
                cases.extend(
                    _case("dose_coupled", graph, arm, seed, budget)
                    for arm in ("A1", "A4", "A5")
                )
        for seed in range(10):
            cases.extend(
                _case("ba", graphs["ba"], arm, seed, budget)
                for arm in CORE_ARMS
            )
    return cases


def build_standard_cases(
    input_dir: Path, seeds: int, budget: int
) -> list[RunCase]:
    paths = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".clq", ".col", ".mis", ".mwvc", ".txt"}
    )
    cases: list[RunCase] = []
    for path in paths:
        graph = GraphSpec(
            name=f"standard-{path.stem}", family="standard", k=3, m=1,
            gate_weight=1.0, center_size=1, source_path=str(path.resolve()),
        )
        for seed in range(seeds):
            cases.extend(
                _case("standard", graph, arm, seed, budget)
                for arm in CORE_ARMS
            )
    return cases


def _selected_vertices(mask: int) -> list[int]:
    vertices = []
    while mask:
        bit = mask & -mask
        vertices.append(bit.bit_length() - 1)
        mask ^= bit
    return vertices


def execute_case(case: RunCase) -> dict[str, object]:
    result = run_mwis(case.config)
    known = result.graph.metadata.get("known_optimum")
    return {
        "schema_version": 2,
        "case_id": case.case_id,
        "experiment": case.experiment,
        "config": asdict(case.config),
        "instance_id": result.graph.instance_id,
        "family": result.graph.family,
        "graph_n": result.graph.n,
        "graph_k": result.graph.k,
        "graph_metadata": result.graph.metadata,
        "known_optimum": known,
        "final_score": result.final_score,
        "optimality_ratio": None if known in {None, 0} else result.final_score / float(known),
        "evaluations": result.evaluations,
        "allocations": result.allocations,
        "resources": result.resources,
        "shares": [value / max(1, sum(result.resources)) for value in result.resources],
        "service_counts": result.service_counts,
        "max_service_gap": result.max_service_gap,
        "max_deprivation": result.max_deprivation,
        "max_unguaranteed_starvation": result.max_unguaranteed_starvation,
        "max_scheduled_waiting": result.max_scheduled_waiting,
        "l_max": result.l_max,
        "l_avg": result.l_avg,
        "lock_rate": result.lock_rate,
        "selected_vertices": _selected_vertices(result.final_selected),
        "gate_events": result.gate_events,
        "trace": result.trace,
        "structure_audit": result.structure_audit,
        "certificate_records": result.certificate_records,
        "guard_probe_evaluations": result.guard_probe_evaluations,
        "guard_wait_evaluations": result.guard_wait_evaluations,
        "guard_fallback_triggered": result.guard_fallback_triggered,
        "guard_fallback_reason": result.guard_fallback_reason,
        "wall_seconds": result.wall_seconds,
        "python": sys.version.split()[0],
    }


def _run_and_write(case: RunCase, run_dir: str) -> tuple[str, float]:
    destination = Path(run_dir) / f"{case.case_id}.json"
    payload = execute_case(case)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(temporary, destination)
    return case.case_id, float(payload["wall_seconds"])


def command_run(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    run_dir = output / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.profile == "standard":
        if not args.standard_dir:
            raise SystemExit("--profile standard requires --standard-dir")
        cases = []
    else:
        cases = build_cases(args.profile, args.budget)
    if args.standard_dir:
        cases.extend(build_standard_cases(args.standard_dir, args.standard_seeds, args.budget or 30_000))
    cases = [case for index, case in enumerate(cases) if index % args.machines == args.machine_index]
    if not args.overwrite:
        cases = [case for case in cases if not (run_dir / f"{case.case_id}.json").exists()]
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        return
    completed = 0
    elapsed = 0.0

    def run_sequentially() -> tuple[int, float]:
        done = 0
        worker_seconds = 0.0
        for case in cases:
            case_id, wall = _run_and_write(case, str(run_dir))
            done += 1
            worker_seconds += wall
        return done, worker_seconds

    if args.workers == 1:
        completed, elapsed = run_sequentially()
    else:
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(_run_and_write, case, str(run_dir)): case for case in cases}
                for future in as_completed(futures):
                    case_id, wall = future.result()
                    completed += 1
                    elapsed += wall
        except (OSError, PermissionError) as error:
            if completed:
                raise
            print(f"process workers unavailable ({error}); falling back to one worker")
            completed, elapsed = run_sequentially()


def _read_results(output: Path) -> list[dict[str, object]]:
    records = []
    for path in sorted((output / "runs").glob("*.json")):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError) as error:
            print(f"skip unreadable result {path}: {error}", file=sys.stderr)
    return records


def _row(record: dict[str, object]) -> dict[str, object]:
    config = record["config"]
    graph = config["graph"]
    events = record["gate_events"]
    self_owned = [event for event in events if event["owner"] == event["victim"]]
    external = [event for event in events if event["owner"] != event["victim"]]
    grabbed = [event for event in events if event["grab_time"] is not None]
    return {
        "case_id": record["case_id"],
        "experiment": record["experiment"],
        "instance_id": record["instance_id"],
        "family": record["family"],
        "graph_name": graph["name"],
        "condition": graph["condition"],
        "n": record["graph_n"],
        "k": record["graph_k"],
        "m": graph["m"],
        "peripheral_sizes": json.dumps(graph.get("peripheral_sizes", [])),
        "W": graph["gate_weight"],
        "arm": config["arm"],
        "scheduler": config["scheduler"],
        "optimizer": config["optimizer"],
        "proposal": config["proposal"],
        "exchange_radius": config["exchange_radius"],
        "seed": config["seed"],
        "graph_seed": config["graph_seed"],
        "budget": config["max_evaluations"],
        "evaluations": record["evaluations"],
        "final_score": record["final_score"],
        "known_optimum": record["known_optimum"],
        "optimality_ratio": record["optimality_ratio"],
        "l_max": record["l_max"],
        "l_avg": record["l_avg"],
        "lock_rate": record["lock_rate"],
        "natural_gate_count": len(events),
        "defended_gate_rate": (
            sum(event["defense_time"] is not None for event in events) / len(events)
            if events else None
        ),
        "self_owned_gate_rate": len(self_owned) / max(1, len(events)),
        "self_owned_lock_rate": (
            sum(bool(event["final_locked"]) for event in self_owned) / len(self_owned)
            if self_owned else None
        ),
        "external_lock_rate": (
            sum(bool(event["final_locked"]) for event in external) / len(external)
            if external else None
        ),
        "grabbed_gate_count": len(grabbed),
        "escaped_after_grab_rate": (
            sum(bool(event["unlock_times"]) for event in grabbed) / len(grabbed)
            if grabbed else None
        ),
        "min_weak_share": min(record["shares"][1:], default=0.0),
        "max_block_share": max(record["shares"], default=0.0),
        "served_block_count": sum(value > 0 for value in record["resources"]),
        "max_deprivation": max(record.get("max_deprivation", record["max_service_gap"]), default=0),
        "max_unguaranteed_starvation": max(
            record.get("max_unguaranteed_starvation", record.get("max_deprivation", ())),
            default=0,
        ),
        "max_scheduled_waiting": max(record.get("max_scheduled_waiting", ()), default=0),
        "wall_seconds": record["wall_seconds"],
    }


def _write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _median_groups(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    keys = (
        "experiment", "family", "graph_name", "condition", "arm",
        "scheduler", "optimizer", "proposal", "W", "exchange_radius",
    )
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    output = []
    for key, values in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        summary = dict(zip(keys, key))
        summary.update(
            runs=len(values),
            seeds=len({value["seed"] for value in values}),
            median_score=statistics.median(float(value["final_score"]) for value in values),
            median_optimality=_median_optional(value["optimality_ratio"] for value in values),
            median_l_max=statistics.median(float(value["l_max"]) for value in values),
            median_l_avg=statistics.median(float(value["l_avg"]) for value in values),
            median_lock_rate=statistics.median(float(value["lock_rate"]) for value in values),
            median_natural_gate_count=statistics.median(
                float(value["natural_gate_count"]) for value in values
            ),
            median_defended_gate_rate=_median_optional(
                value["defended_gate_rate"] for value in values
            ),
            median_deprivation=statistics.median(float(value["max_deprivation"]) for value in values),
            median_unguaranteed_starvation=statistics.median(
                float(value["max_unguaranteed_starvation"]) for value in values
            ),
            median_scheduled_waiting=statistics.median(
                float(value["max_scheduled_waiting"]) for value in values
            ),
            median_self_owned_gate_rate=statistics.median(
                float(value["self_owned_gate_rate"]) for value in values
            ),
            median_self_owned_lock_rate=_median_optional(
                value["self_owned_lock_rate"] for value in values
            ),
            median_wall_seconds=statistics.median(float(value["wall_seconds"]) for value in values),
        )
        output.append(summary)
    return output


def _median_optional(values: Iterable[object]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return statistics.median(finite) if finite else None


def _paired_arm_differences(
    rows: Sequence[dict[str, object]], left: str, right: str, metric: str
) -> list[float]:
    indexed = {
        (str(row["arm"]), int(row["seed"])): float(row[metric])
        for row in rows if row["arm"] in {left, right}
    }
    seeds = sorted(
        {seed for arm, seed in indexed if arm == left}
        & {seed for arm, seed in indexed if arm == right}
    )
    return [indexed[(left, seed)] - indexed[(right, seed)] for seed in seeds]


def _wilcoxon_greater(differences: Sequence[float]) -> float | None:
    if not differences or all(abs(value) <= 1e-12 for value in differences):
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(differences, alternative="greater").pvalue)
    except (ImportError, ValueError):
        return None


def _spearman(x: Sequence[float], y: Sequence[float]) -> tuple[float | None, float | None]:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None, None
    try:
        from scipy.stats import spearmanr
        result = spearmanr(x, y)
        return float(result.statistic), float(result.pvalue)
    except ImportError:
        return None, None


def _anytime_crossing(records: Sequence[dict[str, object]]) -> dict[str, object]:
    series: dict[str, dict[int, list[float]]] = {"A1": {}, "A5": {}}
    for record in records:
        if record["experiment"] != "core" or record["family"] != "planted":
            continue
        arm = record["config"]["arm"]
        if arm not in series:
            continue
        normalizer = float(record.get("known_optimum") or record["final_score"] or 1.0)
        for point in record["trace"]:
            series[arm].setdefault(int(point["checkpoint"]), []).append(
                float(point["score"]) / normalizer
            )
    checkpoints = sorted(set(series["A1"]) & set(series["A5"]))
    medians = {
        arm: {checkpoint: statistics.median(series[arm][checkpoint]) for checkpoint in checkpoints}
        for arm in series
    }
    early_lead = next(
        (checkpoint for checkpoint in checkpoints if medians["A1"][checkpoint] > medians["A5"][checkpoint]),
        None,
    )
    later_reversal = next(
        (
            checkpoint for checkpoint in checkpoints
            if early_lead is not None and checkpoint > early_lead
            and medians["A5"][checkpoint] > medians["A1"][checkpoint]
        ),
        None,
    )
    return {
        "observed": early_lead is not None and later_reversal is not None,
        "A1_early_lead_checkpoint": early_lead,
        "A5_reversal_checkpoint": later_reversal,
    }


def _criterion_summary(
    rows: Sequence[dict[str, object]], records: Sequence[dict[str, object]] = ()
) -> dict[str, object]:
    def criterion_status(observed: bool, seeds: int, minimum: int = 8) -> str:
        if seeds < minimum:
            return "insufficient-data"
        return "pass" if observed else "not-supported"

    core = [
        row for row in rows
        if row["experiment"] == "core" and row["family"] == "planted"
    ]
    core_seeds = len({int(row["seed"]) for row in core})
    by_arm = {
        arm: [row for row in core if row["arm"] == arm]
        for arm in CORE_ARMS
    }

    def arm_median(arm: str, metric: str) -> float | None:
        return _median_optional(row[metric] for row in by_arm.get(arm, []))

    scheduler_a1 = [
        row for row in rows
        if row["family"] == "planted" and row["arm"] == "A1"
        and (
            row["experiment"] == "scheduler"
            or (row["experiment"] == "core" and row["scheduler"] == "balanced")
        )
    ]
    scheduler_medians: dict[str, dict[str, float]] = {}
    for scheduler in ("greedy", "rr", "balanced"):
        values = [row for row in scheduler_a1 if row["scheduler"] == scheduler]
        if values:
            scheduler_medians[scheduler] = {
                "score": statistics.median(float(row["final_score"]) for row in values),
                "unguaranteed_starvation": statistics.median(
                    float(row["max_unguaranteed_starvation"]) for row in values
                ),
                "min_weak_share": statistics.median(
                    float(row["min_weak_share"]) for row in values
                ),
            }
    scheduler_as_arms = [{**row, "arm": row["scheduler"]} for row in scheduler_a1]
    balanced_minus_greedy = _paired_arm_differences(
        scheduler_as_arms, "balanced", "greedy", "final_score"
    )
    greedy_minus_balanced_starvation = _paired_arm_differences(
        scheduler_as_arms, "greedy", "balanced", "max_unguaranteed_starvation"
    )
    g1_score_p = _wilcoxon_greater(balanced_minus_greedy)
    g1_starvation_p = _wilcoxon_greater(greedy_minus_balanced_starvation)
    g1_observed = (
        {"greedy", "rr", "balanced"} <= set(scheduler_medians)
        and scheduler_medians["balanced"]["score"] >= scheduler_medians["rr"]["score"]
        and scheduler_medians["balanced"]["score"] > scheduler_medians["greedy"]["score"]
        and scheduler_medians["greedy"]["unguaranteed_starvation"]
        > scheduler_medians["balanced"]["unguaranteed_starvation"]
        and g1_score_p is not None and g1_score_p < 0.05
        and g1_starvation_p is not None and g1_starvation_p < 0.05
    )

    a1 = arm_median("A1", "final_score")
    a4 = arm_median("A4", "final_score")
    a5 = arm_median("A5", "final_score")
    locks = {arm: arm_median(arm, "lock_rate") for arm in ("A1", "A4", "A5")}
    all_arm_scores = {arm: arm_median(arm, "final_score") for arm in CORE_ARMS}
    a5_minus_a1 = _paired_arm_differences(core, "A5", "A1", "final_score")
    a5_minus_a4 = _paired_arm_differences(core, "A5", "A4", "final_score")
    a5_a1_p = _wilcoxon_greater(a5_minus_a1)
    a5_a4_p = _wilcoxon_greater(a5_minus_a4)
    opportunity = [float(row["l_avg"]) for row in core if row["known_optimum"] is not None]
    final_loss = [
        float(row["known_optimum"]) - float(row["final_score"])
        for row in core if row["known_optimum"] is not None
    ]
    opportunity_rho, opportunity_p = _spearman(opportunity, final_loss)
    crossing = _anytime_crossing(records)
    scheduler_a4 = [
        row for row in rows
        if row["family"] == "planted" and row["arm"] == "A4"
        and (
            row["experiment"] == "scheduler"
            or (row["experiment"] == "core" and row["scheduler"] == "balanced")
        )
    ]
    a4_scheduler_medians = {
        scheduler: statistics.median(
            float(row["final_score"])
            for row in scheduler_a4 if row["scheduler"] == scheduler
        )
        for scheduler in ("greedy", "rr", "balanced")
        if any(row["scheduler"] == scheduler for row in scheduler_a4)
    }
    a4_scheduler_range = (
        max(a4_scheduler_medians.values()) - min(a4_scheduler_medians.values())
        if a4_scheduler_medians else None
    )
    g2_observed = (
        None not in {a1, a4, a5}
        and a5 > a1 and a5 > a4
        and all_arm_scores["A4"] == min(
            value for value in all_arm_scores.values() if value is not None
        )
        and locks["A4"] is not None
        and locks["A4"] >= max(locks["A1"] or 0.0, locks["A5"] or 0.0)
        and a4_scheduler_range is not None and a4_scheduler_range <= 1e-9
        and crossing["observed"]
        and a5_a1_p is not None and a5_a1_p < 0.05
        and a5_a4_p is not None and a5_a4_p < 0.05
        and opportunity_rho is not None and opportunity_rho > 0
        and opportunity_p is not None and opportunity_p < 0.05
    )

    radius_rows = [row for row in rows if row["experiment"] == "radius"]
    radius_seeds = len({int(row["seed"]) for row in radius_rows})
    weights = sorted({float(row["W"]) for row in radius_rows})
    critical_radius: dict[str, dict[str, int | None]] = {"A1": {}, "A4": {}}
    radius_curves: dict[str, dict[str, dict[str, float]]] = {"A1": {}, "A4": {}}
    for arm in ("A1", "A4"):
        for weight in weights:
            candidates = [
                row for row in radius_rows
                if row["arm"] == arm and math.isclose(float(row["W"]), weight)
            ]
            medians = {
                radius: statistics.median(
                    float(row["lock_rate"])
                    for row in candidates if int(row["exchange_radius"]) == radius
                )
                for radius in sorted({int(row["exchange_radius"]) for row in candidates})
            }
            radius_curves[arm][str(weight)] = {str(radius): value for radius, value in medians.items()}
            critical_radius[arm][str(weight)] = next(
                (radius for radius, value in medians.items() if value <= 1e-12),
                None,
            )
    predicted_radius = {str(weight): math.ceil(weight) for weight in weights}
    g3_observed = bool(weights) and all(
        critical_radius[arm][str(weight)] == predicted_radius[str(weight)]
        for arm in ("A1", "A4") for weight in weights
    )

    def dose_gaps(experiment: str) -> dict[str, object]:
        selected = [row for row in rows if row["experiment"] == experiment]
        local_weights = sorted({float(row["W"]) for row in selected})
        medians = {
            arm: {
                weight: statistics.median(
                    float(row["final_score"])
                    for row in selected
                    if row["arm"] == arm and math.isclose(float(row["W"]), weight)
                )
                for weight in local_weights
                if any(
                    row["arm"] == arm and math.isclose(float(row["W"]), weight)
                    for row in selected
                )
            }
            for arm in ("A1", "A4", "A5")
        }
        common = sorted(set(medians["A1"]) & set(medians["A4"]) & set(medians["A5"]))
        gap_a1 = [medians["A5"][weight] - medians["A1"][weight] for weight in common]
        gap_a4 = [medians["A5"][weight] - medians["A4"][weight] for weight in common]
        monotone = (
            len(common) >= 2
            and all(right >= left for left, right in zip(gap_a1, gap_a1[1:]))
            and all(right >= left for left, right in zip(gap_a4, gap_a4[1:]))
        )
        return {"weights": common, "A5_minus_A1": gap_a1, "A5_minus_A4": gap_a4, "monotone": monotone}

    fixed_dose = dose_gaps("dose")
    coupled_dose = dose_gaps("dose_coupled")

    boundary = [row for row in rows if row["experiment"] == "boundary"]
    boundary_seeds = len({int(row["seed"]) for row in boundary})
    boundary_ranges: dict[str, float] = {}
    for condition in sorted({str(row["condition"]) for row in boundary}):
        medians = [
            statistics.median(
                float(row["final_score"])
                for row in boundary if row["condition"] == condition and row["arm"] == arm
            )
            for arm in ("A1", "A4", "A5")
            if any(row["condition"] == condition and row["arm"] == arm for row in boundary)
        ]
        if medians:
            boundary_ranges[condition] = max(medians) - min(medians)
    g4_observed = bool(boundary_ranges) and all(value <= 1e-9 for value in boundary_ranges.values())

    heterogeneous = [row for row in rows if row["experiment"] == "heterogeneous"]
    hetero_seeds = len({int(row["seed"]) for row in heterogeneous})
    hetero_medians = {
        arm: {
            "score": _median_optional(
                row["final_score"] for row in heterogeneous if row["arm"] == arm
            ),
            "self_owned_gate_rate": _median_optional(
                row["self_owned_gate_rate"] for row in heterogeneous if row["arm"] == arm
            ),
            "self_owned_lock_rate": _median_optional(
                row["self_owned_lock_rate"] for row in heterogeneous if row["arm"] == arm
            ),
        }
        for arm in ("A2", "A4", "A5")
    }
    hetero_a2 = hetero_medians["A2"]
    hetero_observed = (
        hetero_a2["score"] is not None
        and hetero_medians["A4"]["score"] is not None
        and hetero_medians["A5"]["score"] is not None
        and hetero_medians["A4"]["score"] < hetero_a2["score"] < hetero_medians["A5"]["score"]
        and hetero_a2["self_owned_gate_rate"] is not None
        and 0 < hetero_a2["self_owned_gate_rate"] < 1
        and hetero_a2["self_owned_lock_rate"] is not None
        and hetero_a2["self_owned_lock_rate"] >= 0.95
    )

    standard = [row for row in rows if row["experiment"] == "standard"]
    standard_groups: dict[tuple[str, int], list[dict[str, object]]] = {}
    for row in standard:
        standard_groups.setdefault(
            (str(row["graph_name"]), int(row["seed"])), []
        ).append(row)
    standard_pairs = []
    for (graph_name, seed), values in standard_groups.items():
        best = max(float(row["final_score"]) for row in values)
        scores = {
            str(row["arm"]): float(row["final_score"]) / max(best, 1e-300)
            for row in values
        }
        standard_pairs.append(
            {
                "graph_name": graph_name,
                "seed": seed,
                "gate_count": max(int(row["natural_gate_count"]) for row in values),
                "scores": scores,
            }
        )

    def standard_arm_medians(gated: bool) -> dict[str, float | None]:
        selected = [
            pair for pair in standard_pairs
            if (int(pair["gate_count"]) > 0) == gated
        ]
        return {
            arm: _median_optional(
                pair["scores"].get(arm)
                for pair in selected
            )
            for arm in CORE_ARMS
        }

    gated_pairs = [pair for pair in standard_pairs if int(pair["gate_count"]) > 0]
    a5_minus_a4_standard = [
        float(pair["scores"]["A5"]) - float(pair["scores"]["A4"])
        for pair in gated_pairs
        if {"A4", "A5"} <= set(pair["scores"])
    ]
    standard_by_graph = {}
    for graph_name in sorted({str(pair["graph_name"]) for pair in standard_pairs}):
        selected = [pair for pair in standard_pairs if pair["graph_name"] == graph_name]
        standard_by_graph[graph_name] = {
            "paired_seeds": len(selected),
            "gated_seeds": sum(int(pair["gate_count"]) > 0 for pair in selected),
            "median_gate_count": _median_optional(pair["gate_count"] for pair in selected),
            "max_gate_count": max((int(pair["gate_count"]) for pair in selected), default=0),
        }
    standard_a5_gated = [
        row for row in standard
        if row["arm"] == "A5" and int(row["natural_gate_count"]) > 0
    ]
    standard_summary = {
        "status": "descriptive" if standard_pairs else "not-run",
        "paired_graph_seeds": len(standard_pairs),
        "gated_graph_seeds": len(gated_pairs),
        "by_graph": standard_by_graph,
        "median_paired_best_ratio": {
            "gated": standard_arm_medians(True),
            "no_gate": standard_arm_medians(False),
        },
        "A5_minus_A4_on_gated_pairs": {
            "median": _median_optional(a5_minus_a4_standard),
            "positive_pairs": sum(value > 1e-12 for value in a5_minus_a4_standard),
            "negative_pairs": sum(value < -1e-12 for value in a5_minus_a4_standard),
            "wilcoxon_greater_p": _wilcoxon_greater(a5_minus_a4_standard),
        },
        "A5_mechanism_on_gated_runs": {
            "median_defended_gate_rate": _median_optional(
                row["defended_gate_rate"] for row in standard_a5_gated
            ),
            "median_max_block_share": _median_optional(
                row["max_block_share"] for row in standard_a5_gated
            ),
            "single_served_block_fraction": (
                sum(int(row["served_block_count"]) == 1 for row in standard_a5_gated)
                / len(standard_a5_gated)
                if standard_a5_gated else None
            ),
        },
    }

    a5_scheduled_waiting = arm_median("A5", "max_scheduled_waiting")
    a5_unguaranteed = arm_median("A5", "max_unguaranteed_starvation")
    greedy_unguaranteed = (
        scheduler_medians.get("greedy", {}).get("unguaranteed_starvation")
    )
    if core_seeds == 0 and standard:
        warning = "No planted core matrix in this directory; G1-G4 are not evaluated here."
    elif core_seeds < 8:
        warning = "Pilot/smoke results are descriptive only."
    else:
        warning = None
    return {
        "warning": warning,
        "planted_core_paired_seeds": core_seeds,
        "G1": {
            "status": criterion_status(g1_observed, core_seeds),
            "A1_scheduler_medians": scheduler_medians,
            "balanced_minus_greedy_score": {
                "median": _median_optional(balanced_minus_greedy),
                "wilcoxon_one_sided_p": g1_score_p,
            },
            "greedy_minus_balanced_unguaranteed_starvation": {
                "median": _median_optional(greedy_minus_balanced_starvation),
                "wilcoxon_one_sided_p": g1_starvation_p,
            },
        },
        "G2": {
            "status": criterion_status(g2_observed, core_seeds),
            "median_final_score": all_arm_scores,
            "median_lock_rate": locks,
            "paired_tests": {
                "A5_minus_A1": {"median": _median_optional(a5_minus_a1), "p": a5_a1_p},
                "A5_minus_A4": {"median": _median_optional(a5_minus_a4), "p": a5_a4_p},
            },
            "L_avg_vs_final_loss": {"spearman_rho": opportunity_rho, "p": opportunity_p},
            "anytime_crossing": crossing,
            "A4_scheduler_medians": a4_scheduler_medians,
            "A4_scheduler_range": a4_scheduler_range,
        },
        "G3": {
            "status": criterion_status(g3_observed, radius_seeds, minimum=5),
            "paired_seeds": radius_seeds,
            "predicted_ceil_W": predicted_radius,
            "observed_critical_radius": critical_radius,
            "median_lock_rate_curves": radius_curves,
            "fixed_m_terminal_gaps_descriptive": fixed_dose,
            "D2_coupled_terminal_gaps": coupled_dose,
        },
        "G4": {
            "status": criterion_status(g4_observed, boundary_seeds),
            "paired_seeds": boundary_seeds,
            "median_score_ranges": boundary_ranges,
        },
        "deprivation_split": {
            "A1_greedy_median_unguaranteed_starvation": greedy_unguaranteed,
            "A5_median_scheduled_finite_waiting": a5_scheduled_waiting,
            "A5_median_unguaranteed_starvation": a5_unguaranteed,
            "note": "Scheduled finite waiting and unguaranteed starvation are reported separately.",
        },
        "heterogeneous_A2_A4": {
            "status": criterion_status(hetero_observed, hetero_seeds),
            "paired_seeds": hetero_seeds,
            "medians": hetero_medians,
        },
        "standard_track": standard_summary,
    }


def _plot_results(records: Sequence[dict[str, object]], output: Path) -> None:
    cache = output / ".matplotlib-cache"
    cache.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output / "figures"
    figure_dir.mkdir(exist_ok=True)
    core = [record for record in records if record["experiment"] in {"core", "smoke"}]
    if core:
        best_final: dict[tuple[str, int], float] = {}
        for record in core:
            key = (str(record["config"]["graph"]["name"]), int(record["config"]["graph_seed"]))
            best_final[key] = max(best_final.get(key, 0.0), float(record["final_score"]))
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for arm in CORE_ARMS:
            points: dict[int, list[float]] = {}
            for record in core:
                if record["config"]["arm"] != arm:
                    continue
                key = (str(record["config"]["graph"]["name"]), int(record["config"]["graph_seed"]))
                normalizer = best_final[key] or 1.0
                for point in record["trace"]:
                    points.setdefault(int(point["checkpoint"]), []).append(float(point["score"]) / normalizer)
            if points:
                xs = sorted(points)
                ys = [statistics.median(points[x]) for x in xs]
                ax.plot(xs, ys, marker="o", markersize=2.5, linewidth=1.3, label=arm)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel("Evaluations")
        ax.set_ylabel("Median score / paired best final score")
        ax.set_title("MWIS ownership arms: anytime performance")
        ax.grid(alpha=0.25)
        ax.legend(ncol=3, frameon=False)
        fig.tight_layout()
        fig.savefig(figure_dir / "mwis_anytime.png", dpi=180)
        plt.close(fig)

    dose = [record for record in records if record["experiment"] == "dose"]
    if dose:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for arm in ("A1", "A4", "A5"):
            weights = sorted({float(record["config"]["graph"]["gate_weight"]) for record in dose})
            values = []
            for weight in weights:
                group = [
                    float(record["final_score"]) for record in dose
                    if record["config"]["arm"] == arm
                    and float(record["config"]["graph"]["gate_weight"]) == weight
                ]
                values.append(statistics.median(group) if group else math.nan)
            ax.plot(weights, values, marker="o", label=arm)
        ax.set_xlabel("Gate weight W (coordination demand)")
        ax.set_ylabel("Median final MWIS weight")
        ax.set_title("Fixed-m terminal scores (descriptive)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figure_dir / "mwis_dose_response.png", dpi=180)
        plt.close(fig)

    coupled_dose = [
        record for record in records if record["experiment"] == "dose_coupled"
    ]
    if coupled_dose:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        weights = sorted({
            float(record["config"]["graph"]["gate_weight"])
            for record in coupled_dose
        })
        for arm in ("A1", "A4"):
            gaps = []
            for weight in weights:
                a5 = [
                    float(record["final_score"]) for record in coupled_dose
                    if record["config"]["arm"] == "A5"
                    and math.isclose(
                        float(record["config"]["graph"]["gate_weight"]), weight
                    )
                ]
                comparison = [
                    float(record["final_score"]) for record in coupled_dose
                    if record["config"]["arm"] == arm
                    and math.isclose(
                        float(record["config"]["graph"]["gate_weight"]), weight
                    )
                ]
                gaps.append(
                    statistics.median(a5) - statistics.median(comparison)
                    if a5 and comparison else math.nan
                )
            ax.plot(weights, gaps, marker="o", label=f"A5 - {arm}")
        ax.set_xlabel("Gate weight W")
        ax.set_ylabel("Median terminal score gap")
        ax.set_title(r"Coupled severity track: $m=\lceil2.5W\rceil$")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figure_dir / "mwis_dose_coupled.png", dpi=180)
        plt.close(fig)

    scheduler_records = [
        record for record in records
        if record["config"]["arm"] in {"A1", "A4"}
        and (record["experiment"] == "scheduler" or (
            record["experiment"] == "core"
            and record["family"] == "planted"
            and record["config"]["scheduler"] == "balanced"
        ))
    ]
    if scheduler_records:
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True)
        for ax, arm in zip(axes, ("A1", "A4")):
            for index, scheduler in enumerate(("greedy", "rr", "balanced")):
                values = [
                    float(record["final_score"]) for record in scheduler_records
                    if record["config"]["arm"] == arm
                    and record["config"]["scheduler"] == scheduler
                ]
                if values:
                    ax.scatter([index] * len(values), values, s=18, alpha=0.75)
                    ax.scatter(index, statistics.median(values), marker="D", s=48)
            ax.set_xticks(range(3), ("greedy", "RR", "balanced"))
            ax.set_title(arm)
            ax.grid(axis="y", alpha=0.25)
        axes[0].set_ylabel("Final MWIS weight")
        fig.suptitle("Scheduler ablation")
        fig.tight_layout()
        fig.savefig(figure_dir / "mwis_scheduler_ablation.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.8, 4.0))
        for index, scheduler in enumerate(("greedy", "rr", "balanced")):
            values = [
                max(record.get("max_unguaranteed_starvation", ()), default=0)
                for record in scheduler_records
                if record["config"]["arm"] == "A1"
                and record["config"]["scheduler"] == scheduler
            ]
            if values:
                ax.scatter([index] * len(values), values, s=18, alpha=0.65)
                ax.scatter(index, statistics.median(values), marker="D", s=52)
        ax.set_xticks(range(3), ("greedy", "RR", "balanced"))
        ax.set_ylabel("Max evaluations without a service guarantee")
        ax.set_title("Unguaranteed starvation (A1 only)")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figure_dir / "mwis_unguaranteed_starvation.png", dpi=180)
        plt.close(fig)

    scheduled_records = [
        record for record in records
        if record["experiment"] == "core" and record["family"] == "planted"
        and record["config"]["arm"] in {"A1", "A5"}
        and record["config"]["scheduler"] == "balanced"
    ]
    if scheduled_records:
        fig, ax = plt.subplots(figsize=(5.8, 4.0))
        for index, arm in enumerate(("A1", "A5")):
            values = [
                max(record.get("max_scheduled_waiting", ()), default=0)
                for record in scheduled_records
                if record["config"]["arm"] == arm
            ]
            if values:
                ax.scatter([index] * len(values), values, s=18, alpha=0.65)
                ax.scatter(index, statistics.median(values), marker="D", s=52)
        ax.set_xticks(range(2), ("A1 balanced", "A5 topological"))
        ax.set_ylabel("Max evaluations under a service commitment")
        ax.set_title("Scheduled finite waiting")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figure_dir / "mwis_scheduled_finite_waiting.png", dpi=180)
        plt.close(fig)

    opportunity = [
        record for record in core
        if record.get("known_optimum") is not None
    ]
    if opportunity:
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), sharey=True)
        for ax, metric, label in (
            (axes[0], "l_avg", "$L_{avg}$ (primary)"),
            (axes[1], "l_max", "$L_{max}$ (worst case)"),
        ):
            for arm in CORE_ARMS:
                group = [record for record in opportunity if record["config"]["arm"] == arm]
                if group:
                    ax.scatter(
                        [float(record[metric]) for record in group],
                        [float(record["known_optimum"]) - float(record["final_score"]) for record in group],
                        label=arm, s=24, alpha=0.75,
                    )
            ax.set_xlabel(f"Structural opportunity loss {label}")
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Final optimum gap")
        axes[1].legend(ncol=2, frameon=False)
        fig.suptitle("Opportunity loss predicts outcome loss")
        fig.tight_layout()
        fig.savefig(figure_dir / "mwis_opportunity_loss.png", dpi=180)
        plt.close(fig)

    heterogeneous = [
        record for record in records if record["experiment"] == "heterogeneous"
    ]
    if heterogeneous:
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
        positions = list(range(len(CORE_ARMS)))
        scores = []
        for arm in CORE_ARMS:
            values = [
                float(record["final_score"]) for record in heterogeneous
                if record["config"]["arm"] == arm
            ]
            scores.append(statistics.median(values) if values else math.nan)
        axes[0].bar(positions, scores)
        axes[0].set_xticks(positions, CORE_ARMS)
        axes[0].set_ylabel("Median final MWIS weight")
        axes[0].set_title("Outcome")
        axes[0].grid(axis="y", alpha=0.25)

        width = 0.36
        self_owned_rates = []
        self_owned_locked_rates = []
        for arm in CORE_ARMS:
            arm_records = [
                record for record in heterogeneous
                if record["config"]["arm"] == arm
            ]
            ownership = []
            locked = []
            for record in arm_records:
                events = record["gate_events"]
                denominator = max(1, len(events))
                self_owned = [
                    event for event in events if event["owner"] == event["victim"]
                ]
                ownership.append(len(self_owned) / denominator)
                locked.append(
                    sum(bool(event["final_locked"]) for event in self_owned)
                    / denominator
                )
            self_owned_rates.append(
                statistics.median(ownership) if ownership else math.nan
            )
            self_owned_locked_rates.append(
                statistics.median(locked) if locked else math.nan
            )
        axes[1].bar(
            [position - width / 2 for position in positions],
            self_owned_rates, width=width, label="self-owned gates",
        )
        axes[1].bar(
            [position + width / 2 for position in positions],
            self_owned_locked_rates, width=width, label="self-owned and locked",
        )
        axes[1].set_xticks(positions, CORE_ARMS)
        axes[1].set_ylim(0, 1.05)
        axes[1].set_ylabel("Fraction of all gates")
        axes[1].set_title("Ownership mechanism")
        axes[1].grid(axis="y", alpha=0.25)
        axes[1].legend(frameon=False)
        fig.suptitle("Heterogeneous peripheral sizes decouple A2 and A4")
        fig.tight_layout()
        fig.savefig(figure_dir / "mwis_heterogeneous_ownership.png", dpi=180)
        plt.close(fig)

    boundary = [record for record in records if record["experiment"] == "boundary"]
    if boundary:
        fig, ax = plt.subplots(figsize=(6.8, 4.0))
        conditions = ("b0_weight", "no_gate")
        width = 0.24
        for arm_index, arm in enumerate(("A1", "A4", "A5")):
            values = []
            for condition in conditions:
                group = [
                    float(record["optimality_ratio"]) for record in boundary
                    if record["config"]["arm"] == arm
                    and record["config"]["graph"]["condition"] == condition
                    and record["optimality_ratio"] is not None
                ]
                values.append(statistics.median(group) if group else math.nan)
            positions = [index + (arm_index - 1) * width for index in range(len(conditions))]
            ax.bar(positions, values, width=width, label=arm)
        ax.set_xticks(range(len(conditions)), ("W > m", "no planted gate"))
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Median optimum ratio")
        ax.set_title("B0 boundary controls")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figure_dir / "mwis_boundary_controls.png", dpi=180)
        plt.close(fig)

    radius_records = [record for record in records if record["experiment"] == "radius"]
    if radius_records:
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), sharey=True)
        weights = sorted({float(record["config"]["graph"]["gate_weight"]) for record in radius_records})
        for ax, arm in zip(axes, ("A1", "A4", "A5")):
            for weight in weights:
                radii = sorted({
                    int(record["config"]["exchange_radius"]) for record in radius_records
                    if float(record["config"]["graph"]["gate_weight"]) == weight
                })
                lock_rates = []
                for radius in radii:
                    group = [
                        float(record["lock_rate"]) for record in radius_records
                        if record["config"]["arm"] == arm
                        and float(record["config"]["graph"]["gate_weight"]) == weight
                        and int(record["config"]["exchange_radius"]) == radius
                    ]
                    lock_rates.append(statistics.median(group) if group else math.nan)
                ax.plot(radii, lock_rates, marker="o", label=f"W={weight:g}")
            ax.set_title(arm)
            ax.set_xlabel("Coordination radius")
            ax.set_xticks(range(2, 11))
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Median lock rate")
        axes[-1].legend(frameon=False)
        fig.suptitle(r"Repair threshold: critical radius $\approx\lceil W\rceil$")
        fig.tight_layout()
        fig.savefig(figure_dir / "mwis_repair_radius.png", dpi=180)
        plt.close(fig)

    standard_records = [
        record for record in records if record["experiment"] == "standard"
    ]
    if standard_records:
        paired: dict[tuple[str, int], list[dict[str, object]]] = {}
        for record in standard_records:
            paired.setdefault(
                (
                    str(record["config"]["graph"]["name"]),
                    int(record["config"]["seed"]),
                ),
                [],
            ).append(record)
        names = sorted({name for name, _ in paired})
        gated_fraction = []
        for name in names:
            groups = [values for (graph_name, _), values in paired.items() if graph_name == name]
            gated_fraction.append(
                sum(bool(values[0]["gate_events"]) for values in groups)
                / max(1, len(groups))
            )
        gated_ratios: dict[str, list[float]] = {arm: [] for arm in CORE_ARMS}
        for values in paired.values():
            if not values[0]["gate_events"]:
                continue
            best = max(float(record["final_score"]) for record in values)
            for record in values:
                gated_ratios[str(record["config"]["arm"])].append(
                    float(record["final_score"]) / max(best, 1e-300)
                )

        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
        short_names = [name.removeprefix("standard-") for name in names]
        axes[0].barh(range(len(names)), gated_fraction)
        axes[0].set_yticks(range(len(names)), short_names)
        axes[0].set_xlim(0, 1.05)
        axes[0].set_xlabel("Fraction of seeds with natural gates")
        axes[0].set_title("Screen incidence")
        axes[0].grid(axis="x", alpha=0.25)

        medians = [
            statistics.median(gated_ratios[arm])
            if gated_ratios[arm] else math.nan
            for arm in CORE_ARMS
        ]
        axes[1].bar(range(len(CORE_ARMS)), medians)
        axes[1].set_xticks(range(len(CORE_ARMS)), CORE_ARMS)
        axes[1].set_ylim(0, 1.05)
        axes[1].set_ylabel("Median score / paired best")
        axes[1].set_title("Gated graph-seeds")
        axes[1].grid(axis="y", alpha=0.25)
        fig.suptitle("Standard weighted graphs: descriptive generalization check")
        fig.tight_layout()
        fig.savefig(figure_dir / "mwis_standard_generalization.png", dpi=180)
        plt.close(fig)


def command_analyze(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    records = _read_results(output)
    if not records:
        raise SystemExit(f"no JSON results under {output / 'runs'}")
    rows = [_row(record) for record in records]
    event_rows = []
    trace_rows = []
    for record, row in zip(records, rows):
        for event in record["gate_events"]:
            event_rows.append({"case_id": row["case_id"], **event})
        for point in record["trace"]:
            trace_rows.append(
                {
                    "case_id": row["case_id"],
                    "arm": row["arm"],
                    "seed": row["seed"],
                    **{key: value for key, value in point.items() if key != "resources"},
                    "resources": json.dumps(point["resources"]),
                }
            )
    _write_csv(output / "raw_runs.csv", rows)
    _write_csv(output / "gate_events.csv", event_rows)
    _write_csv(output / "anytime.csv", trace_rows)
    _write_csv(output / "group_summary.csv", _median_groups(rows))
    analysis = _criterion_summary(rows, records)
    (output / "analysis_summary.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    _plot_results(records, output)
    print(f"finished: {output}")


def command_list(args: argparse.Namespace) -> None:
    cases = build_cases(args.profile, args.budget)
    counts: dict[str, int] = {}
    for case in cases:
        counts[case.experiment] = counts.get(case.experiment, 0) + 1
    print(json.dumps({"profile": args.profile, "total": len(cases), "by_experiment": counts}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    listing = subparsers.add_parser("list", help="show the deterministic matrix size")
    listing.add_argument("--profile", choices=("smoke", "pilot", "formal", "full"), default="formal")
    listing.add_argument("--budget", type=int)
    listing.set_defaults(function=command_list)

    run = subparsers.add_parser("run", help="run or resume a matrix shard")
    run.add_argument("--profile", choices=("smoke", "pilot", "formal", "full", "standard"), default="pilot")
    run.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run.add_argument("--budget", type=int)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--machines", type=int, default=1)
    run.add_argument("--machine-index", type=int, default=0)
    run.add_argument("--limit", type=int)
    run.add_argument("--overwrite", action="store_true")
    run.add_argument("--standard-dir", type=Path)
    run.add_argument("--standard-seeds", type=int, default=10)
    run.set_defaults(function=command_run)

    analyze = subparsers.add_parser("analyze", help="write CSV summaries and plots")
    analyze.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    analyze.set_defaults(function=command_analyze)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if getattr(args, "workers", 1) <= 0:
        raise SystemExit("--workers must be positive")
    if getattr(args, "machines", 1) <= 0:
        raise SystemExit("--machines must be positive")
    machine_index = getattr(args, "machine_index", 0)
    machines = getattr(args, "machines", 1)
    if not 0 <= machine_index < machines:
        raise SystemExit("--machine-index must be in 0..machines-1")
    args.function(args)


if __name__ == "__main__":
    main()
