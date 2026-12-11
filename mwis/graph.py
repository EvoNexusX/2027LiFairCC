from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import itertools
import math
from pathlib import Path
import random
import time
from typing import Iterable, Sequence

import networkx as nx


OWNERSHIP_ARMS = (
    "A1", "A2", "A3", "A4", "A5", "A6", "A1D", "A4D",
    "A5C1", "A5C2", "A5C3", "A5C4",
)
SCHEDULERS = ("balanced", "greedy", "rr")
OPTIMIZERS = ("local", "ea", "exchange")
PROPOSALS = ("best", "random")


# The label is hashed together with the numeric seed, so every label
# string is part of the random stream. Renaming one changes every draw
# that follows and therefore the reported results.
def _seed(base: int, label: str) -> int:
    digest = hashlib.blake2b(
        f"MWIS-A1:{base}:{label}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little")


def _bits(mask: int) -> Iterable[int]:
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@dataclass(frozen=True)
class GraphSpec:
    name: str
    family: str
    k: int
    m: int
    gate_weight: float
    center_size: int
    center_weight: float = 1.0
    peripheral_sizes: tuple[int, ...] = ()
    auxiliary_per_community: int = 0
    boundary_density: float = 0.0
    condition: str = "gate"
    source_path: str | None = None

    def __post_init__(self) -> None:
        if self.k < 3:
            raise ValueError("k must be at least 3")
        if self.m <= 0 or self.center_size <= 0 or self.center_weight <= 0:
            raise ValueError("m and center_size must be positive")
        if self.peripheral_sizes and (
            len(self.peripheral_sizes) != self.k - 1
            or any(value <= 0 for value in self.peripheral_sizes)
        ):
            raise ValueError("peripheral_sizes must contain k-1 positive values")
        if self.peripheral_sizes and self.family in {
            "unit_disk", "standard", "semi_synthetic"
        }:
            raise ValueError("peripheral_sizes are supported by planted/SBM/BA graphs")
        if self.family not in {
            "planted",
            "sbm",
            "unit_disk",
            "ba",
            "standard",
            "semi_synthetic",
        }:
            raise ValueError(f"unknown graph family: {self.family}")
        if self.condition not in {"gate", "b0_weight", "no_gate"}:
            raise ValueError(f"unknown graph condition: {self.condition}")


@dataclass(frozen=True)
class MWISGraph:
    instance_id: str
    family: str
    weights: tuple[float, ...]
    adjacency: tuple[int, ...]
    communities: tuple[int, ...]
    k: int
    gates: tuple[int, ...]
    gate_victims: tuple[int, ...]
    gate_targets: tuple[tuple[int, ...], ...]
    boundary_fillers: tuple[int, ...]
    affected_communities: tuple[tuple[int, ...], ...]
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.weights)
        if n == 0 or len(self.adjacency) != n or len(self.communities) != n:
            raise ValueError("graph arrays must have one entry per vertex")
        if any(weight <= 0 for weight in self.weights):
            raise ValueError("MWIS weights must be positive")
        if any(not 0 <= community < self.k for community in self.communities):
            raise ValueError("community index is outside 0..k-1")
        for vertex, neighbors in enumerate(self.adjacency):
            if neighbors & (1 << vertex):
                raise ValueError("self loops are not allowed")
            for neighbor in _bits(neighbors):
                if not self.adjacency[neighbor] & (1 << vertex):
                    raise ValueError("adjacency must be symmetric")
        if not (
            len(self.gates)
            == len(self.gate_victims)
            == len(self.gate_targets)
            == len(self.affected_communities)
        ):
            raise ValueError("gate metadata lengths differ")
        for gate, victim, targets in zip(
            self.gates, self.gate_victims, self.gate_targets
        ):
            if not 0 <= gate < n or not 0 <= victim < self.k:
                raise ValueError("invalid gate metadata")
            if any(self.communities[v] != victim for v in targets):
                raise ValueError("gate targets must belong to its victim community")
            if any(not self.adjacency[gate] & (1 << v) for v in targets):
                raise ValueError("every gate target must be adjacent to the gate")

    @property
    def n(self) -> int:
        return len(self.weights)

    @property
    def all_mask(self) -> int:
        return (1 << self.n) - 1

    def score(self, selected: int) -> float:
        return sum(self.weights[vertex] for vertex in _bits(selected))

    def is_independent(self, selected: int) -> bool:
        for vertex in _bits(selected):
            if self.adjacency[vertex] & selected:
                return False
        return True

    def community_vertices(self, community: int) -> tuple[int, ...]:
        return tuple(
            vertex
            for vertex, assigned in enumerate(self.communities)
            if assigned == community
        )


@dataclass(frozen=True)
class OwnershipLayout:
    arm: str
    owner_by_vertex: tuple[int, ...]
    active_vertices: tuple[tuple[int, ...], ...]
    gate_owners: tuple[int, ...]
    gate_probe_gains: tuple[dict[int, float], ...]
    sequential_prefix: bool
    oracle_protection: bool

    @property
    def dimensions(self) -> tuple[int, ...]:
        return tuple(map(len, self.active_vertices))


@dataclass(frozen=True)
class MWISConfig:
    graph: GraphSpec
    arm: str
    scheduler: str
    optimizer: str
    proposal: str
    seed: int
    graph_seed: int
    max_evaluations: int
    batch_size: int = 8
    kappa: float = 0.60
    lambda_value: float = 1.0
    exchange_radius: int = 3

    def __post_init__(self) -> None:
        if self.arm not in OWNERSHIP_ARMS:
            raise ValueError(f"arm must be one of {OWNERSHIP_ARMS}")
        if self.scheduler not in SCHEDULERS:
            raise ValueError(f"scheduler must be one of {SCHEDULERS}")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}")
        if self.proposal not in PROPOSALS:
            raise ValueError(f"proposal must be one of {PROPOSALS}")
        if self.max_evaluations <= 0 or self.batch_size <= 0:
            raise ValueError("evaluation budget and batch size must be positive")
        if not 0 < self.kappa <= 1:
            raise ValueError("kappa must be in (0, 1]")
        if self.lambda_value <= 0:
            raise ValueError("lambda_value must be positive")
        if self.exchange_radius < 2:
            raise ValueError("exchange_radius must be at least 2")


@dataclass(frozen=True)
class Move:
    candidate: int
    score: float
    description: str


@dataclass(frozen=True)
class MWISResult:
    config: MWISConfig
    graph: MWISGraph
    layout: OwnershipLayout
    final_selected: int
    final_score: float
    evaluations: int
    allocations: int
    resources: tuple[int, ...]
    service_counts: tuple[int, ...]
    max_service_gap: tuple[int, ...]
    max_deprivation: tuple[int, ...]
    max_unguaranteed_starvation: tuple[int, ...]
    max_scheduled_waiting: tuple[int, ...]
    l_max: float
    l_avg: float
    gate_events: tuple[dict[str, object], ...]
    lock_rate: float
    trace: tuple[dict[str, object], ...]
    structure_audit: dict[str, object]
    certificate_records: tuple[dict[str, object], ...]
    guard_probe_evaluations: int
    guard_wait_evaluations: int
    guard_fallback_triggered: bool
    guard_fallback_reason: str | None
    wall_seconds: float


def generate_graph(spec: GraphSpec, seed: int) -> MWISGraph:
    if spec.family == "standard":
        if spec.source_path is None:
            raise ValueError("standard graph specs require source_path")
        return load_dimacs_graph(Path(spec.source_path), seed=seed)
    if spec.family == "semi_synthetic":
        if spec.source_path is None:
            raise ValueError("semi-synthetic graph specs require source_path")
        from certificates import plant_gates_on_graph

        base = load_dimacs_graph(Path(spec.source_path), seed=seed)
        return plant_gates_on_graph(base, dose=spec.gate_weight, seed=seed)
    if spec.family == "unit_disk":
        return _generate_unit_disk(spec, seed)
    return _generate_planted_background(spec, seed)


def _graph_from_edges(
    instance_id: str,
    family: str,
    weights: Sequence[float],
    communities: Sequence[int],
    edges: Iterable[tuple[int, int]],
    k: int,
    gates: Sequence[int],
    gate_victims: Sequence[int],
    gate_targets: Sequence[Sequence[int]],
    fillers: Sequence[int],
    affected: Sequence[Sequence[int]],
    metadata: dict[str, object],
) -> MWISGraph:
    adjacency = [0] * len(weights)
    for left, right in edges:
        if left == right:
            continue
        adjacency[left] |= 1 << right
        adjacency[right] |= 1 << left
    return MWISGraph(
        instance_id=instance_id,
        family=family,
        weights=tuple(map(float, weights)),
        adjacency=tuple(adjacency),
        communities=tuple(map(int, communities)),
        k=k,
        gates=tuple(map(int, gates)),
        gate_victims=tuple(map(int, gate_victims)),
        gate_targets=tuple(tuple(map(int, values)) for values in gate_targets),
        boundary_fillers=tuple(map(int, fillers)),
        affected_communities=tuple(
            tuple(map(int, values)) for values in affected
        ),
        metadata=metadata,
    )


def _generate_planted_background(spec: GraphSpec, seed: int) -> MWISGraph:
    rng = random.Random(_seed(seed, spec.name))
    weights: list[float] = []
    communities: list[int] = []
    edges: set[tuple[int, int]] = set()

    def add_vertex(weight: float, community: int) -> int:
        vertex = len(weights)
        weights.append(float(weight))
        communities.append(community)
        return vertex

    target_sizes = spec.peripheral_sizes or (spec.m,) * (spec.k - 1)
    center = [add_vertex(spec.center_weight, 0) for _ in range(spec.center_size)]
    fillers = [add_vertex(1.0, 0) for _ in range(spec.k - 1)]
    targets: list[tuple[int, ...]] = []
    auxiliaries: list[list[int]] = [[] for _ in range(spec.k)]
    for community, target_size in zip(range(1, spec.k), target_sizes):
        targets.append(
            tuple(add_vertex(1.0, community) for _ in range(target_size))
        )
    boundary_shadows = [
        add_vertex(0.1, community) for community in range(1, spec.k)
    ]
    for filler, shadow in zip(fillers, boundary_shadows):
        edges.add((min(filler, shadow), max(filler, shadow)))
    for community in range(spec.k):
        auxiliaries[community] = [
            add_vertex(rng.uniform(0.75, 1.25), community)
            for _ in range(spec.auxiliary_per_community)
        ]

    gates: list[int] = []
    gate_victims: list[int] = []
    affected: list[tuple[int, ...]] = []
    if spec.condition != "no_gate":
        gate_weight = (
            max(target_sizes) + 2.0
            if spec.condition == "b0_weight"
            else spec.gate_weight
        )
        for offset, community in enumerate(range(1, spec.k)):
            gate = add_vertex(gate_weight, 0)
            gates.append(gate)
            gate_victims.append(community)
            affected.append((0, community))
            for target in targets[offset]:
                edges.add((min(gate, target), max(gate, target)))

    if spec.family in {"sbm", "ba"}:
        ordinary = center + fillers + list(itertools.chain.from_iterable(auxiliaries))
        if spec.family == "sbm":
            for pos, left in enumerate(ordinary):
                for right in ordinary[pos + 1 :]:
                    same = communities[left] == communities[right]
                    probability = 0.12 if same else max(0.0, spec.boundary_density)
                    if rng.random() < probability:
                        edges.add((min(left, right), max(left, right)))
        elif len(ordinary) >= 4:
            nx_graph = nx.barabasi_albert_graph(
                len(ordinary), min(2, len(ordinary) - 1), seed=_seed(seed, "ba")
            )
            for left_index, right_index in nx_graph.edges:
                left, right = ordinary[left_index], ordinary[right_index]
                edges.add((min(left, right), max(left, right)))

    known_optimum: float | None = None
    if spec.family == "planted" and spec.auxiliary_per_community == 0:
        gate_weight = (
            max(target_sizes) + 2.0
            if spec.condition == "b0_weight"
            else spec.gate_weight
        )
        target_or_gate = (
            sum(target_sizes)
            if spec.condition == "no_gate"
            else sum(max(target_size, gate_weight) for target_size in target_sizes)
        )
        known_optimum = sum(weights[vertex] for vertex in center + fillers) + target_or_gate

    return _graph_from_edges(
        instance_id=f"{spec.name}-s{seed}",
        family=spec.family,
        weights=weights,
        communities=communities,
        edges=edges,
        k=spec.k,
        gates=gates,
        gate_victims=gate_victims,
        gate_targets=targets if gates else (),
        fillers=fillers,
        affected=affected,
        metadata={
            "condition": spec.condition,
            "m": spec.m,
            "target_sizes": list(target_sizes),
            "W": max(target_sizes) + 2.0
            if spec.condition == "b0_weight"
            else spec.gate_weight,
            "known_optimum": known_optimum,
            "source": "generated",
        },
    )


def _generate_unit_disk(spec: GraphSpec, seed: int) -> MWISGraph:
    if spec.m > 5:
        raise ValueError("the exact unit-disk gate gadget supports m <= 5")
    rng = random.Random(_seed(seed, spec.name))
    weights: list[float] = []
    communities: list[int] = []
    coordinates: list[tuple[float, float]] = []

    def add_vertex(weight: float, community: int, point: tuple[float, float]) -> int:
        vertex = len(weights)
        weights.append(weight)
        communities.append(community)
        coordinates.append(point)
        return vertex

    center = [
        add_vertex(spec.center_weight, 0, (-8.0 + 1.2 * index, -8.0))
        for index in range(spec.center_size)
    ]
    fillers = [
        add_vertex(1.0, 0, (-8.0 + 1.2 * index, -6.5))
        for index in range(spec.k - 1)
    ]
    gates: list[int] = []
    victims: list[int] = []
    targets: list[tuple[int, ...]] = []
    affected: list[tuple[int, ...]] = []
    for offset, community in enumerate(range(1, spec.k)):
        angle = 2 * math.pi * offset / (spec.k - 1)
        center_point = (6.0 * math.cos(angle), 6.0 * math.sin(angle))
        local = []
        for index in range(spec.m):
            theta = 2 * math.pi * index / spec.m
            point = (
                center_point[0] + 0.9 * math.cos(theta),
                center_point[1] + 0.9 * math.sin(theta),
            )
            local.append(add_vertex(1.0, community, point))
        targets.append(tuple(local))
        if spec.condition != "no_gate":
            gate_weight = spec.m + 2.0 if spec.condition == "b0_weight" else spec.gate_weight
            gates.append(add_vertex(gate_weight, 0, center_point))
            victims.append(community)
            affected.append((0, community))

    coordinates = [
        (x + rng.uniform(-1e-6, 1e-6), y + rng.uniform(-1e-6, 1e-6))
        for x, y in coordinates
    ]
    edges: set[tuple[int, int]] = set()
    for left, (x_left, y_left) in enumerate(coordinates):
        for right in range(left + 1, len(coordinates)):
            x_right, y_right = coordinates[right]
            if (x_left - x_right) ** 2 + (y_left - y_right) ** 2 <= 1.0:
                edges.add((left, right))

    gate_weight = spec.m + 2.0 if spec.condition == "b0_weight" else spec.gate_weight
    known = sum(weights[vertex] for vertex in center + fillers) + (spec.k - 1) * (
        spec.m if spec.condition == "no_gate" else max(spec.m, gate_weight)
    )
    return _graph_from_edges(
        instance_id=f"{spec.name}-s{seed}",
        family="unit_disk",
        weights=weights,
        communities=communities,
        edges=edges,
        k=spec.k,
        gates=gates,
        gate_victims=victims,
        gate_targets=targets if gates else (),
        fillers=fillers,
        affected=affected,
        metadata={
            "condition": spec.condition,
            "m": spec.m,
            "W": gate_weight,
            "known_optimum": known,
            "coordinates": coordinates,
            "source": "generated-unit-disk",
        },
    )


def build_ownership_layout(graph: MWISGraph, arm: str, seed: int) -> OwnershipLayout:
    if arm not in OWNERSHIP_ARMS:
        raise ValueError(f"unknown ownership arm: {arm}")
    owners = list(graph.communities)
    community_sizes = [sum(value == i for value in owners) for i in range(graph.k)]
    rng = random.Random(_seed(seed, f"ownership-{arm}"))
    gate_owners: list[int] = []
    gate_probe_gains: list[dict[int, float]] = []

    for gate_index, (gate, victim, affected) in enumerate(
        zip(graph.gates, graph.gate_victims, graph.affected_communities)
    ):
        original_owner = owners[gate]
        community_sizes[original_owner] -= 1
        candidates = tuple(dict.fromkeys(affected)) or (0, victim)
        probe_gains = {
            community: _greedy_mwis_value(
                graph,
                [
                    vertex for vertex, assigned in enumerate(graph.communities)
                    if assigned == community and vertex != gate
                ] + [gate],
            )
            for community in candidates
        }
        if arm in {
            "A1", "A1D", "A5", "A6", "A5C1", "A5C2", "A5C3", "A5C4"
        }:
            owner = max(
                candidates,
                key=lambda community: (
                    probe_gains[community],
                    -community,
                ),
            )
            if owner == victim and len(candidates) > 1:
                owner = next(value for value in candidates if value != victim)
        elif arm in {"A4", "A4D"}:
            owner = victim
        elif arm == "A2":
            owner = min(candidates, key=lambda value: (community_sizes[value], value))
        else:
            owner = rng.choice(candidates)
        owners[gate] = owner
        community_sizes[owner] += 1
        gate_owners.append(owner)
        gate_probe_gains.append(probe_gains)

    if arm == "A1D":
        for filler, victim in zip(graph.boundary_fillers, graph.gate_victims):
            owners[filler] = victim

    active = tuple(
        tuple(vertex for vertex, owner in enumerate(owners) if owner == block)
        for block in range(graph.k)
    )
    if any(not values for values in active):
        raise ValueError("every community must own at least one active vertex")
    return OwnershipLayout(
        arm=arm,
        owner_by_vertex=tuple(owners),
        active_vertices=active,
        gate_owners=tuple(gate_owners),
        gate_probe_gains=tuple(gate_probe_gains),
        sequential_prefix=(
            arm == "A5" and graph.metadata.get("condition") in {"gate", "natural"}
        ),
        oracle_protection=(
            arm == "A6" and graph.metadata.get("condition") in {"gate", "natural"}
        ),
    )


def audit_structure(graph: MWISGraph, layout: OwnershipLayout | None = None) -> dict[str, object]:
    gates = []
    conditions_hold = True
    for index, (gate, victim, targets) in enumerate(
        zip(graph.gates, graph.gate_victims, graph.gate_targets)
    ):
        target_weight = sum(graph.weights[v] for v in targets)
        max_target = max((graph.weights[v] for v in targets), default=0.0)
        W = graph.weights[gate]
        condition = 2 * max_target < W < target_weight
        if graph.metadata.get("condition") == "b0_weight":
            condition = W > target_weight
        conditions_hold &= condition
        gates.append(
            {
                "gate": gate,
                "victim": victim,
                "owner": None if layout is None else layout.gate_owners[index],
                "probe_gains": None if layout is None else layout.gate_probe_gains[index],
                "W": W,
                "target_weight": target_weight,
                "target_count": len(targets),
                "condition_holds": condition,
            }
        )
    community_sizes = [
        sum(assigned == community for assigned in graph.communities)
        for community in range(graph.k)
    ]
    smallest_community = min(community_sizes)
    gates_per_victim = [0] * graph.k
    for victim in graph.gate_victims:
        gates_per_victim[victim] += 1
    max_gates_per_victim = max(gates_per_victim, default=0)
    return {
        "n": graph.n,
        "k": graph.k,
        "gate_count": len(graph.gates),
        "gate_to_smallest_community_ratio": max_gates_per_victim / smallest_community,
        "r1_sparse_gates": max_gates_per_victim <= max(1, smallest_community // 4),
        "gate_conditions_hold": conditions_hold,
        "independent_gate_targets": all(
            graph.is_independent(sum(1 << v for v in targets))
            for targets in graph.gate_targets
        ),
        "non_gate_fillers_are_boundary": all(
            any(
                graph.communities[neighbor] != graph.communities[filler]
                for neighbor in _bits(graph.adjacency[filler])
            )
            for filler in graph.boundary_fillers
        ),
        "dimensions": None if layout is None else layout.dimensions,
        "gates": gates,
    }


def run_mwis(
    config: MWISConfig,
    certificate_records: Sequence[dict[str, object]] | None = None,
) -> MWISResult:
    started = time.perf_counter()
    graph = generate_graph(config.graph, config.graph_seed)
    layout = build_ownership_layout(graph, config.arm, config.seed)
    audit = audit_structure(graph, layout)
    from certificates import (
        certificate_holds,
        compute_certificate_spectrum,
        gate_defence_value,
        guarded_certificate,
    )

    guard_certificate = guarded_certificate(config.arm)
    if guard_certificate is not None:
        if certificate_records is None:
            certificate_records = compute_certificate_spectrum(
                graph,
                layout,
                config.seed,
                proposal=config.proposal,
                batch_size=config.batch_size,
            )
        if len(certificate_records) != len(graph.gates):
            raise ValueError("certificate record count must match the gate count")
        working_certificate_records = [dict(record) for record in certificate_records]
    else:
        working_certificate_records = []
    selected = 0
    score = 0.0
    evaluations = 0
    allocations = 0
    resources = [0] * graph.k
    services = [0] * graph.k
    recent_gain = [0.0] * graph.k
    last_service = [-1] * graph.k
    max_gap = [0] * graph.k
    deprivation = [0] * graph.k
    max_deprivation = [0] * graph.k
    unguaranteed_starvation = [0] * graph.k
    max_unguaranteed_starvation = [0] * graph.k
    scheduled_waiting = [0] * graph.k
    max_scheduled_waiting = [0] * graph.k
    rr_cursor = 0
    guard_gate_by_victim = {
        victim: gate
        for gate, victim in zip(graph.gates, graph.gate_victims)
    }
    rngs = []
    for block in range(graph.k):
        if guard_certificate is not None and block in guard_gate_by_victim:
            label = f"guard-{block}-{guard_gate_by_victim[block]}"
        else:
            label = f"block-{block}"
        rngs.append(random.Random(_seed(config.seed, label)))

    defense_times: list[int | None] = [None] * len(graph.gates)
    grab_times: list[int | None] = [None] * len(graph.gates)
    unlock_times: list[list[int]] = [[] for _ in graph.gates]
    selected_at_grab: list[float | None] = [None] * len(graph.gates)
    trace: list[dict[str, object]] = []
    checkpoints = _trace_checkpoints(config.max_evaluations)
    checkpoint_index = 0
    seq_index = 0
    guard_gate_index = 0
    guard_mode = guard_certificate is not None
    guard_fallback_triggered = False
    guard_fallback_reason: str | None = None
    guard_probe_evaluations = 0
    guard_wait_evaluations = 0
    guard_wait_by_gate = [0] * len(graph.gates)

    if guard_certificate == "C4":
        probe_remaining = config.max_evaluations
        for record in working_certificate_records:
            requested = int(record.get("c4_used") or 0)
            charged = min(requested, probe_remaining)
            record["c4_charged"] = charged
            record["c4_truncated"] = charged < requested
            if charged < requested:
                record["c4_holds"] = False
                record["c4_steps"] = None
            guard_probe_evaluations += charged
            probe_remaining -= charged
        evaluations = guard_probe_evaluations

    def victim_weight(gate_index: int, mask: int) -> float:
        if guard_certificate is not None:
            return gate_defence_value(graph, gate_index, mask)
        return sum(
            graph.weights[vertex]
            for vertex in graph.gate_targets[gate_index]
            if mask & (1 << vertex)
        )

    def update_events(old: int, new: int) -> None:
        for gate_index, gate in enumerate(graph.gates):
            gate_bit = 1 << gate
            old_closed = bool(old & gate_bit)
            new_closed = bool(new & gate_bit)
            local_weight = victim_weight(gate_index, new)
            if defense_times[gate_index] is None and local_weight + 1e-12 >= graph.weights[gate]:
                defense_times[gate_index] = evaluations
            if not old_closed and new_closed and grab_times[gate_index] is None:
                grab_times[gate_index] = evaluations
                selected_at_grab[gate_index] = victim_weight(gate_index, old)
            if old_closed and not new_closed:
                unlock_times[gate_index].append(evaluations)

    def record_trace() -> None:
        nonlocal checkpoint_index
        while checkpoint_index < len(checkpoints) and evaluations >= checkpoints[checkpoint_index]:
            if graph.family == "semi_synthetic":
                l_max, l_avg = None, None
            else:
                l_max, l_avg = opportunity_loss(graph, selected)
            trace.append(
                {
                    "evaluations": evaluations,
                    "checkpoint": checkpoints[checkpoint_index],
                    "score": score,
                    "l_max": l_max,
                    "l_avg": l_avg,
                    "locked_gates": sum(bool(selected & (1 << gate)) for gate in graph.gates),
                    "resources": list(resources),
                }
            )
            checkpoint_index += 1

    def all_defended() -> bool:
        return all(value is not None for value in defense_times)

    def enter_fallback(reason: str) -> None:
        nonlocal guard_mode, guard_fallback_triggered, guard_fallback_reason
        guard_mode = False
        guard_fallback_triggered = True
        guard_fallback_reason = reason

    def advance_guard() -> None:
        nonlocal guard_gate_index, guard_mode
        if guard_certificate is None or not guard_mode:
            return
        if evaluations >= config.max_evaluations:
            enter_fallback("guard-budget-exhausted")
            return
        if not graph.gates:
            enter_fallback("no-vulnerable-blocks")
            return
        while guard_gate_index < len(graph.gates):
            record = working_certificate_records[guard_gate_index]
            if not certificate_holds(record, guard_certificate):
                enter_fallback(f"uncertified-gate-{guard_gate_index}")
                return
            if defense_times[guard_gate_index] is not None:
                guard_gate_index += 1
                continue
            wait_limit = int(record["wait_limit"])
            if guard_wait_by_gate[guard_gate_index] >= wait_limit:
                enter_fallback(f"timeout-gate-{guard_gate_index}")
                return
            return
        guard_mode = False

    def choose_block() -> int:
        nonlocal rr_cursor, seq_index
        if guard_mode:
            return graph.gate_victims[guard_gate_index]
        if layout.sequential_prefix:
            while seq_index < len(graph.gates) and defense_times[seq_index] is not None:
                seq_index += 1
            if seq_index < len(graph.gates):
                return graph.gate_victims[seq_index]
        if config.scheduler == "rr":
            choice = rr_cursor
            rr_cursor = (rr_cursor + 1) % graph.k
            return choice
        if config.scheduler == "greedy":
            choice = _rotating_argmax(recent_gain, rr_cursor)
            rr_cursor = (choice + 1) % graph.k
            return choice
        total = sum(resources)
        target = config.kappa * total / graph.k
        deficits = [max(0.0, target - resources[i]) for i in range(graph.k)]
        scores = [recent_gain[i] + config.lambda_value * deficits[i] for i in range(graph.k)]
        choice = _rotating_argmax(scores, rr_cursor)
        rr_cursor = (choice + 1) % graph.k
        return choice

    def gate_allowed(vertex: int) -> bool:
        if not layout.oracle_protection or vertex not in graph.gates:
            return True
        gate_index = graph.gates.index(vertex)
        return defense_times[gate_index] is not None

    advance_guard()
    record_trace()
    while evaluations < config.max_evaluations:
        scheduled_prefix_active = (
            (layout.sequential_prefix and not all_defended()) or guard_mode
        )
        block = choose_block()
        guarded_gate_before = guard_gate_index if guard_mode else None
        allocations += 1
        services[block] += 1
        if last_service[block] >= 0:
            max_gap[block] = max(max_gap[block], allocations - last_service[block] - 1)
        last_service[block] = allocations
        before_score = score
        remaining = config.max_evaluations - evaluations

        if config.optimizer == "local":
            move, used = _local_allocation(
                graph,
                selected,
                score,
                layout.active_vertices[block],
                config.proposal,
                config.batch_size,
                rngs[block],
                remaining,
                gate_allowed,
            )
        elif config.optimizer == "ea":
            move, used = _ea_allocation(
                graph,
                selected,
                score,
                layout.active_vertices[block],
                config.batch_size,
                rngs[block],
                remaining,
                gate_allowed,
            )
        else:
            move, used = _exchange_allocation(
                graph,
                selected,
                score,
                layout.active_vertices[block],
                config.exchange_radius,
                config.batch_size,
                rngs[block],
                remaining,
                gate_allowed,
            )
        if used <= 0:
            break
        evaluations += used
        if guarded_gate_before is not None:
            guard_wait_by_gate[guarded_gate_before] += used
            guard_wait_evaluations += used
        resources[block] += used
        total_resource = sum(resources)
        target_resource = config.kappa * total_resource / graph.k
        for community in range(graph.k):
            waiting = (
                community != block
                and resources[community] + 1e-12 < target_resource
            )
            if waiting:
                deprivation[community] += used
                max_deprivation[community] = max(
                    max_deprivation[community], deprivation[community]
                )
                has_service_commitment = (
                    scheduled_prefix_active
                    or config.scheduler in {"rr", "balanced"}
                )
                if has_service_commitment:
                    scheduled_waiting[community] += used
                    max_scheduled_waiting[community] = max(
                        max_scheduled_waiting[community], scheduled_waiting[community]
                    )
                    unguaranteed_starvation[community] = 0
                else:
                    unguaranteed_starvation[community] += used
                    max_unguaranteed_starvation[community] = max(
                        max_unguaranteed_starvation[community],
                        unguaranteed_starvation[community],
                    )
                    scheduled_waiting[community] = 0
            else:
                deprivation[community] = 0
                unguaranteed_starvation[community] = 0
                scheduled_waiting[community] = 0
        if move is not None and move.score > score + 1e-12:
            old = selected
            selected, score = move.candidate, move.score
            update_events(old, selected)
        gain = score - before_score
        recent_gain[block] = gain / used
        if guarded_gate_before is not None:
            advance_guard()
        record_trace()

        known = graph.metadata.get("known_optimum")
        if known is not None and score >= float(known) - 1e-12:
            break

    while checkpoint_index < len(checkpoints):
        if graph.family == "semi_synthetic":
            l_max_now, l_avg_now = None, None
        else:
            l_max_now, l_avg_now = opportunity_loss(graph, selected)
        trace.append(
            {
                "evaluations": evaluations,
                "checkpoint": checkpoints[checkpoint_index],
                "score": score,
                "l_max": l_max_now,
                "l_avg": l_avg_now,
                "locked_gates": sum(
                    bool(selected & (1 << gate)) for gate in graph.gates
                ),
                "resources": list(resources),
            }
        )
        checkpoint_index += 1

    for block in range(graph.k):
        if last_service[block] >= 0:
            max_gap[block] = max(max_gap[block], allocations - last_service[block])
        else:
            max_gap[block] = allocations
    l_max, l_avg = opportunity_loss(graph, selected)
    events: list[dict[str, object]] = []
    locked = 0
    for index, (gate, victim, owner) in enumerate(
        zip(graph.gates, graph.gate_victims, layout.gate_owners)
    ):
        final_locked = bool(selected & (1 << gate))
        locked += final_locked
        defense = defense_times[index]
        grab = grab_times[index]
        if defense is not None and (grab is None or defense < grab):
            outcome = "defense-first"
        elif grab is not None and (defense is None or grab <= defense):
            outcome = "grab-first"
        else:
            outcome = "no-event"
        events.append(
            {
                "gate": gate,
                "victim": victim,
                "owner": owner,
                "grab_time": grab,
                "victim_weight_at_grab": selected_at_grab[index],
                "defense_time": defense,
                "unlock_times": unlock_times[index],
                "outcome": outcome,
                "final_locked": final_locked,
            }
        )
    final_certificate_records: list[dict[str, object]] = []
    for index, record in enumerate(working_certificate_records):
        enriched = dict(record)
        enriched.update(
            {
                "selected_certificate": guard_certificate,
                "certified": False
                if guard_certificate is None
                else certificate_holds(record, guard_certificate),
                "defense_time": defense_times[index],
                "defense_success": defense_times[index] is not None,
                "wait_used": guard_wait_by_gate[index],
            }
        )
        final_certificate_records.append(enriched)
    return MWISResult(
        config=config,
        graph=graph,
        layout=layout,
        final_selected=selected,
        final_score=score,
        evaluations=evaluations,
        allocations=allocations,
        resources=tuple(resources),
        service_counts=tuple(services),
        max_service_gap=tuple(max_gap),
        max_deprivation=tuple(max_deprivation),
        max_unguaranteed_starvation=tuple(max_unguaranteed_starvation),
        max_scheduled_waiting=tuple(max_scheduled_waiting),
        l_max=l_max,
        l_avg=l_avg,
        gate_events=tuple(events),
        lock_rate=locked / max(1, len(graph.gates)),
        trace=tuple(trace),
        structure_audit=audit,
        certificate_records=tuple(final_certificate_records),
        guard_probe_evaluations=guard_probe_evaluations,
        guard_wait_evaluations=guard_wait_evaluations,
        guard_fallback_triggered=guard_fallback_triggered,
        guard_fallback_reason=guard_fallback_reason,
        wall_seconds=time.perf_counter() - started,
    )


def _candidate_insert(graph: MWISGraph, selected: int, vertex: int) -> int:
    return (selected & ~graph.adjacency[vertex]) | (1 << vertex)


def _local_allocation(
    graph: MWISGraph,
    selected: int,
    score: float,
    active: Sequence[int],
    proposal: str,
    batch_size: int,
    rng: random.Random,
    remaining: int,
    allowed,
) -> tuple[Move | None, int]:
    if proposal == "best":
        count = min(len(active), remaining)
        best: Move | None = None
        for vertex in active[:count]:
            if not allowed(vertex):
                candidate = selected
                candidate_score = score
            elif selected & (1 << vertex):
                candidate = selected & ~(1 << vertex)
                candidate_score = score - graph.weights[vertex]
            else:
                removed = selected & graph.adjacency[vertex]
                candidate = (selected & ~graph.adjacency[vertex]) | (1 << vertex)
                candidate_score = (
                    score
                    - sum(graph.weights[value] for value in _bits(removed))
                    + graph.weights[vertex]
                )
            if best is None or candidate_score > best.score:
                best = Move(candidate, candidate_score, f"flip-{vertex}")
        if best is not None:
            # Keep the stored objective bit-for-bit aligned with the reference
            # implementation; only candidate ranking uses the delta cache.
            best = Move(best.candidate, graph.score(best.candidate), best.description)
        return best, count

    count = min(batch_size, remaining)
    current, current_score = selected, score
    best: Move | None = None
    for _ in range(count):
        vertex = rng.choice(active)
        if not allowed(vertex):
            candidate = current
        elif current & (1 << vertex):
            candidate = current & ~(1 << vertex)
        else:
            candidate = _candidate_insert(graph, current, vertex)
        candidate_score = graph.score(candidate)
        if candidate_score > current_score + 1e-12:
            current, current_score = candidate, candidate_score
            best = Move(current, current_score, f"random-flip-{vertex}")
    return best, count


def _ea_allocation(
    graph: MWISGraph,
    selected: int,
    score: float,
    active: Sequence[int],
    batch_size: int,
    rng: random.Random,
    remaining: int,
    allowed,
) -> tuple[Move | None, int]:
    count = min(batch_size, remaining)
    best: Move | None = None
    dimension = len(active)
    for _ in range(count):
        flips = [vertex for vertex in active if rng.random() < 1.0 / dimension]
        if not flips:
            flips = [rng.choice(active)]
        if any(not allowed(vertex) for vertex in flips):
            candidate = selected
        else:
            candidate = selected
            for vertex in flips:
                candidate ^= 1 << vertex
        candidate_score = graph.score(candidate) if graph.is_independent(candidate) else -math.inf
        if best is None or candidate_score > best.score:
            best = Move(candidate, candidate_score, "ea-flip")
    return best, count


def _exchange_allocation(
    graph: MWISGraph,
    selected: int,
    score: float,
    active: Sequence[int],
    radius: int,
    batch_size: int,
    rng: random.Random,
    remaining: int,
    allowed,
) -> tuple[Move | None, int]:
    candidates: list[Move] = []
    active_set = set(active)
    local_move, used = _local_allocation(
        graph, selected, score, active, "best", batch_size, rng, remaining, allowed
    )
    if local_move is not None:
        candidates.append(local_move)

    for gate_index, gate in enumerate(graph.gates):
        if used >= remaining:
            break
        if gate not in active_set or not selected & (1 << gate) or not allowed(gate):
            continue
        available = [
            vertex
            for vertex in graph.gate_targets[gate_index]
            if not selected & (1 << vertex)
        ]
        compatible = []
        for vertex in sorted(available, key=lambda value: -graph.weights[value]):
            if all(not graph.adjacency[vertex] & (1 << other) for other in compatible):
                compatible.append(vertex)
            if len(compatible) == radius:
                break
        candidate = selected & ~(1 << gate)
        for vertex in compatible:
            candidate |= 1 << vertex
        if graph.is_independent(candidate):
            candidates.append(
                Move(candidate, graph.score(candidate), "coordinated-gate-exchange")
            )
            used += 1

    attempts = min(batch_size, max(0, remaining - used))
    selected_active = [v for v in active if selected & (1 << v)]
    unselected_active = [v for v in active if not selected & (1 << v) and allowed(v)]
    for _ in range(attempts):
        remove_count = min(len(selected_active), rng.choice((1, 2)))
        add_count = min(len(unselected_active), remove_count + 1)
        removed = rng.sample(selected_active, remove_count) if remove_count else []
        added = rng.sample(unselected_active, add_count) if add_count else []
        candidate = selected
        for vertex in removed:
            candidate &= ~(1 << vertex)
        for vertex in added:
            candidate |= 1 << vertex
        value = graph.score(candidate) if graph.is_independent(candidate) else -math.inf
        candidates.append(Move(candidate, value, "random-exchange"))
    used += attempts

    if not candidates:
        return None, max(1, used)
    return max(candidates, key=lambda move: move.score), used


def _rotating_argmax(values: Sequence[float], cursor: int) -> int:
    best = max(values)
    for offset in range(len(values)):
        candidate = (cursor + offset) % len(values)
        if math.isclose(values[candidate], best, rel_tol=0.0, abs_tol=1e-15):
            return candidate
    raise AssertionError("argmax on nonempty values must return")


def _trace_checkpoints(max_evaluations: int) -> tuple[int, ...]:
    values = {0, max_evaluations}
    for index in range(25):
        if max_evaluations <= 1:
            values.add(max_evaluations)
        else:
            exponent = index / 24
            values.add(int(round(max_evaluations**exponent)))
    return tuple(sorted(value for value in values if 0 <= value <= max_evaluations))


def opportunity_loss(graph: MWISGraph, selected: int) -> tuple[float, float]:
    losses: list[float] = []
    demands: list[float] = []
    boundary = sum(
        1 << vertex for vertex in graph.gates + graph.boundary_fillers
    )
    selected_boundary = selected & boundary
    for community in sorted(set(graph.gate_victims)):
        local = [
            vertex
            for vertex, assigned in enumerate(graph.communities)
            if assigned == community and vertex not in graph.gates
        ]
        if not local:
            continue
        open_value = _local_mwis_value(graph, local)
        available = [
            vertex
            for vertex in local
            if not graph.adjacency[vertex] & selected_boundary
        ]
        conditional = _local_mwis_value(graph, available)
        loss = 0.0 if open_value <= 0 else max(0.0, (open_value - conditional) / open_value)
        losses.append(loss)
        demands.append(open_value)
    if not losses:
        return 0.0, 0.0
    total_demand = sum(demands)
    return max(losses), sum(loss * demand for loss, demand in zip(losses, demands)) / total_demand


def _local_mwis_value(graph: MWISGraph, vertices: Sequence[int]) -> float:
    if not vertices:
        return 0.0
    local_mask = sum(1 << vertex for vertex in vertices)
    if all(not graph.adjacency[vertex] & local_mask for vertex in vertices):
        return sum(graph.weights[vertex] for vertex in vertices)
    if len(vertices) <= 32:
        return _exact_mwis_value(graph, local_mask, {})
    return _greedy_mwis_value(graph, vertices)


def _exact_mwis_value(graph: MWISGraph, mask: int, memo: dict[int, float]) -> float:
    if mask == 0:
        return 0.0
    known = memo.get(mask)
    if known is not None:
        return known
    vertices = list(_bits(mask))
    if all(not graph.adjacency[vertex] & mask for vertex in vertices):
        value = sum(graph.weights[vertex] for vertex in vertices)
        memo[mask] = value
        return value
    vertex = max(vertices, key=lambda value: (graph.adjacency[value] & mask).bit_count())
    without = _exact_mwis_value(graph, mask & ~(1 << vertex), memo)
    with_vertex = graph.weights[vertex] + _exact_mwis_value(
        graph, mask & ~(1 << vertex) & ~graph.adjacency[vertex], memo
    )
    value = max(without, with_vertex)
    memo[mask] = value
    return value


def _greedy_mwis_value(graph: MWISGraph, vertices: Sequence[int]) -> float:
    best = 0.0
    for mode in range(3):
        remaining = set(vertices)
        selected: list[int] = []
        while remaining:
            if mode == 0:
                vertex = max(
                    remaining,
                    key=lambda value: graph.weights[value]
                    / (1 + sum(neighbor in remaining for neighbor in _bits(graph.adjacency[value]))),
                )
            elif mode == 1:
                vertex = max(remaining, key=lambda value: graph.weights[value])
            else:
                vertex = min(
                    remaining,
                    key=lambda value: sum(
                        neighbor in remaining for neighbor in _bits(graph.adjacency[value])
                    ),
                )
            selected.append(vertex)
            remaining.discard(vertex)
            remaining.difference_update(_bits(graph.adjacency[vertex]))
        best = max(best, sum(graph.weights[value] for value in selected))
    return best


def load_dimacs_graph(path: Path, seed: int = 0) -> MWISGraph:

    declared_n = 0
    edges: list[tuple[int, int]] = []
    explicit_weights: dict[int, float] = {}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("c") or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "p" and len(parts) >= 4:
                declared_n = int(parts[2])
            elif parts[0] == "e" and len(parts) >= 3:
                edges.append((int(parts[1]) - 1, int(parts[2]) - 1))
            elif parts[0] in {"n", "v"} and len(parts) >= 3:
                explicit_weights[int(parts[1]) - 1] = float(parts[2])
            elif len(parts) >= 2 and all(token.lstrip("-").isdigit() for token in parts[:2]):
                edges.append((int(parts[0]) - 1, int(parts[1]) - 1))
    inferred = max((max(edge) for edge in edges), default=-1) + 1
    n = max(declared_n, inferred, max(explicit_weights, default=-1) + 1)
    if n <= 0:
        raise ValueError(f"no graph vertices found in {path}")
    weights = [explicit_weights.get(vertex, 1.0) for vertex in range(n)]
    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(range(n))
    nx_graph.add_edges_from(edges)
    communities_raw = nx.community.louvain_communities(
        nx_graph, seed=_seed(seed, path.name)
    )
    communities_raw.sort(key=lambda values: min(values))
    community_by_vertex = [0] * n
    for community, values in enumerate(communities_raw):
        for vertex in values:
            community_by_vertex[vertex] = community
    base = _graph_from_edges(
        instance_id=path.stem,
        family="standard",
        weights=weights,
        communities=community_by_vertex,
        edges=edges,
        k=len(communities_raw),
        gates=(),
        gate_victims=(),
        gate_targets=(),
        fillers=(),
        affected=(),
        metadata={"condition": "natural", "source": str(path)},
    )
    return screen_natural_gates(base)


def screen_natural_gates(graph: MWISGraph) -> MWISGraph:
    candidates: list[tuple[float, int, int, tuple[int, ...], tuple[int, ...]]] = []
    for vertex in range(graph.n):
        neighboring_communities = {
            graph.communities[neighbor] for neighbor in _bits(graph.adjacency[vertex])
        }
        if len(neighboring_communities) < 2:
            continue
        for victim in sorted(neighboring_communities):
            if victim == graph.communities[vertex]:
                continue
            local = [
                neighbor
                for neighbor in _bits(graph.adjacency[vertex])
                if graph.communities[neighbor] == victim
            ]
            if len(local) < 3:
                continue
            independent: list[int] = []
            for candidate in sorted(local, key=lambda value: -graph.weights[value]):
                if all(not graph.adjacency[candidate] & (1 << other) for other in independent):
                    independent.append(candidate)
            target_weight = sum(graph.weights[value] for value in independent)
            max_target = max((graph.weights[value] for value in independent), default=0.0)
            if 2 * max_target < graph.weights[vertex] < target_weight:
                score = target_weight / graph.weights[vertex]
                affected = tuple(sorted({graph.communities[vertex], victim}))
                candidates.append((score, vertex, victim, tuple(independent), affected))
    candidates.sort(reverse=True)
    chosen: list[tuple[float, int, int, tuple[int, ...], tuple[int, ...]]] = []
    used_gates: set[int] = set()
    used_victims: set[int] = set()
    for item in candidates:
        _, gate, victim, _, _ = item
        if gate in used_gates or victim in used_victims:
            continue
        chosen.append(item)
        used_gates.add(gate)
        used_victims.add(victim)
    return MWISGraph(
        instance_id=graph.instance_id,
        family=graph.family,
        weights=graph.weights,
        adjacency=graph.adjacency,
        communities=graph.communities,
        k=graph.k,
        gates=tuple(item[1] for item in chosen),
        gate_victims=tuple(item[2] for item in chosen),
        gate_targets=tuple(item[3] for item in chosen),
        boundary_fillers=(),
        affected_communities=tuple(item[4] for item in chosen),
        metadata={**graph.metadata, "natural_gate_candidates": len(chosen)},
    )
