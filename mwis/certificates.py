from __future__ import annotations

import heapq
import itertools
import math
import random
import time
from typing import Iterable, Sequence

from graph import (
    MWISGraph,
    OwnershipLayout,
    _bits,
    _local_allocation,
    _seed,
)


CERTIFICATE_NAMES = ("C1", "C2", "C3", "C4")
CERTIFICATE_BY_ARM = {
    "A5C1": "C1",
    "A5C2": "C2",
    "A5C3": "C3",
    "A5C4": "C4",
}
EXACT_CERTIFICATE_MAX_VERTICES = 22
C2_ADVERSARIAL_SAMPLES = 200
C3_STATE_BUDGET = 100_000
C3_MAX_DEPTH = 3


def guarded_certificate(arm: str) -> str | None:
    return CERTIFICATE_BY_ARM.get(arm)


def _mask(vertices: Iterable[int]) -> int:
    value = 0
    for vertex in vertices:
        value |= 1 << vertex
    return value


def gate_defence_vertices(graph: MWISGraph, gate_index: int) -> tuple[int, ...]:

    gate = graph.gates[gate_index]
    victim = graph.gate_victims[gate_index]
    return tuple(
        vertex
        for vertex in graph.community_vertices(victim)
        if graph.adjacency[gate] & (1 << vertex)
    )


def gate_defence_value(graph: MWISGraph, gate_index: int, selected: int) -> float:
    return sum(
        graph.weights[vertex]
        for vertex in gate_defence_vertices(graph, gate_index)
        if selected & (1 << vertex)
    )


def available_vertices(
    graph: MWISGraph, gate_index: int, selected: int
) -> tuple[int, ...]:

    victim = graph.gate_victims[gate_index]
    victim_mask = _mask(graph.community_vertices(victim))
    gate_mask = _mask(graph.gates)
    external_selected = selected & ~victim_mask & ~gate_mask
    return tuple(
        vertex
        for vertex in graph.community_vertices(victim)
        if not graph.adjacency[vertex] & external_selected
    )


def _weighted(mask: int, graph: MWISGraph, allowed_mask: int | None = None) -> float:
    if allowed_mask is not None:
        mask &= allowed_mask
    return sum(graph.weights[vertex] for vertex in _bits(mask))


def _exact_mwis_mask(graph: MWISGraph, vertices: Sequence[int]) -> tuple[float, int]:
    allowed = _mask(vertices)
    memo: dict[int, tuple[float, int]] = {}

    def solve(remaining: int) -> tuple[float, int]:
        if not remaining:
            return 0.0, 0
        if remaining in memo:
            return memo[remaining]
        vertex = next(_bits(remaining))
        without = remaining & ~(1 << vertex)
        skip_value, skip_mask = solve(without)
        take_value, take_mask = solve(without & ~graph.adjacency[vertex])
        take_value += graph.weights[vertex]
        take_mask |= 1 << vertex
        result = (
            (take_value, take_mask)
            if take_value > skip_value + 1e-12
            else (skip_value, skip_mask)
        )
        memo[remaining] = result
        return result

    return solve(allowed)


def _greedy_independent_mask(
    graph: MWISGraph, vertices: Sequence[int], order: Sequence[int]
) -> int:
    allowed = set(vertices)
    selected = 0
    for vertex in order:
        if vertex in allowed and not graph.adjacency[vertex] & selected:
            selected |= 1 << vertex
    return selected


def _c1_value_and_witness(
    graph: MWISGraph,
    gate_index: int,
    available: Sequence[int],
) -> tuple[float, int, str]:
    defence = set(gate_defence_vertices(graph, gate_index))
    candidates = tuple(vertex for vertex in available if vertex in defence)
    if len(candidates) <= EXACT_CERTIFICATE_MAX_VERTICES:
        value, witness = _exact_mwis_mask(graph, candidates)
        return value, witness, "exact"

    orders = [
        sorted(candidates, key=lambda vertex: (-graph.weights[vertex], vertex)),
        sorted(
            candidates,
            key=lambda vertex: (
                sum(1 for other in candidates if graph.adjacency[vertex] & (1 << other)),
                -graph.weights[vertex],
                vertex,
            ),
        ),
        sorted(
            candidates,
            key=lambda vertex: (
                -graph.weights[vertex]
                / (1 + sum(1 for other in candidates if graph.adjacency[vertex] & (1 << other))),
                vertex,
            ),
        ),
    ]
    witnesses = [_greedy_independent_mask(graph, candidates, order) for order in orders]
    stored = tuple(
        vertex
        for vertex in graph.gate_targets[gate_index]
        if vertex in set(candidates)
    )
    stored_mask = _mask(stored)
    if graph.is_independent(stored_mask):
        witnesses.append(stored_mask)
    witness = max(witnesses, key=lambda value: _weighted(value, graph))
    return _weighted(witness, graph), witness, "greedy-lower-bound"


def _minimum_maximal_defence_exact(
    graph: MWISGraph,
    available: Sequence[int],
    defence_mask: int,
) -> float:

    universe = _mask(available)
    complement_neighbors = {
        vertex: universe & ~graph.adjacency[vertex] & ~(1 << vertex)
        for vertex in available
    }
    minimum = math.inf

    def bron_kerbosch(chosen: int, candidates: int, excluded: int) -> None:
        nonlocal minimum
        if not candidates and not excluded:
            minimum = min(minimum, _weighted(chosen, graph, defence_mask))
            return
        union = candidates | excluded
        if union:
            pivot = max(
                _bits(union),
                key=lambda value: (candidates & complement_neighbors[value]).bit_count(),
            )
            branch = candidates & ~complement_neighbors[pivot]
        else:
            branch = candidates
        while branch:
            bit = branch & -branch
            vertex = bit.bit_length() - 1
            bron_kerbosch(
                chosen | bit,
                candidates & complement_neighbors[vertex],
                excluded & complement_neighbors[vertex],
            )
            candidates &= ~bit
            excluded |= bit
            branch &= ~bit

    bron_kerbosch(0, universe, 0)
    return 0.0 if math.isinf(minimum) else minimum


def _minimum_maximal_defence_sampled(
    graph: MWISGraph,
    available: Sequence[int],
    defence_mask: int,
    seed: int,
) -> float:
    rng = random.Random(seed)
    orders: list[list[int]] = [
        sorted(
            available,
            key=lambda vertex: (
                bool(defence_mask & (1 << vertex)),
                -graph.weights[vertex],
                vertex,
            ),
        ),
        sorted(available, key=lambda vertex: (graph.weights[vertex], vertex)),
        sorted(available, key=lambda vertex: (-graph.weights[vertex], vertex)),
    ]
    for _ in range(max(0, C2_ADVERSARIAL_SAMPLES - len(orders))):
        order = list(available)
        rng.shuffle(order)
        orders.append(order)
    minimum = math.inf
    for order in orders:
        maximal = _greedy_independent_mask(graph, available, order)
        minimum = min(minimum, _weighted(maximal, graph, defence_mask))
    return 0.0 if math.isinf(minimum) else minimum


def _c3_depth(
    graph: MWISGraph,
    available: Sequence[int],
    defence_mask: int,
    selected: int,
    threshold: float,
    c1_witness: int,
) -> tuple[int | None, int, bool]:
    available_mask = _mask(available)
    initial = selected & available_mask
    if _weighted(initial, graph, defence_mask) + 1e-12 >= threshold:
        return 0, 1, False

    blocked = 0
    for vertex in _bits(initial):
        blocked |= graph.adjacency[vertex]
    compatible_witness = c1_witness & ~blocked
    if (
        _weighted(initial | compatible_witness, graph, defence_mask) + 1e-12
        >= threshold
        and graph.is_independent(initial | compatible_witness)
    ):
        return 0, 1, False

    queue: list[tuple[int, float, float, int, int]] = []
    counter = itertools.count()
    initial_score = _weighted(initial, graph)
    heapq.heappush(
        queue,
        (0, -_weighted(initial, graph, defence_mask), -initial_score, next(counter), initial),
    )
    best_cost = {initial: 0}
    expanded = 0
    while queue:
        cost, _, neg_score, _, state = heapq.heappop(queue)
        if cost != best_cost.get(state):
            continue
        expanded += 1
        if expanded > C3_STATE_BUDGET:
            return None, expanded, True
        if _weighted(state, graph, defence_mask) + 1e-12 >= threshold:
            return cost, expanded, False
        score = -neg_score
        remaining = available_mask & ~state
        order = sorted(
            _bits(remaining),
            key=lambda vertex: (
                not bool(defence_mask & (1 << vertex)),
                -graph.weights[vertex],
                vertex,
            ),
        )
        for vertex in order:
            removed = state & graph.adjacency[vertex]
            candidate = (state & ~graph.adjacency[vertex]) | (1 << vertex)
            candidate_score = _weighted(candidate, graph)
            if candidate_score + 1e-12 < score:
                continue
            candidate_cost = cost + int(bool(removed))
            if candidate_cost > C3_MAX_DEPTH:
                continue
            if candidate_cost >= best_cost.get(candidate, C3_MAX_DEPTH + 1):
                continue
            best_cost[candidate] = candidate_cost
            heapq.heappush(
                queue,
                (
                    candidate_cost,
                    -_weighted(candidate, graph, defence_mask),
                    -candidate_score,
                    next(counter),
                    candidate,
                ),
            )
    return None, expanded, False


def _c4_probe(
    graph: MWISGraph,
    layout: OwnershipLayout,
    gate_index: int,
    selected: int,
    seed: int,
    budget: int,
    proposal: str,
    batch_size: int,
) -> tuple[bool, int | None, int]:
    gate = graph.gates[gate_index]
    victim = graph.gate_victims[gate_index]
    current = selected & ~(1 << gate)
    current_score = graph.score(current)
    used_total = 0
    rng = random.Random(_seed(seed, f"guard-{victim}-{gate}"))
    while used_total < budget:
        move, used = _local_allocation(
            graph,
            current,
            current_score,
            layout.active_vertices[victim],
            proposal,
            batch_size,
            rng,
            budget - used_total,
            lambda _vertex: True,
        )
        if used <= 0:
            break
        used_total += used
        if move is not None and move.score > current_score + 1e-12:
            current, current_score = move.candidate, move.score
        if (
            gate_defence_value(graph, gate_index, current) + 1e-12
            >= graph.weights[gate]
        ):
            return True, used_total, used_total
    return False, None, used_total


def compute_certificate_spectrum(
    graph: MWISGraph,
    layout: OwnershipLayout,
    seed: int,
    selected: int = 0,
    proposal: str = "best",
    batch_size: int = 8,
) -> tuple[dict[str, object], ...]:

    records: list[dict[str, object]] = []
    for gate_index, (gate, victim) in enumerate(
        zip(graph.gates, graph.gate_victims)
    ):
        started = time.perf_counter()
        available = available_vertices(graph, gate_index, selected)
        if not available:
            records.append(
                {
                    "gate_index": gate_index,
                    "gate": gate,
                    "block": victim,
                    "theta": graph.weights[gate],
                    "s_i": 0,
                    "w_min": None,
                    "c1_value": 0.0,
                    "c1_mode": "empty",
                    "c1_holds": False,
                    "c2_value": 0.0,
                    "c2_mode": "empty",
                    "c2_holds": False,
                    "d_star": None,
                    "c3_holds": False,
                    "c3_states": 0,
                    "c3_state_budget_hit": False,
                    "c4_budget": 0,
                    "c4_steps": None,
                    "c4_holds": False,
                    "c4_used": 0,
                    "wait_limit": 0,
                    "wall_seconds": time.perf_counter() - started,
                }
            )
            continue

        threshold = graph.weights[gate]
        w_min = min(graph.weights[vertex] for vertex in available)
        defence_mask = _mask(gate_defence_vertices(graph, gate_index))
        c1_value, c1_witness, c1_mode = _c1_value_and_witness(
            graph, gate_index, available
        )
        if len(available) <= EXACT_CERTIFICATE_MAX_VERTICES:
            c2_value = _minimum_maximal_defence_exact(
                graph, available, defence_mask
            )
            c2_mode = "exact"
        else:
            c2_value = _minimum_maximal_defence_sampled(
                graph,
                available,
                defence_mask,
                _seed(seed, f"c2-{victim}-{gate}"),
            )
            c2_mode = "adversarial-sample-200"
        c1_is_exact = c1_mode == "exact" or (
            set(gate_defence_vertices(graph, gate_index))
            == set(graph.gate_targets[gate_index])
            and graph.is_independent(defence_mask)
        )
        if c1_is_exact and c1_value + 1e-12 < threshold:
            d_star, c3_states, c3_budget_hit = None, 0, False
        else:
            d_star, c3_states, c3_budget_hit = _c3_depth(
                graph,
                available,
                defence_mask,
                selected,
                threshold,
                c1_witness,
            )
        c4_budget = 2 * math.ceil(threshold / w_min) * len(available)
        c4_holds, c4_steps, c4_used = _c4_probe(
            graph,
            layout,
            gate_index,
            selected,
            seed,
            c4_budget,
            proposal,
            batch_size,
        )
        records.append(
            {
                "gate_index": gate_index,
                "gate": gate,
                "block": victim,
                "theta": threshold,
                "s_i": len(available),
                "w_min": w_min,
                "defence_candidate_count": defence_mask.bit_count(),
                "c1_value": c1_value,
                "c1_mode": c1_mode,
                "c1_holds": c1_value + 1e-12 >= threshold,
                "c2_value": c2_value,
                "c2_mode": c2_mode,
                "c2_holds": c2_value + 1e-12 >= threshold,
                "d_star": d_star,
                "c3_holds": d_star is not None and d_star <= C3_MAX_DEPTH,
                "c3_states": c3_states,
                "c3_state_budget_hit": c3_budget_hit,
                "c4_budget": c4_budget,
                "c4_steps": c4_steps,
                "c4_holds": c4_holds,
                "c4_used": c4_used,
                "wait_limit": 4
                * len(available)
                * math.ceil(threshold / w_min),
                "wall_seconds": time.perf_counter() - started,
            }
        )
    return tuple(records)


def certificate_holds(record: dict[str, object], certificate: str) -> bool:
    if certificate not in CERTIFICATE_NAMES:
        raise ValueError(f"unknown certificate: {certificate}")
    return bool(record[f"{certificate.lower()}_holds"])


def _best_independent_set(graph: MWISGraph, vertices: Sequence[int]) -> tuple[int, ...]:
    orders = [
        sorted(vertices, key=lambda vertex: (-graph.weights[vertex], vertex)),
        sorted(
            vertices,
            key=lambda vertex: (
                -graph.weights[vertex]
                / (1 + sum(bool(graph.adjacency[vertex] & (1 << other)) for other in vertices)),
                vertex,
            ),
        ),
        sorted(
            vertices,
            key=lambda vertex: (
                sum(bool(graph.adjacency[vertex] & (1 << other)) for other in vertices),
                -graph.weights[vertex],
                vertex,
            ),
        ),
    ]
    masks = [_greedy_independent_mask(graph, vertices, order) for order in orders]
    best = max(masks, key=lambda value: _weighted(value, graph))
    return tuple(_bits(best))


def plant_gates_on_graph(
    base: MWISGraph,
    dose: float,
    seed: int,
    max_gates: int = 7,
) -> MWISGraph:

    if dose < 0:
        raise ValueError("dose must be nonnegative")
    sizes = [len(base.community_vertices(block)) for block in range(base.k)]
    owner = max(range(base.k), key=lambda block: (sizes[block], -block))
    victims = sorted(
        (block for block in range(base.k) if block != owner),
        key=lambda block: (-sizes[block], block),
    )

    weights = list(base.weights)
    communities = list(base.communities)
    adjacency = list(base.adjacency)
    gates: list[int] = []
    gate_victims: list[int] = []
    gate_targets: list[tuple[int, ...]] = []
    affected: list[tuple[int, ...]] = []
    target_stats: list[dict[str, float | int]] = []
    for victim in victims:
        targets = _best_independent_set(base, base.community_vertices(victim))
        if len(targets) < 3:
            continue
        total = sum(base.weights[vertex] for vertex in targets)
        maximum = max(base.weights[vertex] for vertex in targets)
        lower = 2.0 * maximum * (1.0 + 1e-9)
        if total <= lower + 1e-12:
            continue
        gate_weight = lower + dose * (total - lower)
        gate = len(weights)
        weights.append(gate_weight)
        communities.append(owner)
        adjacency.append(0)
        for target in targets:
            adjacency[gate] |= 1 << target
            adjacency[target] |= 1 << gate
        gates.append(gate)
        gate_victims.append(victim)
        gate_targets.append(targets)
        affected.append((owner, victim))
        target_stats.append(
            {
                "victim": victim,
                "target_count": len(targets),
                "target_weight": total,
                "max_target_weight": maximum,
                "W": gate_weight,
            }
        )
        if len(gates) >= max_gates:
            break

    return MWISGraph(
        instance_id=f"semi-{base.instance_id}-d{dose:g}-s{seed}",
        family="semi_synthetic",
        weights=tuple(weights),
        adjacency=tuple(adjacency),
        communities=tuple(communities),
        k=base.k,
        gates=tuple(gates),
        gate_victims=tuple(gate_victims),
        gate_targets=tuple(gate_targets),
        boundary_fillers=(),
        affected_communities=tuple(affected),
        metadata={
            **base.metadata,
            "condition": "gate",
            "source": "semi-synthetic-real-topology",
            "base_source": base.metadata.get("source"),
            "dose": dose,
            "gate_owner_community": owner,
            "target_stats": target_stats,
            "known_optimum": None,
        },
    )
