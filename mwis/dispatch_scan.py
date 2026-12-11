from __future__ import annotations

import math
import random
import statistics
from typing import Sequence

from blackbox_search import block_vertices
from scheduler_arms import BALANCED_KAPPA, BALANCED_LAMBDA
from sequential_arms import _order_from_probe
from graph import MWISGraph, _bits, _rotating_argmax, _seed


TOL = 1e-12
C0 = 1.0
SLOW_BATCH = 8
SLOW_EFFECTIVE_HOLDER_SIZE = 100_000
SLOW_PADDING_WEIGHT = 1e-6
SLOW_PROBE_FRACTION = 0.01
SLOW_MAIN_FRACTION = 0.70
SLOW_TRIGGER_MARGIN = 0.02

SLOW_GREEDY = "greedy"
SLOW_BALANCED = "balanced"
SLOW_SEQ = "victim-first(1%)"
SLOW_ARMS = (SLOW_GREEDY, SLOW_BALANCED, SLOW_SEQ)


def divide_metrics(graph: MWISGraph, c0: float = C0) -> dict[str, object]:
    if c0 <= 0:
        raise ValueError("C0 must be positive")
    sizes = [graph.communities.count(block) for block in range(graph.k)]
    victim_blocks = set(map(int, graph.gate_victims))
    hard = 0
    soft = 0
    records = []
    for index, (gate, victim, targets) in enumerate(
        zip(graph.gates, graph.gate_victims, graph.gate_targets)
    ):
        owner = graph.communities[gate]
        cumulative = 0.0
        required = 0
        for vertex in sorted(targets, key=lambda value: graph.weights[value], reverse=True):
            cumulative += graph.weights[vertex]
            required += 1
            if cumulative + TOL >= graph.weights[gate]:
                break
        if cumulative + TOL < graph.weights[gate]:
            raise ValueError(f"gate {index} has no structural defence witness")
        defence_cost = sizes[victim] * required
        is_hard = owner == victim
        is_soft = (
            owner in victim_blocks
            and owner != victim
            and sizes[owner] <= c0 * defence_cost + TOL
        )
        hard += int(is_hard)
        soft += int(is_soft)
        records.append(
            {
                "gate_index": index,
                "gate": gate,
                "owner": owner,
                "victim": victim,
                "owner_size": sizes[owner],
                "victim_size": sizes[victim],
                "required_defence_vertices": required,
                "defence_cost": defence_cost,
                "hard": is_hard,
                "soft": is_soft,
            }
        )
    return {
        "M_hard": hard,
        "M_soft": soft,
        "gate_count": len(graph.gates),
        "victim_block_count": len(victim_blocks),
        "C0": c0,
        "gate_records": records,
    }


def public_structure_profile(graph: MWISGraph) -> dict[str, object]:
    sizes = [graph.communities.count(block) for block in range(graph.k)]
    contested = []
    cross_edges = 0
    for vertex, neighbors in enumerate(graph.adjacency):
        owner = graph.communities[vertex]
        has_cross = False
        for neighbor in _bits(neighbors):
            if graph.communities[neighbor] != owner:
                has_cross = True
                if vertex < neighbor:
                    cross_edges += 1
        if has_cross:
            contested.append(vertex)
    suppressor_sizes = [sizes[graph.communities[vertex]] for vertex in contested]
    mean_size = statistics.mean(sizes)
    return {
        "n": graph.n,
        "k": graph.k,
        "min_block_size": min(sizes),
        "median_block_size": statistics.median(sizes),
        "max_block_size": max(sizes),
        "mean_block_size": mean_size,
        "block_size_cv": 0.0
        if mean_size == 0 or len(sizes) < 2
        else statistics.pstdev(sizes) / mean_size,
        "contested_vertices": len(contested),
        "contested_density": len(contested) / graph.n,
        "cross_block_edges": cross_edges,
        "median_suppressor_block_size": None
        if not suppressor_sizes
        else statistics.median(suppressor_sizes),
        "median_suppressor_block_fraction": None
        if not suppressor_sizes
        else statistics.median(suppressor_sizes) / graph.n,
    }


class SlowClockState:
    def __init__(
        self,
        graph: MWISGraph,
        seed: int,
        holder: int,
        effective_holder_size: int,
    ) -> None:
        self.graph = graph
        self.holder = holder
        self.blocks = block_vertices(graph.communities, graph.k)
        if effective_holder_size < len(self.blocks[holder]):
            raise ValueError("effective holder size is smaller than its real block")
        self.effective_holder_size = effective_holder_size
        gate_mask = sum(1 << gate for gate in graph.gates)
        self.selected = sum(1 << vertex for vertex in self.blocks[holder]) & ~gate_mask
        if not graph.is_independent(self.selected):
            raise ValueError("slow-clock initial holder state is infeasible")
        self.core_score = graph.score(self.selected)
        self.padding_selected: set[int] = set()
        self.rngs = [
            random.Random(_seed(seed, f"e25-slow-block-{block}"))
            for block in range(graph.k)
        ]
        self.resources = [0] * graph.k
        self.recent_gain = [0.0] * graph.k
        self.evaluations = 0
        self.gate_closures = 0

    @property
    def objective_score(self) -> float:
        return self.core_score + SLOW_PADDING_WEIGHT * len(self.padding_selected)

    def service(self, block: int, count: int) -> tuple[int, float]:
        if count <= 0:
            return 0, 0.0
        before = self.objective_score
        rng = self.rngs[block]
        vertices = self.blocks[block]
        for _ in range(count):
            self.evaluations += 1
            self.resources[block] += 1
            if block == self.holder:
                position = rng.randrange(self.effective_holder_size)
                if position >= len(vertices):
                    self.padding_selected.add(position - len(vertices))
                    continue
                vertex = vertices[position]
            else:
                vertex = vertices[rng.randrange(len(vertices))]
            bit = 1 << vertex
            if self.selected & bit:
                continue
            removed = self.selected & self.graph.adjacency[vertex]
            candidate = (self.selected & ~self.graph.adjacency[vertex]) | bit
            candidate_score = (
                self.core_score
                - sum(self.graph.weights[value] for value in _bits(removed))
                + self.graph.weights[vertex]
            )
            if candidate_score + TOL < self.core_score:
                continue
            if vertex in self.graph.gates:
                self.gate_closures += 1
            self.selected = candidate
            self.core_score = candidate_score
        gain = self.objective_score - before
        self.recent_gain[block] = gain / count
        return count, gain

    def row(self) -> dict[str, object]:
        return {
            "core_score": self.core_score,
            "objective_score": self.objective_score,
            "selected_padding": len(self.padding_selected),
            "final_selected": self.selected,
            "resources": list(self.resources),
            "evaluations": self.evaluations,
            "gate_closures": self.gate_closures,
            "final_locked_count": sum(
                bool(self.selected & (1 << gate)) for gate in self.graph.gates
            ),
        }


def _choose_balanced(state: SlowClockState, rr_cursor: int) -> int:
    total = sum(state.resources)
    target = BALANCED_KAPPA * total / state.graph.k
    priorities = [
        state.recent_gain[index]
        + BALANCED_LAMBDA * max(0.0, target - state.resources[index])
        for index in range(state.graph.k)
    ]
    return _rotating_argmax(priorities, rr_cursor)


def run_slow_scheduler(
    graph: MWISGraph,
    seed: int,
    budget: int,
    scheduler: str,
    holder: int = 0,
    effective_holder_size: int = SLOW_EFFECTIVE_HOLDER_SIZE,
) -> dict[str, object]:
    if scheduler not in {SLOW_GREEDY, SLOW_BALANCED}:
        raise ValueError(f"unknown slow-clock scheduler: {scheduler}")
    state = SlowClockState(graph, seed, holder, effective_holder_size)
    rr_cursor = 0
    allocations = 0
    while state.evaluations < budget:
        if scheduler == SLOW_GREEDY:
            block = _rotating_argmax(state.recent_gain, rr_cursor)
        else:
            block = _choose_balanced(state, rr_cursor)
        rr_cursor = (block + 1) % graph.k
        count = min(SLOW_BATCH, budget - state.evaluations)
        state.service(block, count)
        allocations += 1
    result = {
        **state.row(),
        "arm": scheduler,
        "allocations": allocations,
        "probe_evaluations": 0,
        "main_evaluations": budget,
        "shadow_evaluations": 0,
        "triggered": None,
        "shadow_safe": None,
        "effective_holder_size": effective_holder_size,
    }
    if result["evaluations"] != budget:
        raise AssertionError("slow scheduler budget drifted")
    return result


def _run_slow_seq_main(
    graph: MWISGraph,
    seed: int,
    budget: int,
    victim_order: Sequence[int],
    holder: int,
    effective_holder_size: int,
) -> dict[str, object]:
    state = SlowClockState(graph, seed, holder, effective_holder_size)
    for block in victim_order:
        stagnant = 0
        stall_limit = 2 * len(state.blocks[block])
        while stagnant < stall_limit and state.evaluations < budget:
            count = min(SLOW_BATCH, budget - state.evaluations)
            _, gain = state.service(block, count)
            stagnant = 0 if gain > TOL else stagnant + count
        if state.evaluations >= budget:
            break
    defence_evaluations = state.evaluations
    rr_cursor = 0
    while state.evaluations < budget:
        block = _choose_balanced(state, rr_cursor)
        rr_cursor = (block + 1) % graph.k
        state.service(block, min(SLOW_BATCH, budget - state.evaluations))
    return {
        **state.row(),
        "defence_evaluations": defence_evaluations,
        "completion_evaluations": state.evaluations - defence_evaluations,
    }


def run_slow_seq(
    graph: MWISGraph,
    seed: int,
    total_budget: int,
    holder: int = 0,
    effective_holder_size: int = SLOW_EFFECTIVE_HOLDER_SIZE,
) -> dict[str, object]:
    probe_budget = int(math.floor(SLOW_PROBE_FRACTION * total_budget))
    main_budget = int(math.floor(SLOW_MAIN_FRACTION * total_budget))
    order, _, probe_used = _order_from_probe(graph, seed, probe_budget)
    victims = set(map(int, graph.gate_victims))
    victim_order = tuple(block for block in order if block in victims)
    if set(victim_order) != victims:
        raise AssertionError("slow victim-first probe order omitted a victim block")
    main = _run_slow_seq_main(
        graph, seed, main_budget, victim_order, holder, effective_holder_size
    )
    shadow_budget = total_budget - probe_used - main_budget
    shadow = run_slow_scheduler(
        graph,
        seed,
        shadow_budget,
        SLOW_GREEDY,
        holder,
        effective_holder_size,
    )
    triggered = float(main["objective_score"]) > (
        (1.0 + SLOW_TRIGGER_MARGIN) * float(shadow["objective_score"]) + TOL
    )
    chosen = main if triggered else shadow
    result = {
        **chosen,
        "arm": SLOW_SEQ,
        "protective_order": list(order),
        "victim_order": list(victim_order),
        "main_core_score": float(main["core_score"]),
        "shadow_core_score": float(shadow["core_score"]),
        "main_objective_score": float(main["objective_score"]),
        "shadow_objective_score": float(shadow["objective_score"]),
        "probe_evaluations": probe_used,
        "main_evaluations": main_budget,
        "shadow_evaluations": shadow_budget,
        "evaluations": total_budget,
        "triggered": triggered,
        "shadow_safe": float(chosen["objective_score"]) + TOL
        >= float(shadow["objective_score"]),
        "effective_holder_size": effective_holder_size,
    }
    return result


def run_slow_arms(
    graph: MWISGraph,
    seed: int,
    budget: int,
    holder: int = 0,
    effective_holder_size: int = SLOW_EFFECTIVE_HOLDER_SIZE,
) -> list[dict[str, object]]:
    values = [
        run_slow_scheduler(
            graph, seed, budget, SLOW_GREEDY, holder, effective_holder_size
        ),
        run_slow_scheduler(
            graph, seed, budget, SLOW_BALANCED, holder, effective_holder_size
        ),
        run_slow_seq(graph, seed, budget, holder, effective_holder_size),
    ]
    if tuple(row["arm"] for row in values) != SLOW_ARMS:
        raise AssertionError("slow-clock arm order drifted")
    return values
