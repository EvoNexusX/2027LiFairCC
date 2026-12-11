from __future__ import annotations

from dataclasses import replace
import math
import random
from typing import Sequence

from blackbox_search import MWISOracle, block_vertices, run_search
from pvbb_search import _scan_best_move as _go_scan
from scheduler_arms import (
    BALANCED_KAPPA,
    BALANCED_LAMBDA,
    _scan_best_move as _balanced_scan,
    _stable_argmax,
)
from sequential_arms import (
    BLOCK_CAP_MULTIPLIER,
    STALL_MULTIPLIER,
    _order_from_probe,
)
from unified_portfolio import FIXED_MAIN_FRACTION, PROBE_FRACTION
from order_portfolio import TRIGGER_MARGIN
from graph import MWISGraph, _rotating_argmax, _seed, build_ownership_layout


TOL = 1e-12

ARM_GREEDY = "greedy"
ARM_RR = "RR"
ARM_BALANCED = "balanced"
ARM_SEQ = "victim-first(1%)"
ARM_SEQ_BAD = "victim-first(1%)+bad-divide"
ARM_BALANCED_BAD = "balanced+bad-divide"
ARM_PARALLEL = "ORDER+BAL(1%)-parallel"
ARMS = (
    ARM_GREEDY,
    ARM_RR,
    ARM_BALANCED,
    ARM_SEQ,
    ARM_SEQ_BAD,
    ARM_BALANCED_BAD,
    ARM_PARALLEL,
)


class EventLedger:

    def __init__(self, graph: MWISGraph) -> None:
        self.graph = graph
        self.defended = [False] * len(graph.gates)
        self.holder_services = [0] * len(graph.gates)
        self.gate_closures = [0] * len(graph.gates)
        self.unique_exposed_allocations = 0

    def before_service(self, block: int) -> None:
        exposed = False
        for index, gate in enumerate(self.graph.gates):
            holder = self.graph.communities[gate]
            if not self.defended[index] and block == holder:
                self.holder_services[index] += 1
                exposed = True
        self.unique_exposed_allocations += int(exposed)

    def after_move(self, old: int, new: int) -> None:
        for index, (gate, targets) in enumerate(
            zip(self.graph.gates, self.graph.gate_targets)
        ):
            if (
                not self.defended[index]
                and not old & (1 << gate)
                and new & (1 << gate)
            ):
                self.gate_closures[index] += 1
            if not self.defended[index]:
                defence = sum(
                    self.graph.weights[vertex]
                    for vertex in targets
                    if new & (1 << vertex)
                )
                if defence + TOL >= self.graph.weights[gate]:
                    self.defended[index] = True

    def result(self) -> dict[str, object]:
        per_gate = []
        for index, (gate, victim) in enumerate(
            zip(self.graph.gates, self.graph.gate_victims)
        ):
            per_gate.append(
                {
                    "gate_index": index,
                    "gate": gate,
                    "victim": victim,
                    "holder": self.graph.communities[gate],
                    "defended": self.defended[index],
                    "predefence_holder_services": self.holder_services[index],
                    "defence_phase_gate_closures": self.gate_closures[index],
                }
            )
        return {
            "predefence_holder_services": sum(self.holder_services),
            "predefence_holder_allocations_unique": self.unique_exposed_allocations,
            "defence_phase_gate_closures": sum(self.gate_closures),
            "defended_gates": sum(self.defended),
            "event_ledger": per_gate,
        }


def bad_decomposition(graph: MWISGraph, seed: int) -> MWISGraph:
    layout = build_ownership_layout(graph, "A4", seed)
    if any(
        layout.owner_by_vertex[gate] != victim
        for gate, victim in zip(graph.gates, graph.gate_victims)
    ):
        raise AssertionError("A4 transform did not assign every gate to its victim")
    return replace(
        graph,
        instance_id=f"{graph.instance_id}-A4",
        communities=layout.owner_by_vertex,
        metadata={**graph.metadata, "decomposition": "A4-bad"},
    )


def run_scheduler(
    graph: MWISGraph, seed: int, budget: int, scheduler: str
) -> dict[str, object]:
    if scheduler not in {ARM_GREEDY, ARM_RR, ARM_BALANCED}:
        raise ValueError(f"unknown scheduler: {scheduler}")
    blocks = block_vertices(graph.communities, graph.k)
    if any(not vertices for vertices in blocks):
        raise ValueError("controlled graphs require every block to be nonempty")
    oracle = MWISOracle(graph, budget)
    selected = 0
    score = 0.0
    best_selected = 0
    best_score = 0.0
    resources = [0] * graph.k
    recent_gain = [0.0] * graph.k
    rr_cursor = 0
    rngs = [
        random.Random(_seed(seed, f"e14-search-block-{block}"))
        for block in range(graph.k)
    ]
    ledger = EventLedger(graph)
    allocations = 0

    while oracle.remaining > 0:
        if scheduler == ARM_RR:
            block = rr_cursor
        elif scheduler == ARM_GREEDY:
            block = _rotating_argmax(recent_gain, rr_cursor)
        else:
            total = sum(resources)
            target = BALANCED_KAPPA * total / graph.k
            priorities = [
                recent_gain[index]
                + BALANCED_LAMBDA * max(0.0, target - resources[index])
                for index in range(graph.k)
            ]
            block = _rotating_argmax(priorities, rr_cursor)
        rr_cursor = (block + 1) % graph.k
        allocations += 1
        ledger.before_service(block)
        before_score = score
        before_selected = selected
        selected, score, used = _balanced_scan(
            oracle, blocks[block], selected, score, rngs[block]
        )
        if used <= 0:
            raise AssertionError("scheduler allocation made no progress")
        ledger.after_move(before_selected, selected)
        resources[block] += used
        recent_gain[block] = (score - before_score) / used
        if score > best_score + TOL:
            best_selected, best_score = selected, score

    if oracle.calls != budget:
        raise AssertionError("scheduler must use its exact budget")
    if not graph.is_independent(best_selected):
        raise AssertionError("scheduler returned an infeasible solution")
    return {
        "arm": scheduler,
        "final_selected": best_selected,
        "final_score": best_score,
        "evaluations": oracle.calls,
        "probe_evaluations": 0,
        "main_evaluations": oracle.calls,
        "shadow_evaluations": 0,
        "main_branch_score": best_score,
        "shadow_score": None,
        "triggered": None,
        "shadow_safe": None,
        "allocations": allocations,
        "resources": resources,
        **ledger.result(),
    }


def _seq_main_trace(
    graph: MWISGraph,
    seed: int,
    budget: int,
    order: Sequence[int],
) -> dict[str, object]:
    blocks = block_vertices(graph.communities, graph.k)
    active = tuple(block for block in order if blocks[block])
    oracle = MWISOracle(graph, budget)
    selected = 0
    score = 0.0
    best_selected = 0
    best_score = 0.0
    resources = [0] * graph.k
    rngs = {
        block: random.Random(_seed(seed, f"e15-eop-block-{block}"))
        for block in active
    }
    cap = max(1, int(math.floor(BLOCK_CAP_MULTIPLIER * budget / len(active))))
    stops: list[dict[str, object]] = []
    ledger = EventLedger(graph)

    for block in active:
        block_used = 0
        stagnant = 0
        stall_limit = STALL_MULTIPLIER * len(blocks[block])
        stop_reason = "stalled"
        while stagnant < stall_limit and block_used < cap and oracle.remaining > 0:
            allowed = min(oracle.remaining, cap - block_used)
            ledger.before_service(block)
            before_selected = selected
            before_score = score
            selected, score, used = _go_scan(
                oracle, blocks[block], selected, score, rngs[block], allowed
            )
            if used <= 0:
                raise AssertionError("sequential allocation made no progress")
            ledger.after_move(before_selected, selected)
            block_used += used
            resources[block] += used
            gain = score - before_score
            stagnant = 0 if gain > TOL else stagnant + used
            if score > best_score + TOL:
                best_selected, best_score = selected, score
        if block_used >= cap and stagnant < stall_limit:
            stop_reason = "block-cap"
        elif oracle.remaining <= 0 and stagnant < stall_limit:
            stop_reason = "main-budget"
        stops.append(
            {
                "block": block,
                "evaluations": block_used,
                "stagnant_evaluations": stagnant,
                "stall_limit": stall_limit,
                "reason": stop_reason,
            }
        )
        if oracle.remaining <= 0:
            break
    defence_evaluations = oracle.calls

    cursor = 0
    while oracle.remaining > 0:
        block = active[cursor % len(active)]
        cursor += 1
        ledger.before_service(block)
        before_selected = selected
        selected, score, used = _go_scan(
            oracle, blocks[block], selected, score, rngs[block], oracle.remaining
        )
        if used <= 0:
            raise AssertionError("completion allocation made no progress")
        ledger.after_move(before_selected, selected)
        resources[block] += used
        if score > best_score + TOL:
            best_selected, best_score = selected, score

    return {
        "final_selected": best_selected,
        "final_score": best_score,
        "evaluations": oracle.calls,
        "defence_evaluations": defence_evaluations,
        "completion_evaluations": oracle.calls - defence_evaluations,
        "resources": resources,
        "stops": stops,
        "block_cap": cap,
        **ledger.result(),
    }


def _parallel_main_trace(
    graph: MWISGraph,
    seed: int,
    budget: int,
    order: Sequence[int],
) -> dict[str, object]:
    blocks = block_vertices(graph.communities, graph.k)
    active = tuple(block for block in order if blocks[block])
    oracle = MWISOracle(graph, budget)
    selected = 0
    score = 0.0
    best_selected = 0
    best_score = 0.0
    resources = [0] * graph.k
    recent_gain = [0.0] * graph.k
    rngs = [
        random.Random(_seed(seed, f"e14-search-block-{block}"))
        for block in range(graph.k)
    ]
    initial = list(active)
    ledger = EventLedger(graph)

    while oracle.remaining > 0:
        if initial:
            block = initial.pop(0)
        else:
            total = sum(resources)
            target = BALANCED_KAPPA * total / len(active)
            priorities = {
                block: recent_gain[block]
                + BALANCED_LAMBDA * max(0.0, target - resources[block])
                for block in active
            }
            block = _stable_argmax(priorities, active)
        ledger.before_service(block)
        before_selected = selected
        before_score = score
        selected, score, used = _balanced_scan(
            oracle, blocks[block], selected, score, rngs[block]
        )
        if used <= 0:
            raise AssertionError("parallel allocation made no progress")
        ledger.after_move(before_selected, selected)
        resources[block] += used
        recent_gain[block] = (score - before_score) / used
        if score > best_score + TOL:
            best_selected, best_score = selected, score
    return {
        "final_selected": best_selected,
        "final_score": best_score,
        "evaluations": oracle.calls,
        "resources": resources,
        **ledger.result(),
    }


def run_portfolio(
    graph: MWISGraph, seed: int, total_budget: int, mode: str
) -> dict[str, object]:
    if mode not in {ARM_SEQ, ARM_SEQ_BAD, ARM_PARALLEL}:
        raise ValueError(f"unknown portfolio: {mode}")
    probe_budget = int(math.floor(PROBE_FRACTION * total_budget))
    main_budget = int(math.floor(FIXED_MAIN_FRACTION * total_budget))
    order, warmed, probe_used = _order_from_probe(graph, seed, probe_budget)
    order_seed = _seed(seed, "e16-gobb-value-order")
    if mode == ARM_PARALLEL:
        main = _parallel_main_trace(graph, order_seed, main_budget, order)
    else:
        main = _seq_main_trace(graph, order_seed, main_budget, order)
    shadow_budget = total_budget - probe_used - int(main["evaluations"])
    shadow = run_search(graph, seed, shadow_budget, "greedy", 0.0)
    triggered = float(main["final_score"]) > (
        (1.0 + TRIGGER_MARGIN) * float(shadow["final_score"]) + TOL
    )
    chosen = main if triggered else shadow
    if not graph.is_independent(int(chosen["final_selected"])):
        raise AssertionError("portfolio returned an infeasible solution")
    result = {
        **main,
        "arm": mode,
        "protective_order": list(order),
        "block_value_estimates": [float(row["score"]) for row in warmed],
        "probe_evaluations": probe_used,
        "main_evaluations": int(main["evaluations"]),
        "shadow_evaluations": int(shadow["evaluations"]),
        "main_branch_score": float(main["final_score"]),
        "shadow_score": float(shadow["final_score"]),
        "triggered": triggered,
        "shadow_safe": float(chosen["final_score"]) + TOL
        >= float(shadow["final_score"]),
        "final_selected": int(chosen["final_selected"]),
        "final_score": float(chosen["final_score"]),
        "evaluations": probe_used
        + int(main["evaluations"])
        + int(shadow["evaluations"]),
    }
    if result["evaluations"] != total_budget:
        raise AssertionError("portfolio must use its exact budget")
    return result


def final_locked_count(graph: MWISGraph, selected: int) -> int:
    return sum(bool(selected & (1 << gate)) for gate in graph.gates)


def run_all_arms(graph: MWISGraph, seed: int, budget: int) -> list[dict[str, object]]:
    bad = bad_decomposition(graph, seed)
    rows = [
        {**run_scheduler(graph, seed, budget, ARM_GREEDY), "decomposition": "good"},
        {**run_scheduler(graph, seed, budget, ARM_RR), "decomposition": "good"},
        {**run_scheduler(graph, seed, budget, ARM_BALANCED), "decomposition": "good"},
        {**run_portfolio(graph, seed, budget, ARM_SEQ), "decomposition": "good"},
        {**run_portfolio(bad, seed, budget, ARM_SEQ_BAD), "decomposition": "A4-bad"},
        {
            **run_scheduler(bad, seed, budget, ARM_BALANCED),
            "arm": ARM_BALANCED_BAD,
            "decomposition": "A4-bad",
        },
        {**run_portfolio(graph, seed, budget, ARM_PARALLEL), "decomposition": "good"},
    ]
    for row, source_graph in zip(
        rows, (graph, graph, graph, graph, bad, bad, graph)
    ):
        row["final_locked_count"] = final_locked_count(
            source_graph, int(row["final_selected"])
        )
        row["event_scope"] = "main-branch"
    if tuple(row["arm"] for row in rows) != ARMS:
        raise AssertionError("arm order drifted")
    return rows
