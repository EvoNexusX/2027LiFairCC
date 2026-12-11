from __future__ import annotations

import math
import random
from typing import Sequence

from blackbox_search import MWISOracle, block_vertices
from scheduler_arms import run_order_portfolio
from sequential_arms import (
    BALANCED_KAPPA,
    BALANCED_LAMBDA,
    STALL_MULTIPLIER,
    _order_from_probe,
    _seq_main,
    run_seq_portfolio,
)
from graph import MWISGraph, _rotating_argmax, _seed
from order_portfolio import TRIGGER_MARGIN


TOL = 1e-12
PROBE_FRACTION = 0.01
FIXED_MAIN_FRACTION = 0.70
PROBE_FRACTIONS = (0.005, 0.01, 0.03)


def kendall_permutation(left: Sequence[int], right: Sequence[int]) -> float:
    if len(left) != len(right) or set(left) != set(right):
        raise ValueError("Kendall inputs must permute the same blocks")
    if len(left) < 2:
        return 1.0
    position = {value: index for index, value in enumerate(right)}
    discordant = 0
    pairs = 0
    for index, first in enumerate(left):
        for second in left[index + 1 :]:
            pairs += 1
            discordant += position[first] > position[second]
    return 1.0 - 2.0 * discordant / pairs


def probe_rank_audit(
    graph: MWISGraph, seed: int, total_budget: int
) -> dict[str, object]:
    orders: dict[str, list[int]] = {}
    estimates: dict[str, list[float]] = {}
    evaluations: dict[str, int] = {}
    for fraction in PROBE_FRACTIONS:
        budget = int(math.floor(fraction * total_budget))
        order, warmed, used = _order_from_probe(graph, seed, budget)
        key = f"{fraction:g}"
        orders[key] = list(order)
        estimates[key] = [float(row["score"]) for row in warmed]
        evaluations[key] = used
    return {
        "orders": orders,
        "estimates": estimates,
        "evaluations": evaluations,
        "tau_1_vs_3": kendall_permutation(orders["0.01"], orders["0.03"]),
        "tau_1_vs_0_5": kendall_permutation(orders["0.01"], orders["0.005"]),
    }


def run_greedy_trace(
    graph: MWISGraph,
    seed: int,
    budget: int,
    stop_on_stall: bool = False,
) -> dict[str, object]:
    if budget <= 0:
        raise ValueError("greedy trace budget must be positive")
    blocks = block_vertices(graph.communities, graph.k)
    active = tuple(index for index, vertices in enumerate(blocks) if vertices)
    if not active:
        raise ValueError("greedy trace requires a nonempty graph")
    oracle = MWISOracle(graph, budget)
    selected = 0
    score = 0.0
    best_selected = 0
    best_score = 0.0
    last_improvement = 0
    resources = [0] * graph.k
    recent_gain = [0.0] * graph.k
    stagnant = [0] * graph.k
    rr_cursor = 0
    allocations = 0
    rngs = [
        random.Random(_seed(seed, f"e14-search-block-{block}"))
        for block in range(graph.k)
    ]
    stopped = False
    while oracle.remaining > 0:
        block = _rotating_argmax(recent_gain, rr_cursor)
        rr_cursor = (block + 1) % graph.k
        allocations += 1
        before_calls = oracle.calls
        before_score = score
        vertices = blocks[block]
        count = min(len(vertices), oracle.remaining)
        best_value = score
        best_masks: list[int] = []
        for vertex in vertices[:count]:
            candidate, candidate_score = oracle.transition(selected, score, vertex)
            if candidate_score > best_value + TOL:
                best_value = candidate_score
                best_masks = [candidate]
            # Python's default relative tolerance applies here; this matters
            # on the large-weight kidney set.
            elif best_masks and math.isclose(
                candidate_score, best_value, abs_tol=TOL
            ):
                best_masks.append(candidate)
        if best_masks:
            selected = rngs[block].choice(best_masks)
            score = best_value
            if score > best_score + TOL:
                best_selected, best_score = selected, score
                last_improvement = oracle.calls
        used = oracle.calls - before_calls
        if used <= 0:
            break
        resources[block] += used
        gain = score - before_score
        recent_gain[block] = gain / used
        if gain > TOL:
            stagnant = [0] * graph.k
        else:
            stagnant[block] += used
        if stop_on_stall and all(
            stagnant[value] >= STALL_MULTIPLIER * len(blocks[value])
            for value in active
        ):
            stopped = True
            break
    if not graph.is_independent(best_selected):
        raise AssertionError("greedy trace returned an infeasible solution")
    return {
        "final_selected": best_selected,
        "final_score": best_score,
        "evaluations": oracle.calls,
        "last_improvement_evaluation": last_improvement,
        "allocations": allocations,
        "resources": resources,
        "stagnant_evaluations": stagnant,
        "stopped_on_stall": stopped,
    }


def _portfolio_row(
    graph: MWISGraph,
    total_budget: int,
    label: str,
    order: Sequence[int],
    estimates: Sequence[float],
    probe_used: int,
    main: dict[str, object],
    shadow: dict[str, object] | None,
    trigger_margin: float,
) -> dict[str, object]:
    if shadow is None:
        triggered = True
        chosen = main
        shadow_score = None
        shadow_safe = None
        shadow_evaluations = 0
    else:
        shadow_score = float(shadow["final_score"])
        triggered = float(main["final_score"]) > (
            (1.0 + trigger_margin) * shadow_score + TOL
        )
        chosen = main if triggered else shadow
        shadow_safe = float(chosen["final_score"]) + TOL >= shadow_score
        shadow_evaluations = int(shadow["evaluations"])
    result = {
        "arm": label,
        "triggered": triggered,
        "chosen_policy": label if triggered else "greedy-shadow",
        "protective_order": list(order),
        "block_value_estimates": list(estimates),
        "probe_evaluations": probe_used,
        "main_evaluations": int(main["evaluations"]),
        "shadow_evaluations": shadow_evaluations,
        "main_branch_score": float(main["final_score"]),
        "shadow_score": shadow_score,
        "shadow_safe": shadow_safe,
        "final_selected": int(chosen["final_selected"]),
        "final_score": float(chosen["final_score"]),
        "evaluations": probe_used + int(main["evaluations"]) + shadow_evaluations,
        "defence_evaluations": int(main.get("defence_evaluations", 0)),
        "completion_evaluations": int(main.get("completion_evaluations", 0)),
        "block_cap": int(main.get("block_cap", 0)),
        "stops": main.get("stops", []),
        "shadow_stopped_on_stall": None
        if shadow is None
        else bool(shadow.get("stopped_on_stall", False)),
        "shadow_last_improvement_evaluation": None
        if shadow is None
        else int(shadow.get("last_improvement_evaluation", 0)),
    }
    if result["evaluations"] != total_budget:
        raise AssertionError("portfolio must use its exact total budget")
    if not graph.is_independent(int(result["final_selected"])):
        raise AssertionError("portfolio returned an infeasible solution")
    return result


def run_fixed_seq_one(
    graph: MWISGraph, seed: int, total_budget: int
) -> dict[str, object]:
    source = run_seq_portfolio(
        graph,
        seed,
        total_budget,
        "cyclic",
        probe_fraction=PROBE_FRACTION,
    )
    return {
        **source,
        "arm": "victim-first(1%)-fixed-shadow",
        "main_evaluations": int(source["order_evaluations"]),
        "main_branch_score": float(source["order_branch_score"]),
        "shadow_evaluations": int(source["greedy_shadow_evaluations"]),
        "shadow_score": float(source["greedy_shadow_score"]),
        "shadow_last_improvement_evaluation": None,
        "shadow_stopped_on_stall": False,
    }


def run_fixed_go_one(
    graph: MWISGraph, seed: int, total_budget: int
) -> dict[str, object]:
    source = run_order_portfolio(
        graph,
        seed,
        total_budget,
        probe_fraction=PROBE_FRACTION,
        main_scheduler="fixed-order",
    )
    return {
        **source,
        "arm": "GO(1%)-fixed-shadow",
        "main_evaluations": int(source["order_evaluations"]),
        "main_branch_score": float(source["order_branch_score"]),
        "shadow_evaluations": int(source["greedy_shadow_evaluations"]),
        "shadow_score": float(source["greedy_shadow_score"]),
        "shadow_safe": float(source["final_score"]) + TOL
        >= float(source["greedy_shadow_score"]),
        "shadow_last_improvement_evaluation": None,
        "shadow_stopped_on_stall": False,
    }


def run_adaptive_seq_one(
    graph: MWISGraph,
    seed: int,
    total_budget: int,
    trigger_margin: float = TRIGGER_MARGIN,
) -> dict[str, object]:
    probe_budget = int(math.floor(PROBE_FRACTION * total_budget))
    fixed_main_budget = int(math.floor(FIXED_MAIN_FRACTION * total_budget))
    shadow_cap = total_budget - probe_budget - fixed_main_budget
    order, warmed, probe_used = _order_from_probe(graph, seed, probe_budget)
    shadow = run_greedy_trace(graph, seed, shadow_cap, stop_on_stall=True)
    main_budget = total_budget - probe_used - int(shadow["evaluations"])
    main = _seq_main(
        graph,
        _seed(seed, "e16-gobb-value-order"),
        main_budget,
        order,
        "cyclic",
        BALANCED_KAPPA,
        BALANCED_LAMBDA,
    )
    result = _portfolio_row(
        graph,
        total_budget,
        "victim-first(1%)-adaptive-shadow",
        order,
        [float(row["score"]) for row in warmed],
        probe_used,
        main,
        shadow,
        trigger_margin,
    )
    result["shadow_cap"] = shadow_cap
    return result


def run_no_shadow_seq_one(
    graph: MWISGraph, seed: int, total_budget: int
) -> dict[str, object]:
    probe_budget = int(math.floor(PROBE_FRACTION * total_budget))
    order, warmed, probe_used = _order_from_probe(graph, seed, probe_budget)
    main_budget = total_budget - probe_used
    main = _seq_main(
        graph,
        _seed(seed, "e16-gobb-value-order"),
        main_budget,
        order,
        "cyclic",
        BALANCED_KAPPA,
        BALANCED_LAMBDA,
    )
    result = _portfolio_row(
        graph,
        total_budget,
        "victim-first(1%)-no-shadow",
        order,
        [float(row["score"]) for row in warmed],
        probe_used,
        main,
        None,
        TRIGGER_MARGIN,
    )
    result["triggered"] = None
    return result
