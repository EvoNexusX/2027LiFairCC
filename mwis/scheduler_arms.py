from __future__ import annotations

import math
import random
from typing import Sequence

from blackbox_search import MWISOracle, block_vertices, run_search
from pvbb_search import _fair_shares, _fixed_order_search, _search_vertices
from order_portfolio import (
    ORDER_SEARCH_FRACTION,
    TOTAL_BUDGET,
    TRIGGER_MARGIN,
    WARM_FRACTION,
)
from graph import MWISGraph, _seed


TOL = 1e-12
UCB_C = 0.1
BALANCED_KAPPA = 0.60
BALANCED_LAMBDA = 1.0


def _stable_argmax(
    values: dict[int, float], order: Sequence[int]
) -> int:
    best = max(values.values())
    for block in order:
        if block in values and math.isclose(
            values[block], best, rel_tol=0.0, abs_tol=1e-15
        ):
            return block
    raise AssertionError("argmax over nonempty values must return")


def _scan_best_move(
    oracle: MWISOracle,
    vertices: Sequence[int],
    selected: int,
    score: float,
    rng: random.Random,
) -> tuple[int, float, int]:
    before = oracle.calls
    count = min(len(vertices), oracle.remaining)
    best_value = score
    best_masks: list[int] = []
    for vertex in vertices[:count]:
        candidate, candidate_score = oracle.transition(selected, score, vertex)
        if candidate_score > best_value + TOL:
            best_value = candidate_score
            best_masks = [candidate]
        elif best_masks and math.isclose(
            candidate_score, best_value, rel_tol=0.0, abs_tol=TOL
        ):
            best_masks.append(candidate)
    if best_masks:
        return rng.choice(best_masks), best_value, oracle.calls - before
    return selected, score, oracle.calls - before


def run_adaptive_search(
    graph: MWISGraph,
    seed: int,
    budget: int,
    scheduler: str,
    first_service_order: Sequence[int] = (),
) -> dict[str, object]:
    if scheduler not in {"balanced-order", "ucb"}:
        raise ValueError(f"unknown adaptive scheduler: {scheduler}")
    if budget <= 0:
        raise ValueError("budget must be positive")
    blocks = block_vertices(graph.communities, graph.k)
    active = tuple(block for block, values in enumerate(blocks) if values)
    if not active:
        raise ValueError("at least one nonempty block is required")
    if first_service_order:
        ordered = tuple(block for block in first_service_order if block in active)
        if set(ordered) != set(active) or len(ordered) != len(active):
            raise ValueError("first_service_order must contain every active block once")
    else:
        ordered = active

    oracle = MWISOracle(graph, budget)
    selected = 0
    score = 0.0
    best_selected = 0
    best_score = 0.0
    resources = [0] * graph.k
    plays = [0] * graph.k
    recent_gain = [0.0] * graph.k
    rngs = [
        random.Random(_seed(seed, f"e14-search-block-{block}"))
        for block in range(graph.k)
    ]
    initial = list(ordered) if scheduler == "balanced-order" else []
    service_order: list[int] = []

    while oracle.remaining > 0:
        if initial:
            block = initial.pop(0)
        elif scheduler == "balanced-order":
            total = sum(resources)
            target = BALANCED_KAPPA * total / len(active)
            priorities = {
                block: recent_gain[block]
                + BALANCED_LAMBDA * max(0.0, target - resources[block])
                for block in active
            }
            block = _stable_argmax(priorities, ordered)
        else:
            unplayed = [block for block in active if plays[block] == 0]
            if unplayed:
                block = unplayed[0]
            else:
                rounds = max(2, sum(plays))
                priorities = {
                    block: recent_gain[block]
                    + UCB_C * math.sqrt(math.log(rounds) / plays[block])
                    for block in active
                }
                block = _stable_argmax(priorities, active)

        service_order.append(block)
        before_score = score
        selected, score, used = _scan_best_move(
            oracle, blocks[block], selected, score, rngs[block]
        )
        if used <= 0:
            raise AssertionError("active block scan used no evaluations")
        resources[block] += used
        plays[block] += 1
        recent_gain[block] = (score - before_score) / used
        if score > best_score + TOL:
            best_selected, best_score = selected, score

    if not graph.is_independent(best_selected):
        raise AssertionError("adaptive search returned an infeasible solution")
    return {
        "seed": seed,
        "scheduler": scheduler,
        "evaluations": oracle.calls,
        "final_selected": best_selected,
        "final_score": best_score,
        "resources": resources,
        "plays": plays,
        "recent_gain": recent_gain,
        "allocations": len(service_order),
        "first_service_order": list(dict.fromkeys(service_order)),
    }


def _probe_block_values(
    graph: MWISGraph, seed: int, budget: int
) -> tuple[list[dict[str, object]], int]:
    blocks = block_vertices(graph.communities, graph.k)
    nonempty = [block for block, vertices in enumerate(blocks) if vertices]
    oracle = MWISOracle(graph, budget)
    shares = _fair_shares(budget, len(nonempty), _seed(seed, "e15-warm-shares"))
    warmed = [
        {
            "block": block,
            "mask": 0,
            "score": 0.0,
            "evaluations": 0,
            "size": len(vertices),
        }
        for block, vertices in enumerate(blocks)
    ]
    for position, block in enumerate(nonempty):
        mask, score, used = _search_vertices(
            oracle,
            blocks[block],
            0,
            0.0,
            shares[position],
            _seed(seed, f"e15-warm-{block}"),
        )
        warmed[block].update(mask=mask, score=score, evaluations=used)
    if oracle.calls != budget:
        raise AssertionError("block-value probe must use its exact budget")
    return warmed, oracle.calls


def run_order_portfolio(
    graph: MWISGraph,
    seed: int,
    total_budget: int = TOTAL_BUDGET,
    probe_fraction: float = WARM_FRACTION,
    main_scheduler: str = "fixed-order",
    trigger_margin: float = TRIGGER_MARGIN,
) -> dict[str, object]:
    if main_scheduler not in {"fixed-order", "balanced-order"}:
        raise ValueError("unknown order main scheduler")
    if not 0.0 < probe_fraction < 1.0 - ORDER_SEARCH_FRACTION:
        raise ValueError("probe fraction leaves no shadow budget")
    probe_budget = int(math.floor(probe_fraction * total_budget))
    order_budget = int(math.floor(ORDER_SEARCH_FRACTION * total_budget))
    if min(probe_budget, order_budget) <= 0:
        raise ValueError("total budget is too small for the order portfolio")
    warmed, probe_evaluations = _probe_block_values(graph, seed, probe_budget)
    blocks = block_vertices(graph.communities, graph.k)
    order = tuple(
        sorted(
            (block for block, vertices in enumerate(blocks) if vertices),
            key=lambda block: (float(warmed[block]["score"]), block),
        )
    )
    order_seed = _seed(seed, "e16-gobb-value-order")
    if main_scheduler == "fixed-order":
        oracle = MWISOracle(graph, order_budget)
        selected, score, used = _fixed_order_search(
            oracle, blocks, order, order_budget, order_seed
        )
        main = {
            "final_selected": selected,
            "final_score": score,
            "evaluations": used,
            "first_service_order": list(order),
        }
    else:
        main = run_adaptive_search(
            graph,
            order_seed,
            order_budget,
            "balanced-order",
            first_service_order=order,
        )
    shadow_budget = total_budget - probe_evaluations - order_budget
    shadow = run_search(graph, seed, shadow_budget, "greedy", 0.0)
    triggered = float(main["final_score"]) > (
        (1.0 + trigger_margin) * float(shadow["final_score"]) + TOL
    )
    chosen = main if triggered else shadow
    result = {
        "seed": seed,
        "total_budget": total_budget,
        "probe_fraction": probe_fraction,
        "trigger_margin": trigger_margin,
        "main_scheduler": main_scheduler,
        "triggered": triggered,
        "chosen_policy": main_scheduler if triggered else "greedy-shadow",
        "protective_order": list(order),
        "protective_first_service_order": list(main["first_service_order"]),
        "block_value_estimates": [float(row["score"]) for row in warmed],
        "order_branch_score": float(main["final_score"]),
        "greedy_shadow_score": float(shadow["final_score"]),
        "greedy_shadow_selected": int(shadow["final_selected"]),
        "probe_evaluations": probe_evaluations,
        "order_evaluations": int(main["evaluations"]),
        "greedy_shadow_evaluations": int(shadow["evaluations"]),
        "formal_evaluations": int(shadow["evaluations"]),
        "evaluations": (
            probe_evaluations
            + int(main["evaluations"])
            + int(shadow["evaluations"])
        ),
        "final_selected": int(chosen["final_selected"]),
        "final_score": float(chosen["final_score"]),
        "shadow_safe": float(chosen["final_score"]) + TOL
        >= float(shadow["final_score"]),
    }
    if result["evaluations"] != total_budget:
        raise AssertionError("order portfolio must use the exact total budget")
    if not graph.is_independent(int(result["final_selected"])):
        raise AssertionError("order portfolio returned an infeasible solution")
    return result
