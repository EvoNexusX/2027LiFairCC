from __future__ import annotations

import math
import random
from typing import Sequence

from blackbox_search import MWISOracle, block_vertices, run_search
from pvbb_search import _scan_best_move as _go_scan
from scheduler_arms import BALANCED_KAPPA, BALANCED_LAMBDA, _probe_block_values, _stable_argmax
from order_portfolio import ORDER_SEARCH_FRACTION, TRIGGER_MARGIN
from graph import MWISGraph, _seed


TOL = 1e-12
DEFAULT_PROBE_FRACTION = 0.03
STALL_MULTIPLIER = 2
BLOCK_CAP_MULTIPLIER = 3.0


def _order_from_probe(
    graph: MWISGraph, seed: int, probe_budget: int
) -> tuple[tuple[int, ...], list[dict[str, object]], int]:
    warmed, used = _probe_block_values(graph, seed, probe_budget)
    blocks = block_vertices(graph.communities, graph.k)
    order = tuple(
        sorted(
            (block for block, vertices in enumerate(blocks) if vertices),
            key=lambda block: (float(warmed[block]["score"]), block),
        )
    )
    return order, warmed, used


def _seq_main(
    graph: MWISGraph,
    seed: int,
    budget: int,
    order: Sequence[int],
    completion: str,
    rho: float,
    lambda_value: float,
) -> dict[str, object]:
    if completion not in {"cyclic", "balanced"}:
        raise ValueError("unknown completion scheduler")
    blocks = block_vertices(graph.communities, graph.k)
    active = tuple(block for block in order if blocks[block])
    oracle = MWISOracle(graph, budget)
    selected = 0
    score = 0.0
    best_selected = 0
    best_score = 0.0
    resources = [0] * graph.k
    recent_gain = [0.0] * graph.k
    rngs = {
        block: random.Random(_seed(seed, f"e15-eop-block-{block}"))
        for block in active
    }
    cap = max(1, int(math.floor(BLOCK_CAP_MULTIPLIER * budget / len(active))))
    stops: list[dict[str, object]] = []

    for block in active:
        block_used = 0
        stagnant = 0
        stall_limit = STALL_MULTIPLIER * len(blocks[block])
        stop_reason = "stalled"
        while stagnant < stall_limit and block_used < cap and oracle.remaining > 0:
            allowed = min(oracle.remaining, cap - block_used)
            before = score
            selected, score, used = _go_scan(
                oracle, blocks[block], selected, score, rngs[block], allowed
            )
            if used <= 0:
                raise AssertionError("sequential phase made no progress")
            block_used += used
            resources[block] += used
            gain = score - before
            recent_gain[block] = gain / used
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
        if completion == "cyclic":
            block = active[cursor % len(active)]
            cursor += 1
        else:
            total = sum(resources)
            target = rho * total / len(active)
            priorities = {
                block: recent_gain[block]
                + lambda_value * max(0.0, target - resources[block])
                for block in active
            }
            block = _stable_argmax(priorities, active)
        before = score
        selected, score, used = _go_scan(
            oracle, blocks[block], selected, score, rngs[block], oracle.remaining
        )
        if used <= 0:
            raise AssertionError("completion phase made no progress")
        resources[block] += used
        recent_gain[block] = (score - before) / used
        if score > best_score + TOL:
            best_selected, best_score = selected, score

    if not graph.is_independent(best_selected):
        raise AssertionError("main branch returned an infeasible solution")
    return {
        "final_selected": best_selected,
        "final_score": best_score,
        "evaluations": oracle.calls,
        "defence_evaluations": defence_evaluations,
        "completion_evaluations": oracle.calls - defence_evaluations,
        "resources": resources,
        "stops": stops,
        "block_cap": cap,
    }


def _portfolio_result(
    graph: MWISGraph,
    seed: int,
    total_budget: int,
    probe_fraction: float,
    order: Sequence[int],
    warmed: Sequence[dict[str, object]],
    probe_used: int,
    main: dict[str, object],
    label: str,
    trigger_margin: float,
) -> dict[str, object]:
    shadow_budget = total_budget - probe_used - int(main["evaluations"])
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
        "arm": label,
        "triggered": triggered,
        "chosen_policy": label if triggered else "greedy-shadow",
        "protective_order": list(order),
        "block_value_estimates": [float(row["score"]) for row in warmed],
        "order_branch_score": float(main["final_score"]),
        "greedy_shadow_score": float(shadow["final_score"]),
        "probe_evaluations": probe_used,
        "order_evaluations": int(main["evaluations"]),
        "greedy_shadow_evaluations": int(shadow["evaluations"]),
        "evaluations": probe_used
        + int(main["evaluations"])
        + int(shadow["evaluations"]),
        "final_selected": int(chosen["final_selected"]),
        "final_score": float(chosen["final_score"]),
        "shadow_safe": float(chosen["final_score"]) + TOL
        >= float(shadow["final_score"]),
        "defence_evaluations": int(main.get("defence_evaluations", 0)),
        "completion_evaluations": int(main.get("completion_evaluations", 0)),
        "block_cap": int(main.get("block_cap", 0)),
        "stops": main.get("stops", []),
    }
    if result["evaluations"] != total_budget:
        raise AssertionError("portfolio must use its exact total budget")
    if not graph.is_independent(int(result["final_selected"])):
        raise AssertionError("portfolio returned an infeasible solution")
    return result


def run_seq_portfolio(
    graph: MWISGraph,
    seed: int,
    total_budget: int,
    completion: str,
    probe_fraction: float = DEFAULT_PROBE_FRACTION,
    rho: float = BALANCED_KAPPA,
    lambda_value: float = BALANCED_LAMBDA,
    trigger_margin: float = TRIGGER_MARGIN,
) -> dict[str, object]:
    probe_budget = int(math.floor(probe_fraction * total_budget))
    main_budget = int(math.floor(ORDER_SEARCH_FRACTION * total_budget))
    if min(probe_budget, main_budget) <= 0:
        raise ValueError("budget too small for the portfolio")
    order, warmed, probe_used = _order_from_probe(graph, seed, probe_budget)
    order_seed = _seed(seed, "e16-gobb-value-order")
    main = _seq_main(
        graph, order_seed, main_budget, order, completion, rho, lambda_value
    )
    label = "victim-first" if completion == "cyclic" else "victim-first->BAL"
    return _portfolio_result(
        graph,
        seed,
        total_budget,
        probe_fraction,
        order,
        warmed,
        probe_used,
        main,
        label,
        trigger_margin,
    )
