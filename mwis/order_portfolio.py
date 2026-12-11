from __future__ import annotations

import math
from typing import Sequence

from blackbox_search import MWISOracle, block_vertices, run_search
from pvbb_search import _fixed_order_search, _warm_blocks
from graph import MWISGraph, _seed

TOL = 1e-12
TOTAL_BUDGET = 30_000
TRIGGER_MARGIN = 0.02
WARM_FRACTION = 0.03
ORDER_SEARCH_FRACTION = 0.70


def run_fixed_order(
    graph: MWISGraph,
    seed: int,
    budget: int,
    order: Sequence[int],
) -> dict[str, object]:
    blocks = block_vertices(graph.communities, graph.k)
    oracle = MWISOracle(graph, budget)
    selected, score, used = _fixed_order_search(oracle, blocks, order, budget, seed)
    if used != budget:
        raise AssertionError("fixed-order search must use its exact budget")
    return {
        "order": list(order),
        "final_selected": selected,
        "final_score": score,
        "evaluations": used,
    }


def run_gated_order(
    graph: MWISGraph,
    seed: int,
    total_budget: int = TOTAL_BUDGET,
    trigger_margin: float = TRIGGER_MARGIN,
) -> dict[str, object]:
    if total_budget <= 0:
        raise ValueError("total_budget must be positive")
    if trigger_margin < 0.0:
        raise ValueError("trigger_margin must be non-negative")
    warm_budget = int(math.floor(WARM_FRACTION * total_budget))
    order_budget = int(math.floor(ORDER_SEARCH_FRACTION * total_budget))
    if min(warm_budget, order_budget) <= 0:
        raise ValueError("total_budget is too small for the frozen portfolio")
    blocks = block_vertices(graph.communities, graph.k)
    probe = MWISOracle(graph, warm_budget)
    warmed = _warm_blocks(probe, blocks, seed)
    probe_evaluations = probe.calls
    if probe_evaluations != warm_budget:
        raise AssertionError("block-value probe must use its exact budget")
    order = tuple(
        sorted(
            (block for block, vertices in enumerate(blocks) if vertices),
            key=lambda block: (float(warmed[block]["score"]), block),
        )
    )
    order_result = run_fixed_order(
        graph,
        _seed(seed, "e16-gobb-value-order"),
        order_budget,
        order,
    )
    shadow_budget = total_budget - probe_evaluations - order_budget
    greedy_shadow = run_search(graph, seed, shadow_budget, "greedy", 0.0)
    triggered = float(order_result["final_score"]) > (
        (1.0 + trigger_margin) * float(greedy_shadow["final_score"]) + TOL
    )
    chosen = order_result if triggered else greedy_shadow
    chosen_policy = "value-ranked-order" if triggered else "greedy-shadow"

    result = {
        "seed": seed,
        "total_budget": total_budget,
        "trigger_margin": trigger_margin,
        "triggered": triggered,
        "chosen_policy": chosen_policy,
        "protective_winner": "value-ranked-order",
        "protective_order": list(order),
        "protective_first_service_order": list(order),
        "block_value_estimates": [float(row["score"]) for row in warmed],
        "order_branch_score": float(order_result["final_score"]),
        "greedy_shadow_score": float(greedy_shadow["final_score"]),
        "probe_evaluations": probe_evaluations,
        "order_evaluations": int(order_result["evaluations"]),
        "greedy_shadow_evaluations": int(greedy_shadow["evaluations"]),
        "formal_evaluations": int(greedy_shadow["evaluations"]),
        "evaluations": (
            probe_evaluations
            + int(order_result["evaluations"])
            + int(greedy_shadow["evaluations"])
        ),
        "final_selected": int(chosen["final_selected"]),
        "final_score": float(chosen["final_score"]),
        "race_trace": [
            {"kind": "value-ranked-order", "score": float(order_result["final_score"]), "evaluations": order_budget},
            {"kind": "greedy-shadow", "score": float(greedy_shadow["final_score"]), "evaluations": shadow_budget},
        ],
    }
    if result["evaluations"] != total_budget:
        raise AssertionError("GATED-ORDER-BB must use the exact total budget")
    return result


def run_multistart_greedy(
    graph: MWISGraph,
    seed: int,
    total_budget: int = TOTAL_BUDGET,
) -> dict[str, object]:
    pilot_budget = int(math.floor(0.02 * total_budget))
    pilots = []
    for index in range(6):
        candidate_seed = _seed(seed, f"e16-multistart-{index}")
        result = run_search(graph, candidate_seed, pilot_budget, "greedy", 0.0)
        pilots.append({
            "pilot": index,
            "seed": candidate_seed,
            "score": float(result["final_score"]),
        })
    chosen = max(pilots, key=lambda row: (float(row["score"]), -int(row["pilot"])))
    probe_evaluations = 6 * pilot_budget
    formal = run_search(
        graph,
        int(chosen["seed"]),
        total_budget - probe_evaluations,
        "greedy",
        0.0,
    )
    result = {
        "seed": seed,
        "total_budget": total_budget,
        "probe_evaluations": probe_evaluations,
        "formal_evaluations": int(formal["evaluations"]),
        "evaluations": probe_evaluations + int(formal["evaluations"]),
        "chosen_pilot": int(chosen["pilot"]),
        "chosen_seed": int(chosen["seed"]),
        "pilot_scores": [float(row["score"]) for row in pilots],
        "final_selected": int(formal["final_selected"]),
        "final_score": float(formal["final_score"]),
    }
    if result["evaluations"] != total_budget:
        raise AssertionError("Multi-start Greedy must use the exact total budget")
    return result
