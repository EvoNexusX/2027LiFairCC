# Balanced arm: service floor, then argmax_i (k_i + 1) / (c_i + 1) * m_i,
# where m_i is the median retention of role i's accepted gains.

from __future__ import annotations

import copy
import math
import statistics
from typing import Any

from workflow import ROLE_ORDER
from harness import greedy_choice


ARMS = ("greedy", "rr", "balanced")
BUDGET = 30
PROBE_GENERATIONS = 5
RHO = 0.1
FINAL_FLOOR = 3
ANCHOR_EPSILON = 0.05
ROTATION_WINDOW_COUNT = 4
ANCHOR_WINDOW_INDEX = 4
CHECKPOINT_GENERATIONS = (10, 15, 20, 25, 30)
TEST_CONFIGS = (
    "bare_minimal",
    "post_probe",
    "greedy",
    "rr",
    "balanced",
    "bare_strong",
)


def service_deficits(
    generation: int,
    service_counts: dict[str, int],
) -> dict[str, float]:
    if not PROBE_GENERATIONS < generation <= BUDGET:
        raise ValueError("generation must be 6..30")
    if set(service_counts) != set(ROLE_ORDER):
        raise ValueError("service_counts must contain exactly the five roles")
    return {
        role: max(0.0, RHO * generation - int(service_counts[role]))
        for role in ROLE_ORDER
    }


def rr_choice(generation: int) -> str:
    if not PROBE_GENERATIONS < generation <= BUDGET:
        raise ValueError("generation must be 6..30")
    return ROLE_ORDER[
        (generation - (PROBE_GENERATIONS + 1)) % len(ROLE_ORDER)
    ]


def _allowed_roles(
    generation: int,
    service_counts: dict[str, int],
) -> tuple[list[str], dict[str, Any]]:
    remaining = BUDGET - generation + 1
    gaps = {
        role: max(0, FINAL_FLOOR - int(service_counts[role]))
        for role in ROLE_ORDER
    }
    gap_total = sum(gaps.values())
    if remaining < gap_total:
        raise RuntimeError("final service floor is no longer feasible")
    deficits = service_deficits(generation, service_counts)
    terminal_floor_active = gap_total > 0 and remaining == gap_total
    deficit_roles = [
        role for role in ROLE_ORDER if deficits[role] > 1e-15
    ]
    if terminal_floor_active:
        allowed = [role for role in ROLE_ORDER if gaps[role] > 0]
        restriction = "terminal_floor"
    elif deficit_roles:
        allowed = deficit_roles
        restriction = "positive_deficit"
    else:
        allowed = list(ROLE_ORDER)
        restriction = "performance_slack"
    return allowed, {
        "deficits": deficits,
        "final_floor_gaps": gaps,
        "remaining_budget_including_this_generation": remaining,
        "terminal_floor_active": terminal_floor_active,
        "deficit_restriction_active": bool(deficit_roles) and not terminal_floor_active,
        "restriction": restriction,
    }


def gain_retention_by_role(
    acceptance_log: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    ordered = sorted(acceptance_log, key=lambda item: int(item["generation"]))
    result: dict[str, dict[str, Any]] = {}
    for role in ROLE_ORDER:
        strict_events = [
            item
            for item in ordered
            if item["role"] == role
            and bool(item.get("accepted"))
            and float(item.get("accepted_gain", 0.0)) > 1e-15
        ]
        latest_ratios: list[float] = []
        for event in strict_events:
            generation = int(event["generation"])
            window_index = int(event["evaluation_window_index_zero_based"])
            baseline = float(event["parent_current_window_f1"])
            gain = float(event["accepted_gain"])
            revisits = [
                later
                for later in ordered
                if int(later["generation"]) > generation
                and int(later["evaluation_window_index_zero_based"])
                == window_index
            ]
            if revisits:
                latest_ratios.append(
                    (
                        float(revisits[-1]["parent_current_window_f1"])
                        - baseline
                    )
                    / gain
                )
        result[role] = {
            "accepted_positive_gain_count": len(strict_events),
            "same_window_latest_retention_ratios": latest_ratios,
            "retention_median": (
                statistics.median(latest_ratios)
                if latest_ratios
                else 0.5
            ),
            "used_no_data_default": not latest_ratios,
        }
    return result


def balanced_scores(
    state: dict[str, Any],
    allowed_roles: list[str],
) -> dict[str, dict[str, float]]:
    retention = gain_retention_by_role(state["acceptance_log"])
    scores: dict[str, dict[str, float]] = {}
    for role in allowed_roles:
        stats = state["candidate_stats"][role]
        hits = int(stats["strict_improvement_candidate_count"])
        candidates = int(stats["candidate_count"])
        hit_rate = (hits + 1) / (candidates + 1)
        retention_value = float(retention[role]["retention_median"])
        scores[role] = {
            "strict_improvement_candidate_count": hits,
            "candidate_count": candidates,
            "hit_rate": hit_rate,
            "retention": retention_value,
            "score": hit_rate * retention_value,
        }
    return scores


def balanced_choice(
    scores: dict[str, dict[str, float]],
    service_counts: dict[str, int],
) -> str:
    maximum = max(item["score"] for item in scores.values())
    tied = [
        role
        for role in ROLE_ORDER
        if role in scores
        and math.isclose(scores[role]["score"], maximum, rel_tol=0.0, abs_tol=1e-15)
    ]
    return min(tied, key=lambda role: (int(service_counts[role]), ROLE_ORDER.index(role)))


def select_role(
    *,
    arm: str,
    generation: int,
    state: dict[str, Any],
    llm: Any,
) -> dict[str, Any]:
    if arm == "greedy":
        before_cursor = int(state["tie_cursor"])
        role, cursor = greedy_choice(state["delta_hat"], before_cursor)
        state["tie_cursor"] = cursor
        return {
            "arm": arm,
            "generation": generation,
            "rule": "argmax latest accepted current-window gain; fair cyclic tie-break",
            "delta_hat_before": copy.deepcopy(state["delta_hat"]),
            "tie_cursor_before": before_cursor,
            "tie_cursor_after": cursor,
            "selected_role": role,
        }
    if arm == "rr":
        return {
            "arm": arm,
            "generation": generation,
            "rule": "fixed round robin continuing after the probe",
            "selected_role": rr_choice(generation),
        }
    if arm == "balanced":
        allowed_roles, restriction = _allowed_roles(
            generation,
            state["service_counts"],
        )
        scores = balanced_scores(state, allowed_roles)
        return {
            "arm": arm,
            "generation": generation,
            "rule": "service floor then argmax (k+1)/(c+1) * retention",
            "selected_role": balanced_choice(scores, state["service_counts"]),
            "balanced_scores": scores,
            "payload": {
                "allowed_roles": allowed_roles,
                **restriction,
                "service_counts": copy.deepcopy(state["service_counts"]),
            },
        }
    raise ValueError(f"unknown arm: {arm}")
