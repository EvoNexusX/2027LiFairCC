from __future__ import annotations

import math
import random
from typing import Sequence

from blackbox_search import MWISOracle
from graph import _seed


TOL = 1e-12
WARM_BUDGET = 900


def _fair_shares(total: int, count: int, seed: int) -> list[int]:
    if count <= 0:
        return []
    base, extra = divmod(total, count)
    shares = [base] * count
    order = list(range(count))
    random.Random(seed).shuffle(order)
    for index in order[:extra]:
        shares[index] += 1
    return shares


def _search_vertices(
    oracle: MWISOracle,
    vertices: Sequence[int],
    selected: int,
    score: float,
    budget: int,
    seed: int,
    fixed_mask: int = 0,
) -> tuple[int, float, int]:
    before = oracle.calls
    rng = random.Random(seed)
    order = list(vertices)
    while oracle.calls - before < budget and oracle.remaining > 0 and order:
        rng.shuffle(order)
        count = min(len(order), budget - (oracle.calls - before), oracle.remaining)
        best_score = score
        best: list[tuple[int, float]] = []
        for vertex in order[:count]:
            candidate, candidate_score = oracle.transition(selected, score, vertex)
            if candidate & fixed_mask != fixed_mask:
                continue
            if candidate_score > best_score + TOL:
                best_score = candidate_score
                best = [(candidate, candidate_score)]
            elif best and math.isclose(candidate_score, best_score, abs_tol=TOL):
                best.append((candidate, candidate_score))
        if best:
            selected, score = rng.choice(best)
    return selected, score, oracle.calls - before


def _warm_blocks(
    oracle: MWISOracle,
    blocks: Sequence[Sequence[int]],
    seed: int,
) -> list[dict[str, object]]:
    nonempty = [block for block, vertices in enumerate(blocks) if vertices]
    shares = _fair_shares(
        min(WARM_BUDGET, oracle.remaining), len(nonempty), _seed(seed, "e15-warm-shares")
    )
    warmed = [
        {"block": block, "mask": 0, "score": 0.0, "evaluations": 0, "size": len(vertices)}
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
    return warmed


def _scan_best_move(
    oracle: MWISOracle,
    vertices: Sequence[int],
    selected: int,
    score: float,
    rng: random.Random,
    budget: int,
) -> tuple[int, float, int]:
    count = min(len(vertices), budget, oracle.remaining)
    best_score = score
    best: list[int] = []
    for vertex in vertices[:count]:
        candidate, candidate_score = oracle.transition(selected, score, vertex)
        if candidate_score > best_score + TOL:
            best_score = candidate_score
            best = [candidate]
        elif best and math.isclose(candidate_score, best_score, abs_tol=TOL):
            best.append(candidate)
    if best:
        return rng.choice(best), best_score, count
    return selected, score, count


def _fixed_order_search(
    oracle: MWISOracle,
    blocks: Sequence[Sequence[int]],
    order: Sequence[int],
    budget: int,
    seed: int,
) -> tuple[int, float, int]:
    before = oracle.calls
    selected = 0
    score = 0.0
    best_selected = 0
    best_score = 0.0
    cursor = 0
    rngs = {block: random.Random(_seed(seed, f"e15-eop-block-{block}")) for block in order}
    while oracle.calls - before < budget and oracle.remaining > 0 and order:
        block = order[cursor % len(order)]
        cursor += 1
        selected, score, used = _scan_best_move(
            oracle, blocks[block], selected, score, rngs[block], budget - (oracle.calls - before)
        )
        if used <= 0:
            break
        if score > best_score + TOL:
            best_selected, best_score = selected, score
    return best_selected, best_score, oracle.calls - before
