from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Iterable, Sequence

from graph import MWISGraph, _bits, _rotating_argmax, _seed


TOL = 1e-12
TOP_PER_BLOCK = 3
CANDIDATE_LIMIT = 12
PAIR_LIMIT = 8


@dataclass(frozen=True)
class ProbeRecord:
    gate_vertex: int
    victim_block: int
    door_gain: float
    exposure_hat: float
    theta_hat: float
    defence_mask: int
    without_gain: float
    with_gain: float
    interaction_loss: float


@dataclass(frozen=True)
class ProbeResult:
    triggered: bool
    records: tuple[ProbeRecord, ...]
    evaluations: int
    cap: int
    scan_evaluations: int
    interaction_evaluations: int
    context_evaluations: int
    scanned_vertices: int
    candidate_count: int
    interaction_count: int
    context_pair_count: int
    candidate_vertices: tuple[int, ...]
    trigger_ratios: tuple[tuple[int, float], ...]
    truncated: bool


class MWISOracle:

    def __init__(self, graph: MWISGraph, limit: int):
        self._graph = graph
        self.limit = int(limit)
        self.calls = 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.calls)

    def transition(self, selected: int, score: float, vertex: int) -> tuple[int, float]:
        if self.calls >= self.limit:
            raise RuntimeError("oracle evaluation limit exhausted")
        self.calls += 1
        bit = 1 << vertex
        if selected & bit:
            return selected & ~bit, score - self._graph.weights[vertex]
        removed = selected & self._graph.adjacency[vertex]
        candidate = (selected & ~self._graph.adjacency[vertex]) | bit
        candidate_score = (
            score
            - sum(self._graph.weights[value] for value in _bits(removed))
            + self._graph.weights[vertex]
        )
        return candidate, candidate_score

    def value(self, selected: int) -> float | None:
        if self.calls >= self.limit:
            raise RuntimeError("oracle evaluation limit exhausted")
        self.calls += 1
        if not self._graph.is_independent(selected):
            return None
        return self._graph.score(selected)


def block_vertices(communities: Sequence[int], k: int) -> tuple[tuple[int, ...], ...]:
    values: list[list[int]] = [[] for _ in range(k)]
    for vertex, block in enumerate(communities):
        values[block].append(vertex)
    return tuple(tuple(block) for block in values)


def _round_robin_vertices(
    blocks: Sequence[Sequence[int]], seed: int
) -> Iterable[tuple[int, int]]:
    rng = random.Random(_seed(seed, "e14-probe-scan"))
    order = [index for index, values in enumerate(blocks) if values]
    rng.shuffle(order)
    shuffled = {}
    for block in order:
        values = list(blocks[block])
        random.Random(_seed(seed, f"e14-probe-block-{block}")).shuffle(values)
        shuffled[block] = values
    cursor = 0
    while order:
        next_order = []
        for block in order:
            values = shuffled[block]
            if cursor < len(values):
                yield block, values[cursor]
            if cursor + 1 < len(values):
                next_order.append(block)
        order = next_order
        cursor += 1


def _local_context_search(
    oracle: MWISOracle,
    vertices: Sequence[int],
    start_mask: int,
    start_score: float,
    gate_vertex: int | None,
    budget: int,
    seed: int,
) -> tuple[int, float, int]:
    selected = start_mask
    score = start_score
    used_before = oracle.calls
    rng = random.Random(seed)
    order = list(vertices)
    while oracle.calls - used_before < budget and oracle.remaining > 0:
        rng.shuffle(order)
        best_score = score
        best_masks: list[int] = []
        for vertex in order:
            if oracle.calls - used_before >= budget or oracle.remaining <= 0:
                break
            candidate, candidate_score = oracle.transition(selected, score, vertex)
            if gate_vertex is not None and not candidate & (1 << gate_vertex):
                continue
            if candidate_score > best_score + TOL:
                best_score = candidate_score
                best_masks = [candidate]
            elif best_masks and math.isclose(candidate_score, best_score, abs_tol=TOL):
                best_masks.append(candidate)
        if not best_masks:
            break
        selected = rng.choice(best_masks)
        score = best_score
    return selected, score, oracle.calls - used_before


def run_probe(
    graph: MWISGraph,
    seed: int,
    total_budget: int,
    probe_fraction: float,
    threshold: float = 1.25,
) -> ProbeResult:
    if not 0.0 <= probe_fraction <= 0.05 + TOL:
        raise ValueError("probe_fraction must be in [0, 0.05]")
    cap = int(math.floor(total_budget * probe_fraction))
    if cap <= 0:
        return ProbeResult(False, (), 0, cap, 0, 0, 0, 0, 0, 0, 0, (), (), False)

    oracle = MWISOracle(graph, cap)
    blocks = block_vertices(graph.communities, graph.k)
    scan_limit = int(math.floor(0.40 * cap))
    interaction_limit = int(math.floor(0.20 * cap))

    top: list[list[tuple[float, int]]] = [[] for _ in range(graph.k)]
    scanned = 0
    for block, vertex in _round_robin_vertices(blocks, seed):
        if oracle.calls >= scan_limit:
            break
        _, gain = oracle.transition(0, 0.0, vertex)
        scanned += 1
        if gain <= TOL:
            continue
        top[block].append((gain, vertex))
        top[block].sort(reverse=True)
        del top[block][TOP_PER_BLOCK:]
    scan_used = oracle.calls

    candidates = sorted(
        ((gain, vertex, block) for block, values in enumerate(top) for gain, vertex in values),
        reverse=True,
    )[:CANDIDATE_LIMIT]
    representatives = [(values[0][1], values[0][0], block) for block, values in enumerate(top) if values]
    rng = random.Random(_seed(seed, "e14-interactions"))
    rng.shuffle(representatives)

    interactions: list[tuple[float, float, int, int]] = []
    interaction_end = min(cap, scan_used + interaction_limit)
    for door_gain, gate, owner in candidates:
        for representative, representative_gain, victim in representatives:
            if victim == owner or oracle.calls >= interaction_end:
                continue
            if door_gain <= representative_gain + TOL:
                continue
            candidate, pair_score = oracle.transition(1 << gate, door_gain, representative)
            lost_gate = not bool(candidate & (1 << gate))
            loss = door_gain + representative_gain - pair_score
            if lost_gate or loss > TOL:
                interactions.append((max(loss, door_gain if lost_gate else loss), door_gain, gate, victim))
        if oracle.calls >= interaction_end:
            break
    interaction_used = oracle.calls - scan_used
    interactions.sort(reverse=True)
    interactions = interactions[:PAIR_LIMIT]

    context_start = oracle.calls
    remaining_pairs = len(interactions)
    probed: list[ProbeRecord] = []
    for interaction_loss, door_gain, gate, victim in interactions:
        if oracle.remaining < 2 or remaining_pairs <= 0:
            break
        pair_budget = oracle.remaining // remaining_pairs
        one_context = max(1, pair_budget // 2)
        without_mask, without_score, _ = _local_context_search(
            oracle,
            blocks[victim],
            0,
            0.0,
            None,
            one_context,
            _seed(seed, f"e14-context-{gate}-{victim}"),
        )
        with_budget = min(one_context, oracle.remaining)
        _, with_score, _ = _local_context_search(
            oracle,
            blocks[victim],
            1 << gate,
            door_gain,
            gate,
            with_budget,
            _seed(seed, f"e14-context-{gate}-{victim}"),
        )
        without_gain = without_score
        with_gain = with_score - door_gain
        exposure = without_gain - with_gain
        probed.append(
            ProbeRecord(
                gate_vertex=gate,
                victim_block=victim,
                door_gain=door_gain,
                exposure_hat=exposure,
                theta_hat=without_gain,
                defence_mask=without_mask,
                without_gain=without_gain,
                with_gain=with_gain,
                interaction_loss=interaction_loss,
            )
        )
        remaining_pairs -= 1
    context_used = oracle.calls - context_start

    by_gate: dict[int, list[ProbeRecord]] = {}
    for record in probed:
        by_gate.setdefault(record.gate_vertex, []).append(record)
    trigger_ratios = []
    triggered_gates = []
    for gate, values in by_gate.items():
        exposure_sum = sum(max(0.0, value.exposure_hat) for value in values)
        door_gain = values[0].door_gain
        ratio = exposure_sum / door_gain if door_gain > TOL else 0.0
        trigger_ratios.append((gate, ratio))
        if exposure_sum > threshold * door_gain + TOL:
            triggered_gates.append((ratio, gate, values))
    triggered_gates.sort(reverse=True)

    chosen: list[ProbeRecord] = []
    used_gates: set[int] = set()
    used_victims: set[int] = set()
    for _, gate, values in triggered_gates:
        if gate in used_gates:
            continue
        for value in sorted(values, key=lambda item: item.exposure_hat, reverse=True):
            if value.victim_block in used_victims or value.exposure_hat <= TOL:
                continue
            chosen.append(value)
            used_victims.add(value.victim_block)
        if any(value.gate_vertex == gate for value in chosen):
            used_gates.add(gate)

    return ProbeResult(
        triggered=bool(chosen),
        records=tuple(chosen),
        evaluations=oracle.calls,
        cap=cap,
        scan_evaluations=scan_used,
        interaction_evaluations=interaction_used,
        context_evaluations=context_used,
        scanned_vertices=scanned,
        candidate_count=len(candidates),
        interaction_count=len(interactions),
        context_pair_count=len(probed),
        candidate_vertices=tuple(value[1] for value in candidates),
        trigger_ratios=tuple(sorted(trigger_ratios)),
        truncated=oracle.calls >= cap,
    )


def _repair_candidate(
    oracle: MWISOracle,
    selected: int,
    score: float,
    record: ProbeRecord,
    victim_mask: int,
) -> tuple[int, float, bool]:
    candidate = (selected & ~victim_mask & ~(1 << record.gate_vertex)) | record.defence_mask
    value = oracle.value(candidate)
    if value is None or value + record.door_gain < score - TOL:
        return selected, score, False
    return candidate, value, candidate != selected


def run_search(
    graph: MWISGraph,
    seed: int,
    total_budget: int = 30_000,
    scheduler: str = "greedy",
    probe_fraction: float = 0.0,
) -> dict[str, object]:
    if scheduler not in {"greedy", "balanced", "gated-bb"}:
        raise ValueError("unknown scheduler")
    probe = (
        run_probe(graph, seed, total_budget, probe_fraction)
        if scheduler == "gated-bb"
        else ProbeResult(False, (), 0, 0, 0, 0, 0, 0, 0, 0, 0, (), (), False)
    )
    oracle = MWISOracle(graph, total_budget - probe.evaluations)
    blocks = block_vertices(graph.communities, graph.k)
    block_masks = tuple(sum(1 << vertex for vertex in values) for values in blocks)
    selected = 0
    score = 0.0
    best_selected = 0
    best_score = 0.0
    resources = [0] * graph.k
    recent_gain = [0.0] * graph.k
    rr_cursor = 0
    rngs = [random.Random(_seed(seed, f"e14-search-block-{block}")) for block in range(graph.k)]
    repair_accepts = 0
    lock_rejections = 0

    for index, record in enumerate(probe.records):
        if oracle.remaining <= 0:
            break
        selected, score, accepted = _repair_candidate(
            oracle, selected, score, record, block_masks[record.victim_block]
        )
        repair_accepts += int(accepted)
        if score > best_score + TOL:
            best_selected, best_score = selected, score

    def choose_block() -> int:
        nonlocal rr_cursor
        if probe.triggered:
            vulnerable = []
            for index, record in enumerate(probe.records):
                present = (selected & record.defence_mask).bit_count()
                total = max(1, record.defence_mask.bit_count())
                if present < total:
                    vulnerable.append((present / total, record.victim_block))
            if vulnerable:
                best = min(value for value, _ in vulnerable)
                return min(block for value, block in vulnerable if math.isclose(value, best, abs_tol=TOL))
        if scheduler == "greedy" or (scheduler == "gated-bb" and not probe.triggered):
            choice = _rotating_argmax(recent_gain, rr_cursor)
        else:
            total = sum(resources)
            target = 0.60 * total / graph.k
            priorities = [recent_gain[index] + max(0.0, target - resources[index]) for index in range(graph.k)]
            choice = _rotating_argmax(priorities, rr_cursor)
        rr_cursor = (choice + 1) % graph.k
        return choice

    allocations = 0
    while oracle.remaining > 0:
        block = choose_block()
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
            elif best_masks and math.isclose(candidate_score, best_value, abs_tol=TOL):
                best_masks.append(candidate)
        if best_masks:
            candidate = rngs[block].choice(best_masks)
            delta = best_value - score
            allowed = True
            if probe.triggered:
                for record in probe.records:
                    if oracle.remaining <= 0:
                        allowed = False
                        break
                    base_mask = candidate & ~block_masks[record.victim_block]
                    base_value = oracle.value(base_mask)
                    if base_value is None:
                        allowed = False
                        break
                    marginal = best_value - base_value
                    if marginal < record.theta_hat - TOL and delta < record.door_gain - TOL:
                        allowed = False
                        lock_rejections += 1
                        break
            if allowed:
                selected, score = candidate, best_value
                if score > best_score + TOL:
                    best_selected, best_score = selected, score
        used = oracle.calls - before_calls
        if used <= 0:
            break
        resources[block] += used
        recent_gain[block] = (score - before_score) / used

    result = {
        "seed": seed,
        "scheduler": scheduler,
        "total_budget": total_budget,
        "probe_fraction": probe_fraction,
        "probe": {
            **asdict(probe),
            "records": [asdict(record) for record in probe.records],
        },
        "triggered": probe.triggered,
        "final_selected": best_selected,
        "final_score": best_score,
        "probe_evaluations": probe.evaluations,
        "search_evaluations": oracle.calls,
        "evaluations": probe.evaluations + oracle.calls,
        "allocations": allocations,
        "resources": resources,
        "repair_accepts": repair_accepts,
        "lock_rejections": lock_rejections,
    }
    if result["evaluations"] > total_budget:
        raise AssertionError("search exceeded its total budget")
    if not graph.is_independent(best_selected):
        raise AssertionError("search returned an infeasible solution")
    return result
