from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Iterable, Sequence


STRATEGIES = (
    "greedy",
    "greedy_fair_tie",
    "greedy_zero_fair_tie",
    "fair",
    "balanced",
    "minimum_guarantee",
    "ucb",
    "seq",
    "defense_greedy",
)


@dataclass(frozen=True)
class MaskOMConfig:

    k: int
    ell: int
    large_block_size: int
    batch_size: int
    kappa: float = 0.25
    lambda_value: float | None = None
    weight_value: float | None = None
    ucb_coefficient: float | None = None
    gate_owners: tuple[int, ...] | None = None
    small_bit_value: float = 1.0
    independent_block_streams: bool = False

    def __post_init__(self) -> None:
        if self.k < 3:
            raise ValueError("k must be at least 3")
        if self.ell <= 0 or self.ell % 4 != 0:
            raise ValueError("ell must be a positive multiple of 4")
        if self.large_block_size <= 0 or self.batch_size <= 0:
            raise ValueError("block and batch sizes must be positive")
        if not 0 < self.kappa <= 0.5:
            raise ValueError("kappa must be in (0, 0.5]")
        if self.lambda_value is not None and self.lambda_value <= 0:
            raise ValueError("lambda_value must be positive")
        if self.weight_value is not None and not 0 < self.weight_value < self.ell:
            raise ValueError("weight_value must be in (0, ell)")
        if self.ucb_coefficient is not None and self.ucb_coefficient <= 0:
            raise ValueError("ucb_coefficient must be positive")
        if self.gate_owners is not None:
            if len(self.gate_owners) != self.k - 1:
                raise ValueError("gate_owners must contain one owner per small block")
            if any(not 0 <= owner < self.k for owner in self.gate_owners):
                raise ValueError("gate owner index out of range")
        if self.small_bit_value <= 0:
            raise ValueError("small_bit_value must be positive")

    @property
    def weight(self) -> float:
        return self.weight_value or (3 * self.ell / 4 + 0.5)

    @property
    def total_bits(self) -> int:
        return self.large_block_size + (self.k - 1) * (self.ell + 1)

    @property
    def large_subproblem_size(self) -> int:
        return self.subproblem_sizes[0]

    @property
    def owners(self) -> tuple[int, ...]:
        return self.gate_owners or (0,) * (self.k - 1)

    @property
    def subproblem_sizes(self) -> tuple[int, ...]:
        gate_counts = [0] * self.k
        for owner in self.owners:
            gate_counts[owner] += 1
        return (self.large_block_size + gate_counts[0],) + tuple(
            self.ell + gate_counts[index] for index in range(1, self.k)
        )

    def owned_gates(self, subproblem: int) -> tuple[int, ...]:
        return tuple(
            gate_index
            for gate_index, owner in enumerate(self.owners)
            if owner == subproblem
        )

    @property
    def gate_reward(self) -> float:

        return self.small_bit_value * self.weight

    @property
    def target_shares(self) -> tuple[float, ...]:
        small_share = self.kappa / (self.k - 1)
        return (0.5,) + (small_share,) * (self.k - 1)

    @property
    def proof_lambda_threshold(self) -> float:
        return 4 * self.k * self.batch_size * self.weight / self.ell

    @property
    def effective_lambda(self) -> float:
        return self.lambda_value or self.proof_lambda_threshold

    @property
    def effective_ucb_coefficient(self) -> float:
        return self.ucb_coefficient or self.weight

    def condition_report(self) -> dict[str, float | bool]:

        n = self.total_bits
        minimum_batch = 4 * math.log(n) ** 2
        minimum_ell = 32 * self.k * self.batch_size
        minimum_kappa = (
            5 * self.k**2 * self.ell * math.log(n) / self.large_block_size
        )
        return {
            "C1_large_block": (self.k - 1) * (self.ell + 1) <= n / 2,
            "C2_batch_lower": self.batch_size >= minimum_batch,
            "C2_batch_upper": self.batch_size <= self.ell / 16,
            "C3_ell": self.ell >= minimum_ell,
            "C3_lambda": self.effective_lambda >= self.proof_lambda_threshold,
            "C4_kappa": self.kappa >= minimum_kappa,
            "minimum_batch": minimum_batch,
            "minimum_ell": minimum_ell,
            "minimum_kappa": minimum_kappa,
        }


@dataclass(frozen=True)
class StepOutcome:
    gain: float
    grabbed_subproblem: int | None = None
    unlocked_subproblem: int | None = None
    proposed_gate: int | None = None

    @property
    def locked_subproblem(self) -> int | None:

        return self.grabbed_subproblem


@dataclass
class MaskOMState:

    config: MaskOMConfig
    large_ones: int
    small_ones: list[int]
    shared_bits: list[bool]
    fitness: float

    @classmethod
    def random(cls, config: MaskOMConfig, rng: random.Random) -> "MaskOMState":
        large_ones = _binomial_half(config.large_block_size, rng)
        small_ones = [_binomial_half(config.ell, rng) for _ in range(config.k - 1)]
        shared_bits = [False] * (config.k - 1)
        fitness = config.weight * large_ones + config.small_bit_value * sum(
            small_ones
        )
        return cls(config, large_ones, small_ones, shared_bits, fitness)

    @property
    def optimum(self) -> float:
        return self.config.weight * self.config.large_block_size + (
            self.config.k - 1
        ) * self.config.small_bit_value * self.config.ell

    @property
    def is_optimal(self) -> bool:
        return (
            self.large_ones == self.config.large_block_size
            and all(value == self.config.ell for value in self.small_ones)
            and not any(self.shared_bits)
        )

    def step(self, subproblem: int, rng: random.Random) -> StepOutcome:
        if not 0 <= subproblem < self.config.k:
            raise ValueError("subproblem index out of range")
        private_size = (
            self.config.large_block_size if subproblem == 0 else self.config.ell
        )
        owned_gates = self.config.owned_gates(subproblem)
        position = rng.randrange(private_size + len(owned_gates))
        if position >= private_size:
            outcome = self._step_gate(owned_gates[position - private_size])
        elif subproblem == 0:
            outcome = self._step_large_private(position)
        else:
            outcome = self._step_small_private(subproblem - 1, position)
        self.fitness += outcome.gain
        return outcome

    def _step_large_private(self, position: int) -> StepOutcome:
        zero_count = self.config.large_block_size - self.large_ones
        if position < zero_count:
            self.large_ones += 1
            return StepOutcome(self.config.weight)
        return StepOutcome(0.0)

    def _step_gate(self, small_index: int) -> StepOutcome:
        small_value = self.small_ones[small_index]
        if not self.shared_bits[small_index]:
            gain = self.config.gate_reward - self.config.small_bit_value * small_value
            if gain > 0:
                self.shared_bits[small_index] = True
                return StepOutcome(
                    gain,
                    grabbed_subproblem=small_index + 1,
                    proposed_gate=small_index + 1,
                )
            return StepOutcome(0.0, proposed_gate=small_index + 1)

        gain = self.config.small_bit_value * small_value - self.config.gate_reward
        if gain > 0:
            self.shared_bits[small_index] = False
            return StepOutcome(
                gain,
                unlocked_subproblem=small_index + 1,
                proposed_gate=small_index + 1,
            )
        return StepOutcome(0.0, proposed_gate=small_index + 1)

    def _step_small_private(self, small_index: int, position: int) -> StepOutcome:
        zero_count = self.config.ell - self.small_ones[small_index]
        selected_zero = position < zero_count
        if not self.shared_bits[small_index]:
            if selected_zero:
                self.small_ones[small_index] += 1
                return StepOutcome(self.config.small_bit_value)
            return StepOutcome(0.0)

        if selected_zero:
            self.small_ones[small_index] += 1
        else:
            self.small_ones[small_index] -= 1
        return StepOutcome(0.0)


@dataclass(frozen=True)
class TracePoint:
    evaluations: int
    normalized_fitness: float
    jain_index: float
    locked_subproblems: int


@dataclass(frozen=True)
class GateEvent:

    evaluations: int
    event: str
    victim: int
    executor: int
    owner_local_evaluation: int
    victim_local_evaluation: int
    om_at_event: int


@dataclass
class RunResult:
    strategy: str
    seed: int
    success: bool
    evaluations: int
    normalized_fitness: float
    jain_index: float
    ever_locked: int
    finally_locked: int
    maximum_starvation: int
    maximum_starvation_batches: int
    maximum_starvation_by_block: tuple[int, ...]
    maximum_starvation_batches_by_block: tuple[int, ...]
    maximum_debt_period_batches: int
    maximum_debt_period_batches_by_block: tuple[int, ...]
    maximum_deficit_by_block: tuple[float, ...]
    resources: tuple[int, ...]
    t_hit: int | None
    tau_grab: tuple[int | None, ...]
    tau_lock: tuple[int | None, ...]
    tau_def: tuple[int | None, ...]
    tau_unlock: tuple[int | None, ...]
    lock_executor: tuple[int | None, ...]
    om_at_lock: tuple[int | None, ...]
    first_gate_proposal_local_index: tuple[int | None, ...]
    first_gate_proposal_evaluations: tuple[int | None, ...]
    first_service_evaluations: tuple[int | None, ...]
    initial_small_ones: tuple[int, ...]
    prefix_service_times: tuple[tuple[int, ...], ...]
    gate_events: tuple[GateEvent, ...]
    trace: list[TracePoint] = field(default_factory=list, repr=False)


@dataclass
class RestartResult:

    strategy: str
    seed: int
    success: bool
    evaluations: int
    restart_interval: int
    epoch_count: int
    successful_epoch_evaluations: int | None
    epoch_results: list[RunResult] = field(default_factory=list, repr=False)


def run_once(
    config: MaskOMConfig,
    strategy: str,
    seed: int,
    max_evaluations: int,
    checkpoints: Sequence[int] = (),
) -> RunResult:

    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if max_evaluations <= 0:
        raise ValueError("max_evaluations must be positive")

    rng = random.Random(seed)
    state = MaskOMState.random(config, rng)
    initial_small_ones = tuple(state.small_ones)
    block_rngs = (
        [_IndependentBlockRng(rng.getrandbits(64)) for _ in range(config.k)]
        if config.independent_block_streams
        else [rng] * config.k
    )
    resources = [0] * config.k
    recent_gain = [0.0] * config.k
    selection_counts = [0] * config.k
    last_service_end = [1] * config.k
    last_service_batch = [-1] * config.k
    maximum_starvation = [0] * config.k
    maximum_starvation_batches = [0] * config.k
    current_debt_period_batches = [0] * config.k
    maximum_debt_period_batches = [0] * config.k
    maximum_deficit = [0.0] * config.k
    trace: list[TracePoint] = []
    checkpoint_iter = iter(sorted(set(checkpoints)))
    next_checkpoint = next(checkpoint_iter, None)
    evaluations = 1
    completed_batches = 0
    tau_grab: list[int | None] = [None] * (config.k - 1)
    tau_lock: list[int | None] = [None] * (config.k - 1)
    tau_def: list[int | None] = [None] * (config.k - 1)
    tau_unlock: list[int | None] = [None] * (config.k - 1)
    lock_executor: list[int | None] = [None] * (config.k - 1)
    om_at_lock: list[int | None] = [None] * (config.k - 1)
    first_gate_proposal_local_index: list[int | None] = [None] * (config.k - 1)
    first_gate_proposal_evaluations: list[int | None] = [None] * (config.k - 1)
    first_service_evaluations: list[int | None] = [None] * config.k
    prefix_service_times: list[list[int]] = [[] for _ in range(config.k)]
    prefix_limit = math.ceil(0.2 * config.ell)
    gate_events: list[GateEvent] = []
    last_gate_closer: list[int | None] = [None] * (config.k - 1)
    t_hit = 1 if state.is_optimal else None

    def record_events() -> None:
        for small_index in range(config.k - 1):
            if state.shared_bits[small_index]:
                if tau_grab[small_index] is None:
                    tau_grab[small_index] = evaluations
                if (
                    tau_lock[small_index] is None
                    and state.small_ones[small_index] <= 5 * config.ell / 8
                ):
                    tau_lock[small_index] = evaluations
                    lock_executor[small_index] = last_gate_closer[small_index]
                    om_at_lock[small_index] = state.small_ones[small_index]
                if (
                    tau_lock[small_index] is not None
                    and evaluations > tau_lock[small_index]
                    and tau_unlock[small_index] is None
                    and state.small_ones[small_index] >= math.ceil(config.weight)
                ):
                    tau_unlock[small_index] = evaluations
            elif (
                tau_def[small_index] is None
                and state.small_ones[small_index] >= math.ceil(config.weight)
            ):
                tau_def[small_index] = evaluations
    def record_due_checkpoints() -> None:
        nonlocal next_checkpoint
        while next_checkpoint is not None and evaluations >= next_checkpoint:
            trace.append(
                TracePoint(
                    evaluations=next_checkpoint,
                    normalized_fitness=state.fitness / state.optimum,
                    jain_index=weighted_jain(resources, config),
                    locked_subproblems=sum(state.shared_bits),
                )
            )
            next_checkpoint = next(checkpoint_iter, None)

    def record_debt_round(selected: int) -> None:
        elapsed_budget = completed_batches * config.batch_size
        for subproblem, share in enumerate(config.target_shares):
            deficit = max(0.0, share * elapsed_budget - resources[subproblem])
            maximum_deficit[subproblem] = max(
                maximum_deficit[subproblem], deficit
            )
            if deficit > 1e-9 and subproblem != selected:
                current_debt_period_batches[subproblem] += 1
                maximum_debt_period_batches[subproblem] = max(
                    maximum_debt_period_batches[subproblem],
                    current_debt_period_batches[subproblem],
                )
            else:
                current_debt_period_batches[subproblem] = 0

    def record_final_deficits() -> None:
        elapsed_budget = sum(resources)
        for subproblem, share in enumerate(config.target_shares):
            deficit = max(0.0, share * elapsed_budget - resources[subproblem])
            maximum_deficit[subproblem] = max(
                maximum_deficit[subproblem], deficit
            )

    def allocate(subproblem: int) -> None:
        nonlocal evaluations, completed_batches, t_hit
        gap = evaluations - last_service_end[subproblem]
        maximum_starvation[subproblem] = max(maximum_starvation[subproblem], gap)
        previous_batch = last_service_batch[subproblem]
        batch_gap = (
            completed_batches
            if previous_batch < 0
            else completed_batches - previous_batch - 1
        )
        maximum_starvation_batches[subproblem] = max(
            maximum_starvation_batches[subproblem], batch_gap
        )
        last_service_batch[subproblem] = completed_batches
        gain = 0.0
        budget = min(config.batch_size, max_evaluations - evaluations)
        for _ in range(budget):
            outcome = state.step(subproblem, block_rngs[subproblem])
            gain += outcome.gain
            evaluations += 1
            resources[subproblem] += 1
            if first_service_evaluations[subproblem] is None:
                first_service_evaluations[subproblem] = evaluations
            if resources[subproblem] <= prefix_limit:
                prefix_service_times[subproblem].append(evaluations)
            if outcome.proposed_gate is not None:
                small_index = outcome.proposed_gate - 1
                if first_gate_proposal_local_index[small_index] is None:
                    first_gate_proposal_local_index[small_index] = resources[
                        subproblem
                    ]
                    first_gate_proposal_evaluations[small_index] = evaluations
            if outcome.grabbed_subproblem is not None:
                small_index = outcome.grabbed_subproblem - 1
                last_gate_closer[small_index] = subproblem
                gate_events.append(
                    GateEvent(
                        evaluations=evaluations,
                        event="close",
                        victim=outcome.grabbed_subproblem,
                        executor=subproblem,
                        owner_local_evaluation=resources[subproblem],
                        victim_local_evaluation=resources[
                            outcome.grabbed_subproblem
                        ],
                        om_at_event=state.small_ones[small_index],
                    )
                )
            if outcome.unlocked_subproblem is not None:
                small_index = outcome.unlocked_subproblem - 1
                gate_events.append(
                    GateEvent(
                        evaluations=evaluations,
                        event="open",
                        victim=outcome.unlocked_subproblem,
                        executor=subproblem,
                        owner_local_evaluation=resources[subproblem],
                        victim_local_evaluation=resources[
                            outcome.unlocked_subproblem
                        ],
                        om_at_event=state.small_ones[small_index],
                    )
                )
            record_events()
            record_due_checkpoints()
            if state.is_optimal:
                t_hit = evaluations
                break
        recent_gain[subproblem] = gain
        last_service_end[subproblem] = evaluations
        selection_counts[subproblem] += 1
        completed_batches += 1

    record_events()
    record_due_checkpoints()
    if strategy not in {"seq", "defense_greedy"}:
        for subproblem in range(config.k):
            if evaluations >= max_evaluations or state.is_optimal:
                break
            record_debt_round(subproblem)
            allocate(subproblem)

    fair_cursor = 0
    greedy_tie_cursor = 0
    sequence_order = _ownership_sequence(config)
    sequence_cursor = 0
    while evaluations < max_evaluations and not state.is_optimal:
        if strategy == "fair":
            selected = fair_cursor
            fair_cursor = (fair_cursor + 1) % config.k
        elif strategy == "greedy":
            selected = max(range(config.k), key=lambda i: (recent_gain[i], -i))
        elif strategy == "greedy_fair_tie":
            best_gain = max(recent_gain)
            selected = greedy_tie_cursor
            for offset in range(config.k):
                candidate = (greedy_tie_cursor + offset) % config.k
                if recent_gain[candidate] == best_gain:
                    selected = candidate
                    break
            greedy_tie_cursor = (selected + 1) % config.k
        elif strategy == "greedy_zero_fair_tie":
            selected = greedy_tie_cursor
            greedy_tie_cursor = (greedy_tie_cursor + 1) % config.k
        elif strategy == "balanced":
            selected = _choose_balanced(
                config, recent_gain, resources, completed_batches
            )
        elif strategy == "minimum_guarantee":
            selected = _choose_minimum_guarantee(
                config, recent_gain, last_service_batch, completed_batches
            )
        elif strategy == "ucb":
            selected = _choose_ucb(
                config, recent_gain, selection_counts, completed_batches
            )
        elif strategy == "seq":
            while (
                sequence_cursor < len(sequence_order)
                and _is_defended(state, sequence_order[sequence_cursor])
            ):
                sequence_cursor += 1
            if sequence_cursor < len(sequence_order):
                selected = sequence_order[sequence_cursor]
            else:
                selected = _choose_balanced(
                    config, recent_gain, resources, completed_batches
                )
        else:
            selected = _choose_defense_greedy(
                config, state, recent_gain, resources, completed_batches
            )
        record_debt_round(selected)
        allocate(selected)

    for subproblem in range(config.k):
        tail_gap = evaluations - last_service_end[subproblem]
        maximum_starvation[subproblem] = max(
            maximum_starvation[subproblem], tail_gap
        )
        previous_batch = last_service_batch[subproblem]
        tail_batch_gap = (
            completed_batches
            if previous_batch < 0
            else completed_batches - previous_batch - 1
        )
        maximum_starvation_batches[subproblem] = max(
            maximum_starvation_batches[subproblem], tail_batch_gap
        )
    record_final_deficits()
    record_due_checkpoints()
    while next_checkpoint is not None:
        trace.append(
            TracePoint(
                evaluations=next_checkpoint,
                normalized_fitness=state.fitness / state.optimum,
                jain_index=weighted_jain(resources, config),
                locked_subproblems=sum(state.shared_bits),
            )
        )
        next_checkpoint = next(checkpoint_iter, None)

    return RunResult(
        strategy=strategy,
        seed=seed,
        success=state.is_optimal,
        evaluations=evaluations,
        normalized_fitness=state.fitness / state.optimum,
        jain_index=weighted_jain(resources, config),
        ever_locked=sum(value is not None for value in tau_lock),
        finally_locked=sum(state.shared_bits),
        maximum_starvation=max(maximum_starvation),
        maximum_starvation_batches=max(maximum_starvation_batches),
        maximum_starvation_by_block=tuple(maximum_starvation),
        maximum_starvation_batches_by_block=tuple(maximum_starvation_batches),
        maximum_debt_period_batches=max(maximum_debt_period_batches),
        maximum_debt_period_batches_by_block=tuple(maximum_debt_period_batches),
        maximum_deficit_by_block=tuple(maximum_deficit),
        resources=tuple(resources),
        t_hit=t_hit,
        tau_grab=tuple(tau_grab),
        tau_lock=tuple(tau_lock),
        tau_def=tuple(tau_def),
        tau_unlock=tuple(tau_unlock),
        lock_executor=tuple(lock_executor),
        om_at_lock=tuple(om_at_lock),
        first_gate_proposal_local_index=tuple(first_gate_proposal_local_index),
        first_gate_proposal_evaluations=tuple(first_gate_proposal_evaluations),
        first_service_evaluations=tuple(first_service_evaluations),
        initial_small_ones=initial_small_ones,
        prefix_service_times=tuple(
            tuple(values) for values in prefix_service_times
        ),
        gate_events=tuple(gate_events),
        trace=trace,
    )


def run_with_restarts(
    config: MaskOMConfig,
    strategy: str,
    seed: int,
    restart_interval: int,
    max_evaluations: int,
) -> RestartResult:

    if restart_interval <= 0:
        raise ValueError("restart_interval must be positive")
    if max_evaluations <= 0:
        raise ValueError("max_evaluations must be positive")

    seed_rng = random.Random(seed)
    epochs: list[RunResult] = []
    consumed = 0
    while consumed < max_evaluations:
        epoch_budget = min(restart_interval, max_evaluations - consumed)
        epoch_seed = seed if not epochs else seed_rng.getrandbits(64)
        result = run_once(
            config,
            strategy,
            seed=epoch_seed,
            max_evaluations=epoch_budget,
        )
        epochs.append(result)
        consumed += result.evaluations
        if result.success:
            break

    successful_epoch_evaluations = epochs[-1].t_hit if epochs[-1].success else None
    return RestartResult(
        strategy=strategy,
        seed=seed,
        success=epochs[-1].success,
        evaluations=consumed,
        restart_interval=restart_interval,
        epoch_count=len(epochs),
        successful_epoch_evaluations=successful_epoch_evaluations,
        epoch_results=epochs,
    )


def weighted_jain(resources: Sequence[float], config: MaskOMConfig) -> float:

    if len(resources) != config.k:
        raise ValueError("resources must contain one value per subproblem")
    demands = [
        size * math.log(max(2, size)) for size in config.subproblem_sizes
    ]
    normalized = [resource / demand for resource, demand in zip(resources, demands)]
    denominator = config.k * sum(value * value for value in normalized)
    if denominator == 0:
        return 1.0
    return sum(normalized) ** 2 / denominator


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else math.nan


def _choose_balanced(
    config: MaskOMConfig,
    recent_gain: Sequence[float],
    resources: Sequence[int],
    completed_batches: int,
) -> int:
    elapsed_budget = completed_batches * config.batch_size
    deficits = [
        max(0.0, share * elapsed_budget - resource)
        for share, resource in zip(config.target_shares, resources)
    ]
    scores = [
        gain + config.effective_lambda * deficit
        for gain, deficit in zip(recent_gain, deficits)
    ]
    return max(
        range(config.k), key=lambda i: (scores[i], deficits[i], -i)
    )


def _choose_minimum_guarantee(
    config: MaskOMConfig,
    recent_gain: Sequence[float],
    last_service_batch: Sequence[int],
    completed_batches: int,
) -> int:

    windows = [math.ceil(1 / share) for share in config.target_shares]
    lateness = [
        completed_batches - last_batch - window
        for last_batch, window in zip(last_service_batch, windows)
    ]
    overdue = [index for index, value in enumerate(lateness) if value >= 0]
    if overdue:
        return max(overdue, key=lambda i: (lateness[i], recent_gain[i], -i))
    return max(range(config.k), key=lambda i: (recent_gain[i], -i))


def _choose_ucb(
    config: MaskOMConfig,
    recent_gain: Sequence[float],
    selection_counts: Sequence[int],
    completed_batches: int,
) -> int:

    log_time = math.log(max(2, completed_batches))
    scores = [
        gain
        + config.effective_ucb_coefficient
        * math.sqrt(log_time / max(1, count))
        for gain, count in zip(recent_gain, selection_counts)
    ]
    return max(range(config.k), key=lambda i: (scores[i], -i))


def _ownership_sequence(config: MaskOMConfig) -> tuple[int, ...]:

    outgoing: list[list[int]] = [[] for _ in range(config.k)]
    indegree = [0] * config.k
    for victim, owner in enumerate(config.owners, start=1):
        outgoing[victim].append(owner)
        indegree[owner] += 1

    ready = [index for index, degree in enumerate(indegree) if degree == 0]
    order: list[int] = []
    while ready:
        node = min(ready)
        ready.remove(node)
        order.append(node)
        for owner in outgoing[node]:
            indegree[owner] -= 1
            if indegree[owner] == 0:
                ready.append(owner)

    order.extend(index for index in range(config.k) if index not in order)
    return tuple(index for index in order if index != 0)


def _is_defended(state: MaskOMState, subproblem: int) -> bool:
    if subproblem == 0:
        return True
    small_index = subproblem - 1
    return (
        not state.shared_bits[small_index]
        and state.small_ones[small_index] >= math.ceil(state.config.weight)
    )


def _choose_defense_greedy(
    config: MaskOMConfig,
    state: MaskOMState,
    recent_gain: Sequence[float],
    resources: Sequence[int],
    completed_batches: int,
) -> int:

    threshold = math.ceil(config.weight)
    ready_to_open = [
        small_index
        for small_index, closed in enumerate(state.shared_bits)
        if closed and state.small_ones[small_index] >= threshold
    ]
    if ready_to_open:
        victim = max(ready_to_open, key=lambda i: (state.small_ones[i], -i))
        return config.owners[victim]

    undefended = [
        subproblem
        for subproblem in range(1, config.k)
        if not _is_defended(state, subproblem)
    ]
    if undefended:
        return max(
            undefended,
            key=lambda i: (state.small_ones[i - 1], -i),
        )
    return _choose_balanced(config, recent_gain, resources, completed_batches)


def _binomial_half(size: int, rng: random.Random) -> int:
    return sum(rng.getrandbits(1) for _ in range(size))


class _IndependentBlockRng(random.Random):

    def randrange(self, stop: int) -> int:  # type: ignore[override]
        if stop <= 0:
            raise ValueError("empty range for randrange()")
        return min(stop - 1, int(self.random() * stop))
