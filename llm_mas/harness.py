from __future__ import annotations

import copy
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline import compact_json, render_context
from evaluation import evaluate_bundle, save_evaluation, sha256_file, write_json
from workflow import (
    ROLE_ORDER,
    replace_role_chain,
    structural_signature,
    validate_bundle,
)
from client import DEFAULT_MODEL, LLMClient
from metrics import answer_metrics
from evolution import build_failure_samples, chain_fingerprint
from typing import Callable
from operator_client import DEEPSEEK_MODEL
import hashlib
from evolution import generate_candidate


PROBE_GENERATIONS = 5

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)

def make_smoke_check(
    *,
    run_dir: Path,
    relative_dir: Path,
    base_bundle: dict[str, Any],
    role: str,
    smoke_examples: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
) -> Callable[[list[dict[str, Any]], int], dict[str, Any]]:
    def check(chain: list[dict[str, Any]], attempt: int) -> dict[str, Any]:
        bundle = replace_role_chain(base_bundle, role, chain)
        records, summary = evaluate_bundle(
            bundle,
            smoke_examples,
            llm,
            workers=min(workers, 3),
            label=f"smoke:{relative_dir}:attempt={attempt}",
        )
        target = run_dir / relative_dir / f"smoke_attempt_{attempt}"
        save_evaluation(target, records, summary)
        passed = (
            summary["n"] == len(smoke_examples)
            and summary["error_count"] == 0
            and summary["timeout_count"] == 0
            and summary["resource_guard_count"] == 0
        )
        error_counts: dict[str, int] = {}
        for record in records:
            error = record.get("error")
            if error:
                message = " ".join(str(error).split())[:500]
                error_counts[message] = error_counts.get(message, 0) + 1
        return {
            "passed": passed,
            "n": summary["n"],
            "answer_f1": summary["answer_f1"],
            "error_count": summary["error_count"],
            "timeout_count": summary["timeout_count"],
            "resource_guard_count": summary["resource_guard_count"],
            "error_signatures": [
                {"error": error, "count": count}
                for error, count in sorted(error_counts.items())
            ],
            "artifact": str(target.relative_to(run_dir)),
        }

    return check

def save_generation(directory: Path, generation: Any) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "generation_record.json", generation.to_dict())
    if generation.chain is not None:
        write_json(directory / "candidate_chain.json", generation.chain)

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")

def aggregate_usage(usage_path: Path) -> dict[str, Any]:
    records = []
    if usage_path.exists():
        with usage_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
    return {
        "real_calls": len(records),
        "prompt_tokens": sum(int(item.get("prompt_tokens", 0)) for item in records),
        "completion_tokens": sum(int(item.get("completion_tokens", 0)) for item in records),
        "first_timestamp": min((item["timestamp"] for item in records), default=None),
        "last_timestamp": max((item["timestamp"] for item in records), default=None),
    }

def evaluate_with_timeout_policy(
    *,
    bundle: dict[str, Any],
    examples: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
    label: str,
    directory: Path,
    progress_path: Path,
    fallback_log: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:

    records, summary = evaluate_bundle(
        bundle, examples, llm, workers, label, progress_path
    )
    save_evaluation(directory / "attempt_01", records, summary)
    chosen_attempt = 1
    storm = summary["timeout_count"] / len(examples) > 0.05
    fallback: dict[str, Any] = {
        "timeout_storm_detected": storm,
        "threshold": ">5%",
        "chosen_attempt": chosen_attempt,
    }
    if storm:
        event = {
            "timestamp_utc": utc_now(),
            "component": "timeout_storm",
            "label": label,
            "attempt_01_timeout_count": summary["timeout_count"],
            "action": "rerun with one worker",
        }
        append_jsonl(fallback_log, event)
        retry_records, retry_summary = evaluate_bundle(
            bundle, examples, llm, 1, f"{label}:exclusive-rerun", progress_path
        )
        save_evaluation(directory / "attempt_02_exclusive", retry_records, retry_summary)
        records, summary = retry_records, retry_summary
        chosen_attempt = 2
        fallback.update(
            {
                "chosen_attempt": 2,
                "attempt_02_timeout_count": retry_summary["timeout_count"],
                "timeout_reproduced": retry_summary["timeout_count"] / len(examples) > 0.05,
            }
        )
    save_evaluation(directory, records, summary)
    write_json(directory / "evaluation_policy.json", fallback)
    return records, summary, fallback

def _save_candidate_generation(
    *,
    run_dir: Path,
    relative: Path,
    role: str,
    operator: str,
    recipe_index: int,
    state: dict[str, Any],
    failures: list[dict[str, Any]],
    smoke_examples: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
    operator_llm: Any | None = None,
    execution_llm: Any | None = None,
    strict: bool = False,
    forbidden_fingerprints: set[str] | None = None,
    forbidden_structures: set[str] | None = None,
) -> Any:
    strict_cell = f"{role}:{operator}"
    effective_strict = strict or strict_cell in state.get(
        "strict_operator_cells",
        [],
    )
    smoke = make_smoke_check(
        run_dir=run_dir,
        relative_dir=relative,
        base_bundle=state["active_bundle"],
        role=role,
        smoke_examples=smoke_examples,
        llm=execution_llm or llm,
        workers=workers,
    )
    generation = generate_candidate(
        operator_llm or llm,
        role,
        operator,
        state["active_bundle"]["roles"][role]["chain"],
        [
            item["chain"]
            for item in state["archives"][role][
                -int(state.get("archive_limit", 8)) :
            ]
        ],
        failures,
        recipe_index,
        smoke,
        strict=effective_strict,
        degraded_prompt_only=(
            operator == "direct_mutation" and role in state["prompt_only_roles"]
        ),
        forbidden_fingerprints=forbidden_fingerprints,
        forbidden_structures=forbidden_structures,
        require_template_dataflow=bool(
            state.get("require_template_dataflow", False)
        ),
    )
    save_generation(run_dir / relative, generation)
    return generation

def canonical_hash(value: object) -> str:
    blob = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()

def fair_argmax(
    scores: dict[str, float],
    allowed_roles: list[str],
    cursor: int,
) -> tuple[str, int]:

    if not allowed_roles:
        raise ValueError("allowed_roles must not be empty")
    unknown = set(allowed_roles) - set(ROLE_ORDER)
    if unknown:
        raise ValueError(f"unknown roles: {sorted(unknown)}")
    best = max(float(scores[role]) for role in allowed_roles)
    tied = {
        role
        for role in allowed_roles
        if math.isclose(float(scores[role]), best, rel_tol=0.0, abs_tol=1e-15)
    }
    for offset in range(len(ROLE_ORDER)):
        index = (cursor + offset) % len(ROLE_ORDER)
        role = ROLE_ORDER[index]
        if role in tied:
            return role, (index + 1) % len(ROLE_ORDER)
    raise AssertionError("unreachable fair_argmax state")

def greedy_choice(delta_hat: dict[str, float], cursor: int) -> tuple[str, int]:
    return fair_argmax(delta_hat, list(ROLE_ORDER), cursor)

def paired_comparison(
    left_records: list[dict[str, Any]],
    right_records: list[dict[str, Any]],
    left_name: str,
    right_name: str,
) -> dict[str, Any]:
    left = {str(item["question_id"]): item for item in left_records}
    right = {str(item["question_id"]): item for item in right_records}
    if set(left) != set(right):
        raise ValueError("paired comparison requires identical question ids")
    differences = {
        question_id: float(left[question_id]["answer_metrics"]["f1"])
        - float(right[question_id]["answer_metrics"]["f1"])
        for question_id in sorted(left)
    }
    positive = sum(value > 1e-15 for value in differences.values())
    negative = sum(value < -1e-15 for value in differences.values())
    ties = len(differences) - positive - negative
    mean_difference = statistics.fmean(differences.values()) if differences else 0.0
    return {
        "left": left_name,
        "right": right_name,
        "n_pairs": len(differences),
        "positive": positive,
        "negative": negative,
        "ties_removed": ties,
        "exact_two_sided_sign_p": exact_two_sided_sign_p(positive, negative),
        "mean_f1_difference": mean_difference,
        "direction": "positive" if mean_difference > 1e-15 else (
            "negative" if mean_difference < -1e-15 else "tie"
        ),
        "per_question_f1_difference": differences,
    }

def exact_two_sided_sign_p(positive: int, negative: int) -> float:
    if positive < 0 or negative < 0:
        raise ValueError("sign counts must be non-negative")
    n = positive + negative
    if n == 0:
        return 1.0
    lower = min(positive, negative)
    tail = sum(math.comb(n, k) for k in range(lower + 1)) / (2**n)
    return min(1.0, 2.0 * tail)

def usage_models(path: Path) -> dict[str, Any]:
    items = []
    if path.exists():
        items = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return {
        "real_call_records": len(items),
        "models": sorted({str(item.get("model")) for item in items}),
        "base_urls": sorted({str(item.get("base_url")) for item in items}),
    }

def validate_gate(gate_dir: Path) -> dict[str, Any]:
    status = load_json(gate_dir / "RUN_STATUS.json")
    summary = load_json(gate_dir / "summary.json")
    config = load_json(gate_dir / "config.json")
    checks = {
        "gate_status": status["status"],
        "gate_passed": summary["gate_passed"] is True,
        "c1_passed": summary["qualification"]["passed"] is True,
        "c2_pytest_passed": summary["pytest"]["passed"] is True,
        "c2_regression_passed": summary["regression"]["passed"] is True,
        "exact_operator_model_available": summary["model_check"][
            "exact_model_id_present"
        ]
        is True,
        "operator_model": config["operator_model"],
        "operator_base_url": config["operator_base_url"],
        "execution_model": config["execution_model"],
        "api_keys_persisted": config["api_keys_persisted"],
        "balance_queried": config["balance_queried"],
        "gate_summary_sha256": sha256_file(gate_dir / "summary.json"),
    }
    checks["passed"] = (
        checks["gate_status"] == "gate_passed"
        and checks["gate_passed"]
        and checks["c1_passed"]
        and checks["c2_pytest_passed"]
        and checks["c2_regression_passed"]
        and checks["exact_operator_model_available"]
        and checks["operator_model"] == DEEPSEEK_MODEL
        and checks["execution_model"] == DEFAULT_MODEL
        and checks["api_keys_persisted"] is False
        and checks["balance_queried"] is False
    )
    if not checks["passed"]:
        raise RuntimeError(f"gate validation failed: {checks}")
    return checks
MINIMAL_WORKFLOW = Path("roles/minimal/minimal_workflows.json")
STRONG_WORKFLOW = Path("roles/bare/gate1_bare_executable_workflows.json")
DEV_POOL = Path("data/splits/devpool_seed0_100.json")
SPLIT_MANIFEST = Path("data/splits/split_manifest.json")
HELDOUT_DATA = Path("data/splits/heldout_500.json")


def rotating_window(
    pool: list[dict[str, Any]],
    generation: int,
    window_count: int,
) -> tuple[int, list[dict[str, Any]]]:
    if window_count <= 0 or len(pool) < window_count * 20:
        raise ValueError("rotating window configuration exceeds the dev pool")
    index = (generation - 1) % window_count
    return index, pool[index * 20 : (index + 1) * 20]


def ids_hash(examples: list[dict[str, Any]]) -> str:
    return canonical_hash(sorted(str(item["_id"]) for item in examples))


def run_gold_evidence_diagnostic(
    run_dir: Path,
    pool: list[dict[str, Any]],
    llm: LLMClient,
    seed: int = 0,
) -> dict[str, Any]:

    path = run_dir / "shared" / "gold_evidence_downstream_diagnostic.json"
    if path.exists():
        return load_json(path)
    records = []
    for example in pool[:20]:
        gold_titles = {str(item[0]) for item in example.get("supporting_facts", [])}
        gold_indices = [
            index
            for index, paragraph in enumerate(example["context"])
            if str(paragraph[0]) in gold_titles
        ]
        evidence = render_context(example["context"], gold_indices)
        reasoner_raw = llm.chat(
            [
                {
                    "role": "user",
                    "content": (
                        f"Answer {example['question']} briefly using {evidence}."
                    ),
                }
            ],
            tag=f"diagnostic:gold-evidence:reasoner:id={example['_id']}",
            max_tokens=96,
        ).strip().strip('"').strip()
        synthesis_input = compact_json(
            {"verdict": "pass", "final_answer": str(example["answer"])}
        )
        synthesizer_raw = llm.chat(
            [
                {
                    "role": "user",
                    "content": (
                        f"Return the shortest answer to {example['question']} "
                        f"from {synthesis_input}."
                    ),
                }
            ],
            tag=f"diagnostic:gold-answer:synthesizer:id={example['_id']}",
            max_tokens=48,
        ).strip().strip('"').strip()
        records.append(
            {
                "question_id": str(example["_id"]),
                "gold_evidence_indices": gold_indices,
                "reasoner_prediction": reasoner_raw,
                "reasoner_metrics": answer_metrics(reasoner_raw, str(example["answer"])),
                "verifier_passthrough_cannot_correct": answer_metrics(
                    reasoner_raw, str(example["answer"])
                )["em"]
                < 1.0,
                "synthesizer_gold_answer_prediction": synthesizer_raw,
                "synthesizer_metrics": answer_metrics(
                    synthesizer_raw, str(example["answer"])
                ),
            }
        )
    result = {
        "n": len(records),
        "data": f"dev-pool seed{seed} window 1 only",
        "used_for_evolution_or_selection": False,
        "reasoner_gold_evidence_f1": statistics.fmean(
            float(item["reasoner_metrics"]["f1"]) for item in records
        ),
        "reasoner_gold_evidence_em": statistics.fmean(
            float(item["reasoner_metrics"]["em"]) for item in records
        ),
        "verifier_passthrough_missed_correction_count": sum(
            bool(item["verifier_passthrough_cannot_correct"]) for item in records
        ),
        "synthesizer_gold_answer_preservation_f1": statistics.fmean(
            float(item["synthesizer_metrics"]["f1"]) for item in records
        ),
        "records": records,
    }
    write_json(path, result)
    return result


def validate_sources(dev_pool: Path = DEV_POOL) -> dict[str, Any]:
    manifest = load_json(SPLIT_MANIFEST)
    minimal = load_json(MINIMAL_WORKFLOW)
    strong = load_json(STRONG_WORKFLOW)
    validate_bundle(minimal)
    validate_bundle(strong)
    node_counts = {
        role: len(minimal["roles"][role]["chain"]) for role in ROLE_ORDER
    }
    call_nodes = {
        role: sum(
            node["type"] == "prompt"
            or (
                node["type"] == "tool"
                and node["key"].get("primitive") == "single_call"
            )
            for node in minimal["roles"][role]["chain"]
        )
        for role in ROLE_ORDER
    }
    registered_primitives = [
        node["key"].get("primitive")
        for role in ROLE_ORDER
        for node in minimal["roles"][role]["chain"]
        if node["type"] in {"code", "tool"}
    ]
    checks = {
        "manifest_pairwise_overlap_count": manifest["pairwise_overlap_count"],
        "dev_pool_name": dev_pool.name,
        "dev_pool_count": manifest["splits"][dev_pool.name]["count"],
        "dev_pool_file_sha256": sha256_file(dev_pool),
        "minimal_workflow_sha256": sha256_file(MINIMAL_WORKFLOW),
        "strong_workflow_sha256": sha256_file(STRONG_WORKFLOW),
        "minimal_node_counts": node_counts,
        "minimal_call_nodes": call_nodes,
        "planner_verifier_zero_calls": call_nodes["planner"] == call_nodes["verifier"] == 0,
        "selector_reasoner_synth_one_call": all(
            call_nodes[role] == 1 for role in ("selector", "reasoner", "synthesizer")
        ),
        "knowledge_guided_operator_absent": all(
            primitive not in {"knowledge_guided", "knowledge_mutation"}
            for primitive in registered_primitives
        ),
    }
    checks["passed"] = (
        checks["manifest_pairwise_overlap_count"] == 0
        and checks["dev_pool_count"] == 100
        and all(value == 1 for value in node_counts.values())
        and checks["planner_verifier_zero_calls"]
        and checks["selector_reasoner_synth_one_call"]
        and checks["knowledge_guided_operator_absent"]
    )
    if not checks["passed"]:
        raise RuntimeError(f"source validation failed: {checks}")
    return checks


def initial_state(bundle: dict[str, Any]) -> dict[str, Any]:
    archives = {
        role: [
            {
                "archive_id": f"{role}_minimal_stub",
                "source": "minimal_from_scratch",
                "generation": 0,
                "dev_f1": None,
                "chain": copy.deepcopy(bundle["roles"][role]["chain"]),
                "fingerprint": chain_fingerprint(bundle["roles"][role]["chain"]),
                "structural_signature": structural_signature(
                    bundle["roles"][role]["chain"]
                ),
            }
        ]
        for role in ROLE_ORDER
    }
    return {
        "schema_version": 2,
        "seed": 0,
        "arm": "shared_probe",
        "last_completed_generation": 0,
        "active_bundle": copy.deepcopy(bundle),
        "current_records": [],
        "current_f1": None,
        "current_window_index": None,
        "archives": archives,
        "service_counts": {role: 0 for role in ROLE_ORDER},
        "delta_hat": {role: 0.0 for role in ROLE_ORDER},
        "delta_history": {role: [] for role in ROLE_ORDER},
        "candidate_stats": {
            role: {
                "candidate_count": 0,
                "strict_improvement_candidate_count": 0,
            }
            for role in ROLE_ORDER
        },
        "acceptance_log": [],
        "selection_history": [],
        "tie_cursor": 0,
        "probe_max_gain": 0.0,
        "prompt_only_roles": [],
        "zero_legal_candidate_streak": {role: 0 for role in ROLE_ORDER},
        "diversity_reroll_count": 0,
        "diversity_drop_crossover_count": 0,
        "timeout_storm_count": 0,
        "amendments": [],
        "require_template_dataflow": False,
    }


def evaluation_manifest_event(
    run_dir: Path,
    *,
    bundle_path: Path,
    predictions_path: Path,
    window_index: int,
    label: str,
) -> None:
    append_jsonl(
        run_dir / "dev_evaluation_manifest.jsonl",
        {
            "bundle": str(bundle_path.relative_to(run_dir)),
            "predictions": str(predictions_path.relative_to(run_dir)),
            "window_index": window_index,
            "label": label,
        },
    )


def evaluate_current(
    *,
    run_dir: Path,
    bundle: dict[str, Any],
    bundle_path: Path,
    examples: list[dict[str, Any]],
    window_index: int,
    llm: LLMClient,
    workers: int,
    label: str,
    directory: Path,
    progress_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    write_json(bundle_path, bundle)
    records, summary, _ = evaluate_with_timeout_policy(
        bundle=bundle,
        examples=examples,
        llm=llm,
        workers=workers,
        label=label,
        directory=directory,
        progress_path=progress_path,
        fallback_log=run_dir / "fallback_events.jsonl",
    )
    evaluation_manifest_event(
        run_dir,
        bundle_path=bundle_path,
        predictions_path=directory / "predictions.json",
        window_index=window_index,
        label=label,
    )
    return records, summary


def choose_candidate_with_parsimonious_ties(
    *,
    evaluable: list[dict[str, Any]],
    baseline_f1: float,
    active_complexity: dict[str, int],
    parsimonious_ties: bool,
) -> tuple[dict[str, Any] | None, bool, dict[str, Any]]:
    best = (
        max(
            evaluable,
            key=lambda item: (
                float(item["current_window_f1"]),
                -int(item["slot"]),
            ),
        )
        if evaluable
        else None
    )
    tie_resolution: dict[str, Any] = {
        "enabled": parsimonious_ties,
        "triggered": False,
        "lexicographic_order": [
            "fewer_llm_nodes",
            "fewer_total_nodes",
            "incumbent",
        ],
        "incumbent_complexity": active_complexity,
        "best_candidate_complexity": None,
        "decision": None,
    }
    if (
        parsimonious_ties
        and best is not None
        and math.isclose(
            float(best["current_window_f1"]),
            baseline_f1,
            rel_tol=0.0,
            abs_tol=1e-15,
        )
    ):
        tied = [
            item
            for item in evaluable
            if math.isclose(
                float(item["current_window_f1"]),
                baseline_f1,
                rel_tol=0.0,
                abs_tol=1e-15,
            )
        ]
        best = min(
            tied,
            key=lambda item: (
                int(item["llm_node_count"]),
                int(item["total_node_count"]),
                int(item["slot"]),
            ),
        )
        candidate_complexity = {
            "llm_node_count": int(best["llm_node_count"]),
            "total_node_count": int(best["total_node_count"]),
        }
        tie_resolution.update(
            {
                "triggered": True,
                "best_candidate_complexity": candidate_complexity,
                "decision": (
                    "candidate"
                    if (
                        candidate_complexity["llm_node_count"],
                        candidate_complexity["total_node_count"],
                    )
                    < (
                        active_complexity["llm_node_count"],
                        active_complexity["total_node_count"],
                    )
                    else "incumbent"
                ),
            }
        )
    accepted = (
        best is not None
        and (
            float(best["current_window_f1"]) > baseline_f1 + 1e-15
            or (
                math.isclose(
                    float(best["current_window_f1"]),
                    baseline_f1,
                    rel_tol=0.0,
                    abs_tol=1e-15,
                )
                and (
                    not parsimonious_ties
                    or tie_resolution["decision"] == "candidate"
                )
            )
        )
    )
    return best, accepted, tie_resolution


def passes_anchor_confirmation(
    *,
    current_window_eligible: bool,
    parent_anchor_f1: float,
    candidate_anchor_f1: float,
    epsilon: float,
) -> bool:
    return (
        current_window_eligible
        and candidate_anchor_f1 >= parent_anchor_f1 - epsilon - 1e-15
    )


def run_generation(
    *,
    scope: str,
    generation: int,
    role_decision: dict[str, Any],
    state: dict[str, Any],
    state_path: Path,
    run_dir: Path,
    pool: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
    progress_path: Path,
    operator_llm: Any | None = None,
    experiment_tag: str = "run",
    parsimonious_ties: bool = False,
    rotation_window_count: int = 5,
    anchor_window_index: int | None = None,
    anchor_epsilon: float | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    role = role_decision["selected_role"]
    current_window_index, current_examples = rotating_window(
        pool,
        generation,
        rotation_window_count,
    )
    if (anchor_window_index is None) != (anchor_epsilon is None):
        raise ValueError(
            "anchor_window_index and anchor_epsilon must be configured together"
        )
    if anchor_window_index is not None:
        if not 0 <= anchor_window_index < len(pool) // 20:
            raise ValueError("anchor_window_index is outside the dev pool")
        if anchor_window_index < rotation_window_count:
            raise ValueError("anchor window must be outside the rotating windows")
        if float(anchor_epsilon) < 0:
            raise ValueError("anchor_epsilon must be non-negative")
    previous_window_index = int(state["current_window_index"])
    root_relative = (
        Path("shared") / "generations"
        if scope == "shared_probe"
        else Path("arms") / scope / "generations"
    ) / f"generation_{generation:02d}_{role}"
    root = run_dir / root_relative
    root.mkdir(parents=True, exist_ok=True)
    role_decision = copy.deepcopy(role_decision)
    write_json(root / "role_decision.json", role_decision)

    failures = build_failure_samples(
        role,
        state["current_records"],
        maximum=int(state.get("failure_sample_maximum", 3)),
    )
    write_json(
        root / "failure_samples.json",
        {
            "source_window_index_zero_based": previous_window_index,
            "target_window_index_zero_based": current_window_index,
            "source_and_target_are_different": previous_window_index != current_window_index,
            "samples": failures,
        },
    )

    baseline_bundle = copy.deepcopy(state["active_bundle"])
    baseline_bundle_path = root / "baseline_current_window" / "evaluated_bundle.json"
    baseline_directory = root / "baseline_current_window" / "evaluation"
    baseline_records, baseline_summary = evaluate_current(
        run_dir=run_dir,
        bundle=baseline_bundle,
        bundle_path=baseline_bundle_path,
        examples=current_examples,
        window_index=current_window_index,
        llm=llm,
        workers=workers,
        label=(
            f"{experiment_tag}:seed={seed}:scope={scope}:generation={generation}:"
            f"window={current_window_index + 1}:parent"
        ),
        directory=baseline_directory,
        progress_path=progress_path,
    )
    baseline_f1 = float(baseline_summary["answer_f1"])

    candidate_specs = [
        (1, "direct_mutation", 1, "ordinary_direct_1"),
        (2, "direct_mutation", 2, "ordinary_direct_2"),
        (3, "crossover", 3, "archive_crossover"),
    ]
    generated: list[dict[str, Any]] = []
    for slot, operator, recipe, name in candidate_specs:
        relative = root_relative / f"candidate_{slot:02d}_{name}"
        result = _save_candidate_generation(
            run_dir=run_dir,
            relative=relative,
            role=role,
            operator=operator,
            recipe_index=recipe,
            state=state,
            failures=failures,
            smoke_examples=current_examples[:3],
            llm=llm,
            workers=workers,
            operator_llm=operator_llm or llm,
            execution_llm=llm,
        )
        generated.append(
            {
                "slot": slot,
                "operator": operator,
                "name": name,
                "relative": relative,
                "generation": result,
                "dropped_by_diversity_fallback": False,
            }
        )

    archive_fingerprints = {
        chain_fingerprint(item["chain"]) for item in state["archives"][role]
    }
    all_archive_duplicates = all(
        item["generation"].valid
        and item["generation"].chain is not None
        and chain_fingerprint(item["generation"].chain) in archive_fingerprints
        for item in generated
    )
    diversity = {
        "all_three_candidates_duplicate_archive": all_archive_duplicates,
        "strict_crossover_reroll": False,
        "crossover_dropped": False,
    }
    if all_archive_duplicates:
        state["diversity_reroll_count"] += 1
        diversity["strict_crossover_reroll"] = True
        relative = root_relative / "candidate_03_archive_crossover_strict_reroll"
        rerolled = _save_candidate_generation(
            run_dir=run_dir,
            relative=relative,
            role=role,
            operator="crossover",
            recipe_index=3,
            state=state,
            failures=failures,
            smoke_examples=current_examples[:3],
            llm=llm,
            workers=workers,
            operator_llm=operator_llm or llm,
            execution_llm=llm,
            strict=True,
            forbidden_fingerprints=archive_fingerprints,
            forbidden_structures={
                structural_signature(item["chain"])
                for item in state["archives"][role]
            },
        )
        generated[2].update({"relative": relative, "generation": rerolled})
        still_duplicate = (
            not rerolled.valid
            or rerolled.chain is None
            or chain_fingerprint(rerolled.chain) in archive_fingerprints
        )
        diversity["strict_reroll_valid_novel"] = not still_duplicate
        if still_duplicate:
            generated[2]["dropped_by_diversity_fallback"] = True
            diversity["crossover_dropped"] = True
            state["diversity_drop_crossover_count"] += 1
        append_jsonl(
            run_dir / "fallback_events.jsonl",
            {
                "timestamp_utc": utc_now(),
                "component": "crossover_diversity",
                "scope": scope,
                "generation": generation,
                "role": role,
                **diversity,
            },
        )
    write_json(root / "diversity_policy.json", diversity)

    active_fingerprint = chain_fingerprint(
        state["active_bundle"]["roles"][role]["chain"]
    )
    active_chain = state["active_bundle"]["roles"][role]["chain"]
    active_complexity = {
        "llm_node_count": sum(
            node["type"] == "prompt"
            or (
                node["type"] == "tool"
                and node.get("key", {}).get("primitive") == "single_call"
            )
            for node in active_chain
        ),
        "total_node_count": len(active_chain),
    }
    outcomes: dict[str, dict[str, Any]] = {
        active_fingerprint: {
            "records": baseline_records,
            "summary": baseline_summary,
            "artifact": str(baseline_directory.relative_to(run_dir)),
        }
    }
    candidates: list[dict[str, Any]] = []
    for item in generated:
        result = item["generation"]
        public: dict[str, Any] = {
            "slot": item["slot"],
            "operator": item["operator"],
            "name": item["name"],
            "artifact": str(item["relative"]),
            "valid_and_executable": bool(result.valid),
            "generation_attempts": len(result.attempts),
            "prompt_only": bool(result.degraded_prompt_only),
            "knowledge_guided": False,
            "dropped_by_diversity_fallback": item["dropped_by_diversity_fallback"],
            "chain_fingerprint": None,
            "current_window_f1": None,
            "gain_vs_current_window_parent": None,
            "evaluation_source": None,
            "deduplicated": False,
            "llm_node_count": None,
            "total_node_count": None,
        }
        if (
            not result.valid
            or result.chain is None
            or item["dropped_by_diversity_fallback"]
        ):
            candidates.append(public)
            continue
        fingerprint = chain_fingerprint(result.chain)
        public["chain_fingerprint"] = fingerprint
        public["llm_node_count"] = sum(
            node["type"] == "prompt"
            or (
                node["type"] == "tool"
                and node.get("key", {}).get("primitive") == "single_call"
            )
            for node in result.chain
        )
        public["total_node_count"] = len(result.chain)
        if fingerprint in outcomes:
            outcome = outcomes[fingerprint]
            public["deduplicated"] = True
        else:
            bundle = replace_role_chain(state["active_bundle"], role, result.chain)
            bundle["version"] = (
                f"{experiment_tag}-seed{seed}-{scope}-generation-{generation}-candidate-{item['slot']}"
            )
            candidate_root = run_dir / item["relative"]
            bundle_path = candidate_root / "evaluated_bundle.json"
            evaluation_dir = candidate_root / "current_window_evaluation"
            records, summary = evaluate_current(
                run_dir=run_dir,
                bundle=bundle,
                bundle_path=bundle_path,
                examples=current_examples,
                window_index=current_window_index,
                llm=llm,
                workers=workers,
                label=(
                    f"{experiment_tag}:seed={seed}:scope={scope}:generation={generation}:role={role}:"
                    f"window={current_window_index + 1}:candidate={item['slot']}"
                ),
                directory=evaluation_dir,
                progress_path=progress_path,
            )
            outcome = {
                "records": records,
                "summary": summary,
                "artifact": str(evaluation_dir.relative_to(run_dir)),
            }
            outcomes[fingerprint] = outcome
        public["current_window_f1"] = float(outcome["summary"]["answer_f1"])
        public["gain_vs_current_window_parent"] = (
            public["current_window_f1"] - baseline_f1
        )
        public["evaluation_source"] = outcome["artifact"]
        candidates.append(public)

    legal_count = sum(
        item["valid_and_executable"] and not item["dropped_by_diversity_fallback"]
        for item in candidates
    )
    state["zero_legal_candidate_streak"][role] = (
        state["zero_legal_candidate_streak"][role] + 1 if legal_count == 0 else 0
    )
    evaluable = [item for item in candidates if item["current_window_f1"] is not None]
    best, accepted, tie_resolution = (
        choose_candidate_with_parsimonious_ties(
            evaluable=evaluable,
            baseline_f1=baseline_f1,
            active_complexity=active_complexity,
            parsimonious_ties=parsimonious_ties,
        )
    )
    current_window_eligible = bool(accepted)
    anchor_confirmation: dict[str, Any] = {
        "enabled": anchor_window_index is not None,
        "epsilon": anchor_epsilon,
        "evaluated": False,
        "candidate_slot": None,
        "parent_anchor_f1": None,
        "candidate_anchor_f1": None,
        "minimum_allowed_candidate_anchor_f1": None,
        "passed": None,
    }
    if (
        current_window_eligible
        and best is not None
        and anchor_window_index is not None
        and anchor_epsilon is not None
    ):
        anchor_examples = pool[
            anchor_window_index * 20 : (anchor_window_index + 1) * 20
        ]
        parent_anchor_records, parent_anchor_summary = evaluate_current(
            run_dir=run_dir,
            bundle=baseline_bundle,
            bundle_path=(
                root / "anchor_confirmation" / "parent" / "evaluated_bundle.json"
            ),
            examples=anchor_examples,
            window_index=anchor_window_index,
            llm=llm,
            workers=workers,
            label=(
                f"{experiment_tag}:seed={seed}:scope={scope}:generation={generation}:"
                f"anchor=W{anchor_window_index + 1}:parent"
            ),
            directory=root / "anchor_confirmation" / "parent" / "evaluation",
            progress_path=progress_path,
        )
        accepted_item = generated[int(best["slot"]) - 1]
        accepted_generation = accepted_item["generation"]
        assert accepted_generation.chain is not None
        candidate_anchor_bundle = replace_role_chain(
            baseline_bundle,
            role,
            accepted_generation.chain,
        )
        candidate_anchor_bundle["version"] = (
            f"{experiment_tag}-seed{seed}-{scope}-generation-{generation}-"
            f"candidate-{best['slot']}-anchor"
        )
        candidate_anchor_records, candidate_anchor_summary = evaluate_current(
            run_dir=run_dir,
            bundle=candidate_anchor_bundle,
            bundle_path=(
                root
                / "anchor_confirmation"
                / f"candidate_{int(best['slot']):02d}"
                / "evaluated_bundle.json"
            ),
            examples=anchor_examples,
            window_index=anchor_window_index,
            llm=llm,
            workers=workers,
            label=(
                f"{experiment_tag}:seed={seed}:scope={scope}:generation={generation}:"
                f"anchor=W{anchor_window_index + 1}:candidate={best['slot']}"
            ),
            directory=(
                root
                / "anchor_confirmation"
                / f"candidate_{int(best['slot']):02d}"
                / "evaluation"
            ),
            progress_path=progress_path,
        )
        parent_anchor_f1 = float(parent_anchor_summary["answer_f1"])
        candidate_anchor_f1 = float(candidate_anchor_summary["answer_f1"])
        minimum_anchor_f1 = parent_anchor_f1 - float(anchor_epsilon)
        anchor_passed = passes_anchor_confirmation(
            current_window_eligible=current_window_eligible,
            parent_anchor_f1=parent_anchor_f1,
            candidate_anchor_f1=candidate_anchor_f1,
            epsilon=float(anchor_epsilon),
        )
        anchor_confirmation.update(
            {
                "evaluated": True,
                "candidate_slot": int(best["slot"]),
                "parent_anchor_f1": parent_anchor_f1,
                "candidate_anchor_f1": candidate_anchor_f1,
                "minimum_allowed_candidate_anchor_f1": minimum_anchor_f1,
                "passed": anchor_passed,
                "parent_record_count": len(parent_anchor_records),
                "candidate_record_count": len(candidate_anchor_records),
            }
        )
        best["anchor_window_f1"] = candidate_anchor_f1
        best["gain_vs_anchor_parent"] = (
            candidate_anchor_f1 - parent_anchor_f1
        )
        accepted = anchor_passed
    accepted_gain = (
        float(best["current_window_f1"]) - baseline_f1 if accepted and best else 0.0
    )
    chosen_records = baseline_records
    chosen_f1 = baseline_f1
    if accepted and best is not None:
        accepted_item = generated[int(best["slot"]) - 1]
        accepted_generation = accepted_item["generation"]
        assert accepted_generation.chain is not None
        state["active_bundle"] = replace_role_chain(
            state["active_bundle"], role, accepted_generation.chain
        )
        state["active_bundle"]["version"] = (
            f"{experiment_tag}-seed{seed}-{scope}-after-generation-{generation}"
        )
        outcome = outcomes[str(best["chain_fingerprint"])]
        chosen_records = outcome["records"]
        chosen_f1 = float(best["current_window_f1"])
        state["archives"][role].append(
            {
                "archive_id": (
                    f"{role}_{scope}_generation_{generation:02d}_"
                    f"accepted_slot_{best['slot']}"
                ),
                "source": f"{experiment_tag}_seed{seed}_{scope}",
                "generation": generation,
                "dev_f1": chosen_f1,
                "chain": accepted_generation.chain,
                "fingerprint": chain_fingerprint(accepted_generation.chain),
                "structural_signature": structural_signature(
                    accepted_generation.chain
                ),
            }
        )
        state["archives"][role] = state["archives"][role][
            -int(state.get("archive_limit", 8)) :
        ]

    # Whether accepted or rejected, diagnostics for the next generation must
    # come from the current window, not the previous one.
    state["current_records"] = chosen_records
    state["current_f1"] = chosen_f1
    state["current_window_index"] = current_window_index
    state["delta_hat"][role] = accepted_gain if accepted else 0.0
    state["delta_history"][role].append(
        {"generation": generation, "accepted_gain": state["delta_hat"][role]}
    )
    if "candidate_stats" in state:
        state["candidate_stats"][role]["candidate_count"] += len(candidates)
        state["candidate_stats"][role][
            "strict_improvement_candidate_count"
        ] += sum(
            float(item["current_window_f1"]) > baseline_f1 + 1e-15
            for item in evaluable
        )
    state["service_counts"][role] += 1
    state["selection_history"].append(
        {"generation": generation, "role": role, "source": scope}
    )
    acceptance = {
        "generation": generation,
        "role": role,
        "previous_failure_window_index_zero_based": previous_window_index,
        "evaluation_window_index_zero_based": current_window_index,
        "parent_current_window_f1": baseline_f1,
        "current_window_eligible": current_window_eligible,
        "anchor_confirmation": anchor_confirmation,
        "accepted": accepted,
        "accepted_slot": best["slot"] if accepted and best else None,
        "accepted_operator": best["operator"] if accepted and best else None,
        "accepted_current_window_f1": chosen_f1,
        "accepted_gain": accepted_gain,
        "strict_improvement": accepted_gain > 1e-15,
        "tie_acceptance": accepted and math.isclose(accepted_gain, 0.0, abs_tol=1e-15),
        "tie_parent_retained": (
            bool(tie_resolution["triggered"])
            and tie_resolution["decision"] == "incumbent"
        ),
        "tie_resolution": tie_resolution,
    }
    state["acceptance_log"].append(acceptance)

    amendment = None
    if (
        state["zero_legal_candidate_streak"][role] >= 3
        and role not in state["prompt_only_roles"]
    ):
        state["prompt_only_roles"].append(role)
        state["prompt_only_roles"].sort()
        amendment = {
            "timestamp_utc": utc_now(),
            "scope": scope,
            "generation": generation,
            "role": role,
            "change": "full structural ordinary mutation -> prompt-only ordinary mutation",
            "reason": "three consecutive selected generations with zero legal candidates",
            "authorization": "inherited 05 pre-authorized fallback",
            "knowledge_guided": False,
        }
        state["amendments"].append(amendment)
        append_jsonl(run_dir / "amendments.jsonl", amendment)

    state["last_completed_generation"] = generation
    if generation == PROBE_GENERATIONS:
        state["probe_max_gain"] = max(
            [
                float(item["accepted_gain"])
                for item in state["acceptance_log"]
                if int(item["generation"]) <= PROBE_GENERATIONS
            ]
            or [0.0]
        )
    summary = {
        "scope": scope,
        "generation": generation,
        "role": role,
        "role_decision": role_decision,
        "window": {
            "previous_failure_window_index_zero_based": previous_window_index,
            "current_evaluation_window_index_zero_based": current_window_index,
            "current_ids_hash": ids_hash(current_examples),
            "rotation_window_count": rotation_window_count,
            "rotation_rule_passed": (
                current_window_index
                == (generation - 1) % rotation_window_count
            ),
            "transfer_boundary_passed": previous_window_index != current_window_index,
            "anchor_window_index_zero_based": anchor_window_index,
            "anchor_distinct_from_rotation": (
                anchor_window_index is None
                or anchor_window_index >= rotation_window_count
            ),
        },
        "failure_sample_count": len(failures),
        "candidate_count_requested": 3,
        "candidate_layout": [item["operator"] for item in candidates],
        "knowledge_guided_candidate_count": 0,
        "parent_evaluated_on_current_window": True,
        "anchor_confirmation": anchor_confirmation,
        "legal_candidate_count": legal_count,
        "unique_workflows_evaluated_including_parent": len(outcomes),
        "diversity_policy": diversity,
        "candidates": candidates,
        "acceptance": acceptance,
        "service_counts_after": copy.deepcopy(state["service_counts"]),
        "delta_hat_after": copy.deepcopy(state["delta_hat"]),
        "prompt_only_roles_after": copy.deepcopy(state["prompt_only_roles"]),
        "archive_size_after": len(state["archives"][role]),
        "amendment": amendment,
    }
    write_json(root / "generation_summary.json", summary)
    write_json(root / "active_workflows_after_generation.json", state["active_bundle"])
    write_json(root / "archive_after_generation.json", state["archives"][role])
    write_json(state_path, state)
    return summary


def update_status(run_dir: Path, **values: Any) -> None:
    prior = load_json(run_dir / "RUN_STATUS.json") if (run_dir / "RUN_STATUS.json").exists() else {}
    write_json(
        run_dir / "RUN_STATUS.json",
        {
            **prior,
            **values,
            "run_name": run_dir.name,
            "last_update_utc": utc_now(),
        },
    )


def run_shared_probe(
    *,
    run_dir: Path,
    pool: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
    progress_path: Path,
    operator_llm: Any | None = None,
    experiment_tag: str = "run",
    arms: tuple[str, ...],
    parsimonious_ties: bool = False,
    rotation_window_count: int = 5,
    anchor_window_index: int | None = None,
    anchor_epsilon: float | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    state_path = run_dir / "shared" / "state.json"
    state = load_json(state_path)
    while int(state["last_completed_generation"]) < PROBE_GENERATIONS:
        generation = int(state["last_completed_generation"]) + 1
        role = ROLE_ORDER[generation - 1]
        decision = {
            "arm": "shared_probe",
            "generation": generation,
            "rule": "fixed one-pass probe in canonical role order",
            "selected_role": role,
        }
        run_generation(
            scope="shared_probe",
            generation=generation,
            role_decision=decision,
            state=state,
            state_path=state_path,
            run_dir=run_dir,
            pool=pool,
            llm=llm,
            workers=workers,
            progress_path=progress_path,
            operator_llm=operator_llm or llm,
            experiment_tag=experiment_tag,
            parsimonious_ties=parsimonious_ties,
            rotation_window_count=rotation_window_count,
            anchor_window_index=anchor_window_index,
            anchor_epsilon=anchor_epsilon,
            seed=seed,
        )
        update_status(
            run_dir,
            status="in_progress",
            stage="shared_probe",
            last_completed_generation=generation,
            heldout_loaded=False,
        )

    write_json(run_dir / "shared" / "post_probe_workflows.json", state["active_bundle"])
    write_json(
        run_dir / "shared" / "probe_summary.json",
        {
            "last_completed_generation": state["last_completed_generation"],
            "final_window_index_zero_based": state["current_window_index"],
            "final_window_f1": state["current_f1"],
            "service_counts": state["service_counts"],
            "delta_hat": state["delta_hat"],
            "steps": state["acceptance_log"],
            "knowledge_guided_mutation": False,
        },
    )
    for arm in arms:
        arm_state_path = run_dir / "arms" / arm / "state.json"
        if not arm_state_path.exists():
            arm_state = copy.deepcopy(state)
            arm_state["arm"] = arm
            write_json(arm_state_path, arm_state)
    return state


def run_arm(
    *,
    arm: str,
    run_dir: Path,
    pool: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
    progress_path: Path,
    operator_llm: Any | None = None,
    experiment_tag: str = "run",
    budget: int,
    role_selector: Any,
    parsimonious_ties: bool = False,
    snapshot_generations: tuple[int, ...] = (),
    rotation_window_count: int = 5,
    anchor_window_index: int | None = None,
    anchor_epsilon: float | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    state_path = run_dir / "arms" / arm / "state.json"
    state = load_json(state_path)
    while int(state["last_completed_generation"]) < budget:
        generation = int(state["last_completed_generation"]) + 1
        decision = role_selector(
            arm=arm,
            generation=generation,
            state=state,
            llm=operator_llm or llm,
        )
        run_generation(
            scope=arm,
            generation=generation,
            role_decision=decision,
            state=state,
            state_path=state_path,
            run_dir=run_dir,
            pool=pool,
            llm=llm,
            workers=workers,
            progress_path=progress_path,
            operator_llm=operator_llm or llm,
            experiment_tag=experiment_tag,
            parsimonious_ties=parsimonious_ties,
            rotation_window_count=rotation_window_count,
            anchor_window_index=anchor_window_index,
            anchor_epsilon=anchor_epsilon,
            seed=seed,
        )
        update_status(
            run_dir,
            status="in_progress",
            stage="evolution",
            current_arm=arm,
            last_completed_generation=generation,
            heldout_loaded=False,
        )
        if generation in snapshot_generations:
            write_json(
                run_dir
                / "arms"
                / arm
                / "snapshots"
                / f"generation_{generation:02d}_active_workflows.json",
                state["active_bundle"],
            )
    write_json(run_dir / "arms" / arm / "final_active_workflows.json", state["active_bundle"])
    summary = {
        "arm": arm,
        "last_completed_generation": state["last_completed_generation"],
        "final_window_index_zero_based": state["current_window_index"],
        "final_window_f1_decision_only": state["current_f1"],
        "service_counts": state["service_counts"],
        "delta_hat": state["delta_hat"],
        "accepted_generation_count_including_probe": sum(
            bool(item["accepted"]) for item in state["acceptance_log"]
        ),
        "strict_improvement_count_after_probe": sum(
            bool(item.get("strict_improvement"))
            for item in state["acceptance_log"]
            if int(item["generation"]) > PROBE_GENERATIONS
        ),
        "diversity_reroll_count": state["diversity_reroll_count"],
        "diversity_drop_crossover_count": state["diversity_drop_crossover_count"],
        "prompt_only_roles": state["prompt_only_roles"],
        "knowledge_guided_mutation_count": 0,
        "archive_sizes": {role: len(state["archives"][role]) for role in ROLE_ORDER},
    }
    write_json(run_dir / "arms" / arm / "arm_summary.json", summary)
    return state


def read_generation_summaries(run_dir: Path, arm: str) -> list[dict[str, Any]]:
    base = run_dir / "shared" / "generations" if arm == "shared_probe" else run_dir / "arms" / arm / "generations"
    return [
        load_json(path)
        for path in sorted(base.glob("generation_*/generation_summary.json"))
    ]


def replay_dev_history(
    *,
    run_dir: Path,
    pool: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
    seed: int = 0,
) -> dict[str, Any]:
    events: dict[tuple[str, str, int], dict[str, Any]] = {}
    with (run_dir / "dev_evaluation_manifest.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            key = (item["bundle"], item["predictions"], int(item["window_index"]))
            events[key] = item
    verifications = []
    for index, item in enumerate(events.values(), start=1):
        target = run_dir / "dev_history_cache_replay" / f"evaluation_{index:04d}"
        verification_path = target / "verification.json"
        if verification_path.exists() and load_json(verification_path).get("passed"):
            verifications.append(load_json(verification_path))
            continue
        bundle = load_json(run_dir / item["bundle"])
        examples = pool[20 * item["window_index"] : 20 * (item["window_index"] + 1)]
        records, summary = evaluate_bundle(
            bundle,
            examples,
            llm,
            workers,
            f"seed={seed}:dev-cache-replay:{index}",
        )
        save_evaluation(target, records, summary)
        reference = run_dir / item["predictions"]
        replay = target / "predictions.json"
        verification = {
            "index": index,
            "bundle": item["bundle"],
            "window_index": item["window_index"],
            "reference_sha256": sha256_file(reference),
            "replay_sha256": sha256_file(replay),
            "byte_identical": reference.read_bytes() == replay.read_bytes(),
            "real_calls": summary["llm_stats_delta"]["calls"],
            "cache_hits": summary["llm_stats_delta"]["cache_hits"],
            "n": summary["n"],
        }
        verification["passed"] = (
            verification["byte_identical"]
            and verification["real_calls"] == 0
            and verification["n"] == 20
        )
        write_json(verification_path, verification)
        verifications.append(verification)
    result = {
        "unique_evaluations": len(events),
        "passed_count": sum(item["passed"] for item in verifications),
        "real_calls": sum(int(item["real_calls"]) for item in verifications),
        "cache_hits": sum(int(item["cache_hits"]) for item in verifications),
        "passed": len(verifications) == len(events) and all(
            item["passed"] for item in verifications
        ),
    }
    write_json(run_dir / "dev_history_cache_replay" / "summary.json", result)
    return result


def heldout_bundles(
    run_dir: Path,
    arms: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    bundles = {
        "bare_minimal": load_json(run_dir / "shared" / "bare_minimal_workflows.json"),
        "post_probe": load_json(run_dir / "shared" / "post_probe_workflows.json"),
        "bare_strong": load_json(run_dir / "shared" / "bare_strong_workflows.json"),
        **{
            arm: load_json(
                (
                    run_dir
                    / "arms"
                    / arm
                    / "selected_checkpoint_workflows.json"
                )
                if (
                    run_dir
                    / "arms"
                    / arm
                    / "selected_checkpoint_workflows.json"
                ).exists()
                else run_dir / "arms" / arm / "final_active_workflows.json"
            )
            for arm in arms
        },
    }
    for bundle in bundles.values():
        validate_bundle(bundle)
    return bundles


def run_heldout_tests(
    *,
    run_dir: Path,
    heldout: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
    progress_path: Path,
    arms: tuple[str, ...],
    test_configs: tuple[str, ...],
    experiment_tag: str = "run",
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    bundles = heldout_bundles(run_dir, arms)
    references: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, Any] = {}
    for name in test_configs:
        target = run_dir / "heldout_500" / name / "reference"
        marker = target / "evaluation_complete.json"
        if marker.exists() and load_json(marker).get("passed"):
            records = load_json(target / "per_question_results.json")
            summary = load_json(target / "summary.json")
        else:
            write_json(target.parent / "workflow_bundle.json", bundles[name])
            records, summary, policy = evaluate_with_timeout_policy(
                bundle=bundles[name],
                examples=heldout,
                llm=llm,
                workers=workers,
                label=f"{experiment_tag}:seed={seed}:heldout500:config={name}:reference",
                directory=target,
                progress_path=progress_path,
                fallback_log=run_dir / "fallback_events.jsonl",
            )
            write_json(
                marker,
                {
                    "passed": summary["n"] == 500,
                    "n": summary["n"],
                    "timeout_policy": policy,
                    "completed_at_utc": utc_now(),
                },
            )
        if len(records) != 500:
            raise RuntimeError(f"heldout reference {name} is incomplete")
        references[name] = records
        summaries[name] = summary

    replays: dict[str, Any] = {}
    for name in test_configs:
        target = run_dir / "heldout_500" / name / "cache_replay"
        verification_path = target / "verification.json"
        if verification_path.exists() and load_json(verification_path).get("passed"):
            replays[name] = load_json(verification_path)
            continue
        records, replay_summary = evaluate_bundle(
            bundles[name],
            heldout,
            llm,
            workers,
            f"{experiment_tag}:seed={seed}:heldout500:config={name}:cache-replay",
            progress_path,
        )
        save_evaluation(target, records, replay_summary)
        reference = run_dir / "heldout_500" / name / "reference" / "predictions.json"
        replay = target / "predictions.json"
        verification = {
            "config": name,
            "reference_sha256": sha256_file(reference),
            "replay_sha256": sha256_file(replay),
            "byte_identical": reference.read_bytes() == replay.read_bytes(),
            "real_calls": replay_summary["llm_stats_delta"]["calls"],
            "cache_hits": replay_summary["llm_stats_delta"]["cache_hits"],
            "same_f1": math.isclose(
                float(replay_summary["answer_f1"]),
                float(summaries[name]["answer_f1"]),
                rel_tol=0.0,
                abs_tol=1e-15,
            ),
            "n": replay_summary["n"],
        }
        verification["passed"] = (
            verification["byte_identical"]
            and verification["real_calls"] == 0
            and verification["same_f1"]
            and verification["n"] == 500
        )
        write_json(verification_path, verification)
        replays[name] = verification

    all_replays_passed = all(item["passed"] for item in replays.values())
    result = {
        "reference_summaries": summaries,
        "cache_replay_verifications": replays,
        "all_cache_replays_passed": all_replays_passed,
        "all_six_cache_replays_passed": (
            all_replays_passed if len(test_configs) == 6 else None
        ),
        "test_config_count": len(test_configs),
    }
    write_json(run_dir / "heldout_500" / "evaluation_summary.json", result)
    return result, references
