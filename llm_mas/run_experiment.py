from __future__ import annotations

import argparse
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from operator_client import (
    DEEPSEEK_MODEL,
    SILICONFLOW_BASE_URL,
    DeepSeekBudgetExceeded,
    DualKeyCostGuardClient,
    api_keys_from_environment,
)
import allocation
from allocation import (
    ANCHOR_EPSILON,
    ANCHOR_WINDOW_INDEX,
    ARMS,
    BUDGET,
    CHECKPOINT_GENERATIONS,
    FINAL_FLOOR,
    PROBE_GENERATIONS,
    RHO,
    ROTATION_WINDOW_COUNT,
    TEST_CONFIGS,
    balanced_choice,
    rr_choice,
)
from evaluation import (
    evaluate_bundle,
    save_evaluation,
    sha256_file,
    write_json,
)
from workflow import ROLE_ORDER, validate_bundle

from client import DEFAULT_BASE_URL, DEFAULT_MODEL, LLMClient
from harness import (
    SPLIT_MANIFEST,
    HELDOUT_DATA,
    MINIMAL_WORKFLOW,
    STRONG_WORKFLOW,
    aggregate_usage,
    choose_candidate_with_parsimonious_ties,
    evaluate_with_timeout_policy,
    initial_state,
    load_json,
    read_generation_summaries,
    replay_dev_history,
    rotating_window,
    run_gold_evidence_diagnostic,
    run_heldout_tests,
    run_arm,
    run_shared_probe,
    update_status,
    utc_now,
    validate_sources,
)
from harness import usage_models, validate_gate
from harness import paired_comparison


BALANCED_RULE = (
    "service floor rho=0.1 with final floor 3; otherwise "
    "argmax (k+1)/(c+1) * retention median; ties to fewer services, then role order"
)


def select_role(*, arm, generation, state, llm):
    return allocation.select_role(
        arm=arm, generation=generation, state=state, llm=llm
    )


def dev_pool_path(seed: int) -> Path:
    if seed not in {0, 1, 2}:
        raise ValueError("seed must be one of 0, 1, 2")
    return Path("data/splits") / f"devpool_seed{seed}_100.json"


def qwen_client(usage_log: Path) -> LLMClient:
    return LLMClient(
        model=DEFAULT_MODEL,
        api_key="EMPTY",
        base_url=DEFAULT_BASE_URL,
        cache_dir=Path("cache") / "qwen35_4b_nothink",
        usage_log=usage_log,
        temperature=0.0,
        max_tokens=6144,
        timeout=90.0,
        max_retries=3,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def _split_audit(pool: list[dict[str, Any]]) -> dict[str, Any]:
    if len(pool) != 100:
        raise RuntimeError("dev-pool must contain exactly 100 questions")
    ids = [str(item["_id"]) for item in pool]
    windows = [set(ids[index * 20 : (index + 1) * 20]) for index in range(5)]
    pairwise_overlap = sum(
        len(windows[left] & windows[right])
        for left in range(5)
        for right in range(left + 1, 5)
    )
    result = {
        "dev_pool_count": len(pool),
        "window_counts": [len(items) for items in windows],
        "pairwise_window_overlap_count": pairwise_overlap,
        "rotation_window_indices_zero_based": [0, 1, 2, 3],
        "anchor_window_index_zero_based": 4,
        "anchor_excluded_from_rotation": True,
        "passed": (
            len(set(ids)) == 100
            and all(len(items) == 20 for items in windows)
            and pairwise_overlap == 0
        ),
    }
    if not result["passed"]:
        raise RuntimeError(f"dev split audit failed: {result}")
    return result


def validate_prior_runs(
    *,
    seed: int,
    prior_runs: list[Path],
    gate_dir: Path,
) -> tuple[list[Path], float]:
    expected_seeds = list(range(seed))
    if len(prior_runs) != len(expected_seeds):
        raise ValueError(
            f"seed {seed} requires exactly {len(expected_seeds)} prior runs"
        )
    gate_cost = float(
        load_json(gate_dir / "summary.json")["deepseek_cost"][
            "total_operator_cost_yuan"
        ]
    )
    normalized: list[Path] = []
    prior_new_cost = 0.0
    seen_seeds: list[int] = []
    for path in prior_runs:
        config = load_json(path / "config.json")
        status = load_json(path / "RUN_STATUS.json")
        audit = load_json(path / "COMPLETION_AUDIT.json")
        summary = load_json(path / "summary.json")
        prior_seed = int(config["seed"])
        if (
            status.get("status") != "formal_complete"
            or audit.get("passed") is not True
        ):
            raise ValueError(f"prior run is not formally valid: {path}")
        seen_seeds.append(prior_seed)
        prior_new_cost += float(
            summary["deepseek_cost"]["this_usage_log_cost_yuan"]
        )
        normalized.append(path)
    if sorted(seen_seeds) != expected_seeds:
        raise ValueError(
            f"prior seeds must be exactly {expected_seeds}, got {seen_seeds}"
        )
    return normalized, gate_cost + prior_new_cost


def initialize_run(
    *,
    run_dir: Path,
    gate_dir: Path,
    workers: int,
    execution_llm: LLMClient,
    pool: list[dict[str, Any]],
    progress_path: Path,
    seed: int,
    prior_runs_paths: list[Path],
    preformal_deepseek_cost_yuan: float,
    experiment_name: str | None = None,
    experiment_tag: str = "run",
    arms: tuple[str, ...] = ARMS,
    test_configs: tuple[str, ...] = TEST_CONFIGS,
    prior_runs_config_key: str = "prior_completed_runs",
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=False)
    pool_path = dev_pool_path(seed)
    gate_checks = validate_gate(gate_dir)
    source_checks = validate_sources(pool_path)
    split_audit = _split_audit(pool)
    gate_summary = load_json(gate_dir / "summary.json")
    config = {
        "experiment": experiment_name or f"three-arm B30 seed{seed}",
        "run_name": run_dir.name,
        "seed": seed,
        "timestamp_utc": utc_now(),
        "gate_run": str(gate_dir),
        "gate_checks": gate_checks,
        "minimal_workflow": str(MINIMAL_WORKFLOW),
        "minimal_workflow_sha256": sha256_file(MINIMAL_WORKFLOW),
        "strong_workflow": str(STRONG_WORKFLOW),
        "dev_pool": str(pool_path),
        "dev_pool_sha256": sha256_file(pool_path),
        "split_manifest": str(SPLIT_MANIFEST),
        "heldout_data": str(HELDOUT_DATA),
        "heldout_loaded_at_initialization": False,
        "execution_model": DEFAULT_MODEL,
        "execution_base_url": DEFAULT_BASE_URL,
        "operator_model": DEEPSEEK_MODEL,
        "operator_base_url": SILICONFLOW_BASE_URL,
        "operator_key_slots_configured": len(api_keys_from_environment()),
        "api_keys_persisted": False,
        "workers": workers,
        "arms": list(arms),
        "total_generations_per_arm": BUDGET,
        "shared_probe_generations": PROBE_GENERATIONS,
        "allocated_generations_per_arm": BUDGET - PROBE_GENERATIONS,
        "rho": RHO,
        "rho_times_budget": RHO * BUDGET,
        "final_minimum_services_per_role": FINAL_FLOOR,
        "rotation_window_count": ROTATION_WINDOW_COUNT,
        "anchor_window_index_zero_based": ANCHOR_WINDOW_INDEX,
        "anchor_epsilon": ANCHOR_EPSILON,
        "split_audit": split_audit,
        "candidate_layout": [
            "direct_mutation:ordinary_recipe_1",
            "direct_mutation:ordinary_recipe_2",
            "crossover:archive_recipe_3",
        ],
        "knowledge_guided_mutation": False,
        "candidate_qualification": {
            "schema_state_graph_validation": True,
            "static_template_all_incoming_paths": True,
            "parse_json_required_defaults_coverage": True,
            "smoke_question_count": 3,
            "repair_attempt_limit": 3,
        },
        "acceptance": {
            "current_window_non_worse": True,
            "anchor_not_worse_beyond_epsilon": ANCHOR_EPSILON,
            "anchor_evaluated_only_after_current_window_pass": True,
            "parsimonious_current_window_ties": [
                "fewer_llm_nodes",
                "fewer_total_nodes",
                "incumbent",
            ],
        },
        "checkpoint_generations": [
            "post_probe",
            *list(CHECKPOINT_GENERATIONS),
        ],
        "checkpoint_selection": (
            "maximum full-dev-pool-100 aggregate F1; earlier checkpoint on tie"
        ),
        "archive_limit": 8,
        "failure_sample_maximum": 3,
        "deepseek_hard_cap_yuan": 80.0,
        "preformal_deepseek_cost_yuan": preformal_deepseek_cost_yuan,
        "test_configs": list(test_configs),
        "source_checks": source_checks,
    }
    config[prior_runs_config_key] = [
        str(path) for path in prior_runs_paths
    ]
    config["balanced_rule"] = BALANCED_RULE
    write_json(run_dir / "config.json", config)
    write_json(
        run_dir / "shared" / "bare_minimal_workflows.json",
        load_json(MINIMAL_WORKFLOW),
    )
    write_json(
        run_dir / "shared" / "bare_strong_workflows.json",
        load_json(STRONG_WORKFLOW),
    )

    state = initial_state(load_json(MINIMAL_WORKFLOW))
    state.update(
        {
            "seed": seed,
            "archive_limit": 8,
            "failure_sample_maximum": 3,
            "prompt_only_roles": gate_summary["qualification"][
                "prompt_only_roles_after_qualification"
            ],
            "strict_operator_cells": sorted(
                f"{role}:{operator}"
                for role in ROLE_ORDER
                for operator, result in gate_summary["qualification"][
                    "roles"
                ][role].items()
                if result["strict"]
            ),
            "require_template_dataflow": True,
            "anchor_window_index": ANCHOR_WINDOW_INDEX,
            "anchor_epsilon": ANCHOR_EPSILON,
        }
    )
    previous_index, previous_examples = rotating_window(
        pool,
        0,
        ROTATION_WINDOW_COUNT,
    )
    records, summary, _ = evaluate_with_timeout_policy(
        bundle=state["active_bundle"],
        examples=previous_examples,
        llm=execution_llm,
        workers=workers,
        label=(
            f"{experiment_tag}:seed={seed}:"
            "initial-parent:previous-window=W4"
        ),
        directory=run_dir / "shared" / "initial_previous_window_W4",
        progress_path=progress_path,
        fallback_log=run_dir / "fallback_events.jsonl",
    )
    state["current_records"] = records
    state["current_f1"] = float(summary["answer_f1"])
    state["current_window_index"] = previous_index
    for role in ROLE_ORDER:
        state["archives"][role][0]["dev_f1"] = state["current_f1"]
    write_json(run_dir / "shared" / "state.json", state)
    write_json(
        run_dir / "RUN_STATUS.json",
        {
            "status": "in_progress",
            "run_name": run_dir.name,
            "stage": "shared_probe",
            "last_update_utc": utc_now(),
            "heldout_loaded": False,
        },
    )
    return config


def _checkpoint_sources(run_dir: Path, arm: str) -> list[tuple[str, int, Path]]:
    result = [
        ("post_probe", PROBE_GENERATIONS, run_dir / "shared" / "post_probe_workflows.json")
    ]
    for generation in CHECKPOINT_GENERATIONS:
        path = (
            run_dir
            / "arms"
            / arm
            / "snapshots"
            / f"generation_{generation:02d}_active_workflows.json"
        )
        if not path.exists():
            matches = sorted(
                (
                    run_dir / "arms" / arm / "generations"
                ).glob(
                    f"generation_{generation:02d}_*/active_workflows_after_generation.json"
                )
            )
            if len(matches) != 1:
                raise RuntimeError(
                    f"missing unique checkpoint for {arm} generation {generation}"
                )
            path = matches[0]
        result.append((f"G{generation}", generation, path))
    return result


def choose_checkpoint(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    if not evaluations:
        raise ValueError("at least one checkpoint evaluation is required")
    return max(
        evaluations,
        key=lambda item: (
            float(item["answer_f1"]),
            -int(item["generation"]),
        ),
    )


def select_checkpoints(
    *,
    run_dir: Path,
    pool: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
    progress_path: Path,
    seed: int,
    arms: tuple[str, ...] = ARMS,
    experiment_tag: str = "run",
) -> dict[str, Any]:
    all_results: dict[str, Any] = {}
    for arm in arms:
        evaluations = []
        for label, generation, source in _checkpoint_sources(run_dir, arm):
            bundle = load_json(source)
            validate_bundle(bundle)
            target = run_dir / "arms" / arm / "checkpoint_selection" / label
            reference = target / "reference"
            marker = reference / "evaluation_complete.json"
            if marker.exists() and load_json(marker).get("passed"):
                summary = load_json(reference / "summary.json")
            else:
                records, summary, policy = evaluate_with_timeout_policy(
                    bundle=bundle,
                    examples=pool,
                    llm=llm,
                    workers=workers,
                    label=(
                        f"{experiment_tag}:seed={seed}:arm={arm}:"
                        f"checkpoint={label}:dev100"
                    ),
                    directory=reference,
                    progress_path=progress_path,
                    fallback_log=run_dir / "fallback_events.jsonl",
                )
                write_json(
                    marker,
                    {
                        "passed": len(records) == 100,
                        "n": len(records),
                        "timeout_policy": policy,
                        "completed_at_utc": utc_now(),
                    },
                )
            replay = target / "cache_replay"
            replay_records, replay_summary = evaluate_bundle(
                bundle,
                pool,
                llm,
                workers,
                f"{experiment_tag}:seed={seed}:arm={arm}:"
                f"checkpoint={label}:dev100:cache-replay",
                progress_path,
            )
            save_evaluation(replay, replay_records, replay_summary)
            reference_predictions = reference / "predictions.json"
            replay_predictions = replay / "predictions.json"
            verification = {
                "byte_identical": (
                    reference_predictions.read_bytes()
                    == replay_predictions.read_bytes()
                ),
                "real_calls": replay_summary["llm_stats_delta"]["calls"],
                "cache_hits": replay_summary["llm_stats_delta"]["cache_hits"],
                "n": replay_summary["n"],
            }
            verification["passed"] = (
                verification["byte_identical"]
                and verification["real_calls"] == 0
                and verification["n"] == 100
            )
            write_json(replay / "verification.json", verification)
            evaluations.append(
                {
                    "label": label,
                    "generation": generation,
                    "source": str(source.relative_to(run_dir)),
                    "n": summary["n"],
                    "answer_f1": float(summary["answer_f1"]),
                    "answer_em": float(summary["answer_em"]),
                    "cache_replay": verification,
                }
            )
        selected = choose_checkpoint(evaluations)
        selected_source = run_dir / selected["source"]
        selected_bundle = load_json(selected_source)
        write_json(
            run_dir / "arms" / arm / "selected_checkpoint_workflows.json",
            selected_bundle,
        )
        result = {
            "arm": arm,
            "selection_rule": "max dev100 F1; earlier generation on exact tie",
            "evaluations": evaluations,
            "selected_label": selected["label"],
            "selected_generation": selected["generation"],
            "selected_answer_f1": selected["answer_f1"],
            "all_n_100": all(item["n"] == 100 for item in evaluations),
            "all_cache_replays_passed": all(
                item["cache_replay"]["passed"] for item in evaluations
            ),
        }
        write_json(
            run_dir / "arms" / arm / "checkpoint_selection.json",
            result,
        )
        all_results[arm] = result
    summary = {
        "arms": all_results,
        "all_arms_selected": set(all_results) == set(arms),
        "all_n_100": all(item["all_n_100"] for item in all_results.values()),
        "all_cache_replays_passed": all(
            item["all_cache_replays_passed"]
            for item in all_results.values()
        ),
    }
    summary["passed"] = all(
        (
            summary["all_arms_selected"],
            summary["all_n_100"],
            summary["all_cache_replays_passed"],
        )
    )
    write_json(run_dir / "checkpoint_selection_summary.json", summary)
    return summary


def analyze_seed(
    *,
    run_dir: Path,
    heldout_summary: dict[str, Any],
    records: dict[str, list[dict[str, Any]]],
    seed: int,
) -> dict[str, Any]:
    pairs = [
        ("balanced", "greedy"),
        ("balanced", "rr"),
        ("greedy", "rr"),
        *((arm, "post_probe") for arm in ARMS),
    ]
    result = {
        "seed": seed,
        "single_seed_not_a_main_claim": True,
        "test_config_metrics": {
            name: {
                key: heldout_summary["reference_summaries"][name][key]
                for key in (
                    "n",
                    "answer_em",
                    "answer_f1",
                    "selector_title_recall",
                    "error_count",
                    "timeout_count",
                )
            }
            for name in TEST_CONFIGS
        },
        "paired_comparisons": {
            f"{left}_vs_{right}": paired_comparison(
                records[left],
                records[right],
                left,
                right,
            )
            for left, right in pairs
        },
        "service_distributions_including_probe": {
            arm: load_json(run_dir / "arms" / arm / "state.json")[
                "service_counts"
            ]
            for arm in ARMS
        },
        "checkpoint_selections": {
            arm: load_json(
                run_dir / "arms" / arm / "checkpoint_selection.json"
            )
            for arm in ARMS
        },
        "main_claim_status": (
            "deferred until seeds 0/1/2 provide 1500 paired heldout items"
        ),
    }
    write_json(run_dir / f"seed{seed}_analysis.json", result)
    return result


def _template_qualification_valid(run_dir: Path, item: dict[str, Any]) -> bool:
    for candidate in item["candidates"]:
        if not candidate["valid_and_executable"]:
            continue
        record = load_json(
            run_dir / candidate["artifact"] / "generation_record.json"
        )
        if not record["attempts"][-1].get("template_dataflow_valid", False):
            return False
    return True


def completion_audit(
    *,
    run_dir: Path,
    config: dict[str, Any],
    dev_replay: dict[str, Any],
    checkpoint_summary: dict[str, Any],
    heldout_summary: dict[str, Any],
) -> dict[str, Any]:
    arm_checks: dict[str, Any] = {}
    for arm in ARMS:
        generations = read_generation_summaries(run_dir, arm)
        state = load_json(run_dir / "arms" / arm / "state.json")
        selection_valid = True
        acceptance_valid = True
        for item in generations:
            decision = item["role_decision"]
            role = item["role"]
            if arm == "rr":
                selection_valid &= role == rr_choice(int(item["generation"]))
            elif arm == "greedy":
                selection_valid &= math.isclose(
                    float(decision["delta_hat_before"][role]),
                    max(
                        float(value)
                        for value in decision["delta_hat_before"].values()
                    ),
                    rel_tol=0.0,
                    abs_tol=1e-15,
                )
            else:
                selection_valid &= role in decision["payload"]["allowed_roles"]
                selection_valid &= role == balanced_choice(
                    decision["balanced_scores"],
                    decision["payload"]["service_counts"],
                )

            evaluable = [
                candidate
                for candidate in item["candidates"]
                if candidate["current_window_f1"] is not None
            ]
            baseline = float(item["acceptance"]["parent_current_window_f1"])
            incumbent = item["acceptance"]["tie_resolution"][
                "incumbent_complexity"
            ]
            _best, current_eligible, _tie = (
                choose_candidate_with_parsimonious_ties(
                    evaluable=evaluable,
                    baseline_f1=baseline,
                    active_complexity=incumbent,
                    parsimonious_ties=True,
                )
            )
            anchor = item["acceptance"]["anchor_confirmation"]
            expected_acceptance = current_eligible and bool(anchor["passed"])
            acceptance_valid &= (
                item["acceptance"]["current_window_eligible"]
                == current_eligible
            )
            acceptance_valid &= anchor["evaluated"] == current_eligible
            acceptance_valid &= (
                item["acceptance"]["accepted"] == expected_acceptance
            )
        checkpoint = checkpoint_summary["arms"][arm]
        arm_checks[arm] = {
            "generation_numbers_exact": [
                int(item["generation"]) for item in generations
            ]
            == list(range(6, BUDGET + 1)),
            "last_completed_generation": state["last_completed_generation"],
            "service_count_sum": sum(state["service_counts"].values()),
            "final_floor_satisfied": all(
                int(state["service_counts"][role]) >= FINAL_FLOOR
                for role in ROLE_ORDER
            )
            if arm == "balanced"
            else True,
            "selection_rule_valid": bool(selection_valid),
            "four_window_rotation_valid": all(
                item["window"]["rotation_rule_passed"]
                and item["window"]["rotation_window_count"] == 4
                and item["window"]["anchor_window_index_zero_based"] == 4
                for item in generations
            ),
            "candidate_layout_valid": all(
                item["candidate_layout"]
                == ["direct_mutation", "direct_mutation", "crossover"]
                and item["knowledge_guided_candidate_count"] == 0
                for item in generations
            ),
            "template_qualification_valid": all(
                _template_qualification_valid(run_dir, item)
                for item in generations
            ),
            "double_window_acceptance_valid": bool(acceptance_valid),
            "checkpoint_selection_valid": (
                checkpoint["all_n_100"]
                and checkpoint["all_cache_replays_passed"]
            ),
        }
        arm_checks[arm]["passed"] = all(
            value
            for key, value in arm_checks[arm].items()
            if key not in {"last_completed_generation", "service_count_sum"}
        ) and (
            state["last_completed_generation"] == BUDGET
            and sum(state["service_counts"].values()) == BUDGET
        )

    shared = read_generation_summaries(run_dir, "shared_probe")
    shared_check = {
        "generation_numbers_exact": [
            int(item["generation"]) for item in shared
        ]
        == list(range(1, 6)),
        "role_order_exact": [item["role"] for item in shared] == ROLE_ORDER,
        "four_window_rotation_valid": all(
            item["window"]["rotation_rule_passed"]
            and item["window"]["rotation_window_count"] == 4
            and item["window"]["anchor_window_index_zero_based"] == 4
            for item in shared
        ),
        "template_qualification_valid": all(
            _template_qualification_valid(run_dir, item) for item in shared
        ),
        "double_window_acceptance_recorded": all(
            item["acceptance"]["anchor_confirmation"]["enabled"]
            for item in shared
        ),
    }
    heldout_check = {
        "config_names_exact": set(heldout_summary["reference_summaries"])
        == set(TEST_CONFIGS),
        "all_n_500": all(
            int(item["n"]) == 500
            for item in heldout_summary["reference_summaries"].values()
        ),
        "all_cache_replays_passed": heldout_summary[
            "all_cache_replays_passed"
        ],
        "all_replay_real_calls_zero": all(
            int(item["real_calls"]) == 0
            for item in heldout_summary[
                "cache_replay_verifications"
            ].values()
        ),
    }
    audit = {
        "seed": int(config["seed"]),
        "split_audit": config["split_audit"],
        "source_checks": config["source_checks"],
        "shared_probe": shared_check,
        "arms": arm_checks,
        "dev_history_cache_replay": dev_replay,
        "checkpoint_selection": checkpoint_summary,
        "heldout": heldout_check,
        "api_keys_persisted": False,
    }
    audit["passed"] = (
        audit["split_audit"]["passed"]
        and audit["source_checks"]["passed"]
        and all(shared_check.values())
        and all(item["passed"] for item in arm_checks.values())
        and dev_replay["passed"]
        and checkpoint_summary["passed"]
        and all(heldout_check.values())
    )
    write_json(run_dir / "COMPLETION_AUDIT.json", audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-run", type=Path)
    parser.add_argument("--resume-run", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    parser.add_argument(
        "--prior-run",
        type=Path,
        action="append",
        default=[],
        help="formally complete earlier run; repeat once per earlier seed",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        raise ValueError("workers must be 1..12")
    if args.resume_run is None and args.gate_run is None:
        raise ValueError("--gate-run is required for a new run")

    if args.resume_run is not None:
        run_dir = args.resume_run
        config = load_json(run_dir / "config.json")
        seed = int(config.get("seed", -1))
        if (
            config.get("experiment") != f"three-arm B30 seed{seed}"
            or seed not in {0, 1, 2}
            or int(config.get("total_generations_per_arm", -1)) != BUDGET
            or tuple(config.get("arms", ())) != ARMS
            or config.get("balanced_rule") != BALANCED_RULE
        ):
            raise ValueError("resume target is not a frozen seed run")
        if args.seed is not None and args.seed != seed:
            raise ValueError("--seed does not match the resume target")
        if args.prior_run:
            raise ValueError("--prior-run is read from the frozen resume config")
        gate_dir = Path(config["gate_run"])
        workers = int(config["workers"])
        prior_runs = [
            Path(path) for path in config.get("prior_completed_runs", [])
        ]
        prior_cost = float(config["preformal_deepseek_cost_yuan"])
    else:
        seed = 0 if args.seed is None else args.seed
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_name = (
            args.run_name
            or f"three_arm_b30_seed{seed}_{timestamp}"
        )
        run_dir = Path("results") / run_name
        gate_dir = args.gate_run
        workers = args.workers
        prior_runs, prior_cost = validate_prior_runs(
            seed=seed,
            prior_runs=args.prior_run,
            gate_dir=gate_dir,
        )
        config = {}

    operator_usage = Path("logs") / f"{run_dir.name}_deepseek_usage.jsonl"
    qwen_usage = Path("logs") / f"{run_dir.name}_qwen_usage.jsonl"
    progress_path = Path("logs") / f"{run_dir.name}_progress.jsonl"
    operator_keys = api_keys_from_environment()
    operator_llm = DualKeyCostGuardClient(
        api_keys=operator_keys,
        usage_log=operator_usage,
        cache_dir=Path("cache") / "siliconflow_deepseek_v32",
        model=DEEPSEEK_MODEL,
        base_url=SILICONFLOW_BASE_URL,
        hard_cap_yuan=80.0,
        prior_cost_yuan=prior_cost,
    )
    execution_llm = qwen_client(qwen_usage)
    pool_path = dev_pool_path(seed)
    pool = load_json(pool_path)
    if args.resume_run is None:
        config = initialize_run(
            run_dir=run_dir,
            gate_dir=gate_dir,
            workers=workers,
            execution_llm=execution_llm,
            pool=pool,
            progress_path=progress_path,
            seed=seed,
            prior_runs_paths=prior_runs,
            preformal_deepseek_cost_yuan=prior_cost,
        )
    write_json(
        run_dir / "OPERATOR_POOL_STATUS.json",
        {
            "timestamp_utc": utc_now(),
            "configured_key_slots_current": len(operator_keys),
            "api_keys_persisted": False,
            "failover_policy": (
                "try every slot; retry transient slots after one 60-second cooldown"
            ),
        },
    )
    update_status(
        run_dir,
        status="in_progress",
        stage="resuming" if args.resume_run is not None else "shared_probe",
        heldout_loaded=False,
        error=None,
    )
    started = time.perf_counter()
    try:
        run_gold_evidence_diagnostic(
            run_dir,
            pool,
            execution_llm,
            seed=seed,
        )
        run_shared_probe(
            run_dir=run_dir,
            pool=pool,
            llm=execution_llm,
            workers=workers,
            progress_path=progress_path,
            operator_llm=operator_llm,
            experiment_tag="run",
            arms=ARMS,
            parsimonious_ties=True,
            rotation_window_count=ROTATION_WINDOW_COUNT,
            anchor_window_index=ANCHOR_WINDOW_INDEX,
            anchor_epsilon=ANCHOR_EPSILON,
            seed=seed,
        )
        for arm in ARMS:
            run_arm(
                arm=arm,
                run_dir=run_dir,
                pool=pool,
                llm=execution_llm,
                workers=workers,
                progress_path=progress_path,
                operator_llm=operator_llm,
                experiment_tag="run",
                budget=BUDGET,
                role_selector=select_role,
                parsimonious_ties=True,
                snapshot_generations=CHECKPOINT_GENERATIONS,
                rotation_window_count=ROTATION_WINDOW_COUNT,
                anchor_window_index=ANCHOR_WINDOW_INDEX,
                anchor_epsilon=ANCHOR_EPSILON,
                seed=seed,
            )
        if not all(
            int(
                load_json(run_dir / "arms" / arm / "state.json")[
                    "last_completed_generation"
                ]
            )
            == BUDGET
            for arm in ARMS
        ):
            raise RuntimeError("not all arms reached generation 30")

        update_status(
            run_dir,
            status="in_progress",
            stage="dev_history_cache_replay",
            heldout_loaded=False,
        )
        dev_replay = replay_dev_history(
            run_dir=run_dir,
            pool=pool,
            llm=execution_llm,
            workers=workers,
            seed=seed,
        )
        if not dev_replay["passed"]:
            raise RuntimeError("dev history cache replay failed")

        update_status(
            run_dir,
            status="in_progress",
            stage="checkpoint_selection_dev100",
            heldout_loaded=False,
        )
        checkpoint_summary = select_checkpoints(
            run_dir=run_dir,
            pool=pool,
            llm=execution_llm,
            workers=workers,
            progress_path=progress_path,
            seed=seed,
        )
        if not checkpoint_summary["passed"]:
            raise RuntimeError("checkpoint selection or replay failed")

        write_json(
            run_dir / "heldout_access.json",
            {
                "seed": seed,
                "first_access_utc": utc_now(),
                "all_arms_completed_before_access": True,
                "checkpoint_selection_completed_before_access": True,
                "heldout_file_sha256": sha256_file(HELDOUT_DATA),
                "test_configs": list(TEST_CONFIGS),
            },
        )
        heldout = load_json(HELDOUT_DATA)
        update_status(
            run_dir,
            status="in_progress",
            stage="heldout_selected_checkpoints",
            heldout_loaded=True,
        )
        heldout_summary, heldout_records = run_heldout_tests(
            run_dir=run_dir,
            heldout=heldout,
            llm=execution_llm,
            workers=workers,
            progress_path=progress_path,
            arms=ARMS,
            test_configs=TEST_CONFIGS,
            experiment_tag="run",
            seed=seed,
        )
        analysis = analyze_seed(
            run_dir=run_dir,
            heldout_summary=heldout_summary,
            records=heldout_records,
            seed=seed,
        )
        audit = completion_audit(
            run_dir=run_dir,
            config=config,
            dev_replay=dev_replay,
            checkpoint_summary=checkpoint_summary,
            heldout_summary=heldout_summary,
        )
        routing = {
            "operator_usage": usage_models(operator_usage),
            "execution_usage": usage_models(qwen_usage),
            "operator_records_all_deepseek": usage_models(operator_usage)[
                "models"
            ]
            in ([], [DEEPSEEK_MODEL]),
            "execution_records_all_qwen": usage_models(qwen_usage)["models"]
            in ([], [DEFAULT_MODEL]),
        }
        final_cost = operator_llm.cost_report()
        audit["model_routing"] = routing
        audit["deepseek_cost"] = final_cost
        audit["cost_under_80_yuan"] = (
            float(final_cost["total_operator_cost_yuan"]) < 80.0
        )
        audit["passed"] = (
            audit["passed"]
            and routing["operator_records_all_deepseek"]
            and routing["execution_records_all_qwen"]
            and audit["cost_under_80_yuan"]
        )
        write_json(run_dir / "COMPLETION_AUDIT.json", audit)
        write_json(
            run_dir / "summary.json",
            {
                "experiment": config["experiment"],
                "run_name": run_dir.name,
                "seed": seed,
                "config": config,
                "checkpoint_selection": checkpoint_summary,
                "heldout": heldout_summary,
                "analysis": analysis,
                "completion_audit": audit,
                "deepseek_cost": final_cost,
                "qwen_usage": aggregate_usage(qwen_usage),
                "elapsed_seconds_this_invocation": (
                    time.perf_counter() - started
                ),
            },
        )
        status = "formal_complete" if audit["passed"] else "complete_audit_failed"
        update_status(
            run_dir,
            status=status,
            stage="complete",
            heldout_loaded=True,
            completion_audit_passed=audit["passed"],
        )
        print(f"seed{seed} finished: {run_dir}", flush=True)
    except DeepSeekBudgetExceeded as exc:
        update_status(
            run_dir,
            status="paused_cost_guard",
            stage="cost_guard",
            heldout_loaded=False,
            error=str(exc),
        )
        raise
    except Exception as exc:
        update_status(
            run_dir,
            status="paused_error",
            stage="error",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise


if __name__ == "__main__":
    main()
