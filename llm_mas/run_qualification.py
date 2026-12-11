from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from evaluation import evaluate_bundle, save_evaluation, sha256_file, write_json
from workflow import (
    MAX_CHAIN_NODES,
    MAX_PIPELINE_SECONDS,
    MAX_ROLE_LLM_CALLS,
    ROLE_ORDER,
    primitive_catalog,
    replace_role_chain,
    structural_signature,
    validate_bundle,
)
from client import DEFAULT_BASE_URL, DEFAULT_MODEL, LLMClient
from evolution import (
    OPERATORS,
    build_failure_samples,
    chain_fingerprint,
    generate_candidate,
)


EXPECTED_GATE0_SHA256 = "3b630b27b84479ed5b8f40d0ab3bcc7e4138b84831551922d9f68f4a1f2d19dc"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def mean_f1(records: list[dict[str, Any]]) -> float:
    return statistics.fmean(float(item["answer_metrics"]["f1"]) for item in records)


def save_generation(directory: Path, generation: Any) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "generation_record.json", generation.to_dict())
    if generation.chain is not None:
        write_json(directory / "candidate_chain.json", generation.chain)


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


def run_regression(
    *,
    run_dir: Path,
    bundle: dict[str, Any],
    examples: list[dict[str, Any]],
    reference_predictions: Path,
    llm: LLMClient,
    workers: int,
    progress_path: Path,
) -> dict[str, Any]:
    target = run_dir / "01_interpreter_regression_gate0_n100"
    records, summary = evaluate_bundle(
        bundle,
        examples,
        llm,
        workers,
        "gate1:interpreter-regression:gate0-n100",
        progress_path,
    )
    save_evaluation(target, records, summary)
    produced = target / "predictions.json"
    verification = {
        "reference_predictions": str(reference_predictions),
        "produced_predictions": str(produced.relative_to(run_dir)),
        "expected_sha256": EXPECTED_GATE0_SHA256,
        "reference_sha256": sha256_file(reference_predictions),
        "produced_sha256": sha256_file(produced),
        "byte_identical": reference_predictions.read_bytes() == produced.read_bytes(),
        "zero_real_calls": summary["llm_stats_delta"]["calls"] == 0,
        "expected_cache_hits": 5 * len(examples),
        "actual_cache_hits": summary["llm_stats_delta"]["cache_hits"],
    }
    verification["passed"] = (
        verification["reference_sha256"] == EXPECTED_GATE0_SHA256
        and verification["produced_sha256"] == EXPECTED_GATE0_SHA256
        and verification["byte_identical"]
        and verification["zero_real_calls"]
        and verification["actual_cache_hits"] == verification["expected_cache_hits"]
        and summary["error_count"] == 0
    )
    write_json(target / "regression_verification.json", verification)
    return {"evaluation": summary, "verification": verification}


def run_initialization(
    *,
    run_dir: Path,
    bare_bundle: dict[str, Any],
    baseline_summary: dict[str, Any],
    dev_examples: list[dict[str, Any]],
    smoke_examples: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
    progress_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    archives: dict[str, list[dict[str, Any]]] = {}
    result: dict[str, Any] = {"roles": {}}
    for role in ROLE_ORDER:
        bare_chain = copy.deepcopy(bare_bundle["roles"][role]["chain"])
        archives[role] = [
            {
                "archive_id": f"{role}_bare",
                "source": "bare",
                "dev_f1": baseline_summary["answer_f1"],
                "chain": bare_chain,
                "fingerprint": chain_fingerprint(bare_chain),
                "structural_signature": structural_signature(bare_chain),
            }
        ]
        role_result = {"bare_dev_f1": baseline_summary["answer_f1"], "alternatives": []}
        forbidden_fingerprints = {chain_fingerprint(bare_chain)}
        forbidden_structures = {structural_signature(bare_chain)}
        for variant in (1, 2):
            relative = Path("03_initialization") / role / f"alternative_{variant:02d}"
            smoke = make_smoke_check(
                run_dir=run_dir,
                relative_dir=relative,
                base_bundle=bare_bundle,
                role=role,
                smoke_examples=smoke_examples,
                llm=llm,
                workers=workers,
            )
            generation = generate_candidate(
                llm,
                role,
                "initialization",
                bare_chain,
                [item["chain"] for item in archives[role]],
                [],
                variant,
                smoke,
                forbidden_fingerprints=forbidden_fingerprints,
                forbidden_structures=forbidden_structures,
            )
            directory = run_dir / relative
            save_generation(directory, generation)
            alternative: dict[str, Any] = {
                "variant": variant,
                "valid": generation.valid,
                "generation_attempts": len(generation.attempts),
                "dev_f1": None,
                "artifact": str(relative),
            }
            if generation.valid and generation.chain is not None:
                candidate_bundle = replace_role_chain(bare_bundle, role, generation.chain)
                records, summary = evaluate_bundle(
                    candidate_bundle,
                    dev_examples,
                    llm,
                    workers,
                    f"initialization:{role}:alternative={variant}",
                    progress_path,
                )
                save_evaluation(directory / "dev20_evaluation", records, summary)
                alternative["dev_f1"] = summary["answer_f1"]
                fingerprint = chain_fingerprint(generation.chain)
                structure = structural_signature(generation.chain)
                forbidden_fingerprints.add(fingerprint)
                forbidden_structures.add(structure)
                archives[role].append(
                    {
                        "archive_id": f"{role}_initial_alternative_{variant:02d}",
                        "source": "initialization",
                        "dev_f1": summary["answer_f1"],
                        "chain": generation.chain,
                        "fingerprint": fingerprint,
                        "structural_signature": structure,
                    }
                )
            role_result["alternatives"].append(alternative)
        result["roles"][role] = role_result
        write_json(run_dir / "08_archives" / f"{role}_archive.json", archives[role])

    result["required_alternatives"] = 2 * len(ROLE_ORDER)
    result["valid_alternatives"] = sum(
        alternative["valid"]
        for role_result in result["roles"].values()
        for alternative in role_result["alternatives"]
    )
    result["passed"] = result["valid_alternatives"] == result["required_alternatives"]
    write_json(run_dir / "03_initialization" / "initialization_summary.json", result)
    return archives, result


def generate_operator_batch(
    *,
    run_dir: Path,
    relative: Path,
    role: str,
    operator: str,
    parent_bundle: dict[str, Any],
    archive: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    smoke_examples: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
    strict: bool,
    degraded_prompt_only: bool,
) -> tuple[list[Any], dict[str, Any]]:
    generations = []
    parent_chain = parent_bundle["roles"][role]["chain"]
    forbidden: set[str] = {chain_fingerprint(parent_chain)}
    valid_fingerprints: list[str] = []
    for candidate_index in (1, 2, 3):
        candidate_relative = relative / f"candidate_{candidate_index:02d}"
        smoke = make_smoke_check(
            run_dir=run_dir,
            relative_dir=candidate_relative,
            base_bundle=parent_bundle,
            role=role,
            smoke_examples=smoke_examples,
            llm=llm,
            workers=workers,
        )
        generation = generate_candidate(
            llm,
            role,
            operator,
            parent_chain,
            [item["chain"] for item in archive[-8:]],
            failures,
            candidate_index,
            smoke,
            strict=strict,
            degraded_prompt_only=degraded_prompt_only,
            forbidden_fingerprints=forbidden,
        )
        save_generation(run_dir / candidate_relative, generation)
        generations.append(generation)
        if generation.valid and generation.chain is not None:
            valid_fingerprints.append(chain_fingerprint(generation.chain))
    valid_count = sum(generation.valid for generation in generations)
    summary = {
        "role": role,
        "operator": operator,
        "strict": strict,
        "degraded_prompt_only": degraded_prompt_only,
        "generated": len(generations),
        "valid_and_executable": valid_count,
        "qualification_rate": valid_count / len(generations),
        "passed_80_percent": valid_count / len(generations) >= 0.8,
        "unique_chain_count": len(set(valid_fingerprints)),
        "duplicate_valid_candidate_count": len(valid_fingerprints) - len(set(valid_fingerprints)),
        "candidate_artifacts": [
            str(relative / f"candidate_{index:02d}") for index in (1, 2, 3)
        ],
    }
    write_json(run_dir / relative / "batch_summary.json", summary)
    return generations, summary


def run_operator_qualification(
    *,
    run_dir: Path,
    bare_bundle: dict[str, Any],
    archives: dict[str, list[dict[str, Any]]],
    baseline_records: list[dict[str, Any]],
    smoke_examples: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {"roles": {}}
    selected_batches: list[dict[str, Any]] = []
    for role in ROLE_ORDER:
        failures = build_failure_samples(role, baseline_records)
        write_json(run_dir / "04_operator_qualification" / role / "failure_samples.json", failures)
        result["roles"][role] = {}
        for operator in OPERATORS:
            attempts = []
            relative = Path("04_operator_qualification") / role / operator / "batch_01"
            _, summary = generate_operator_batch(
                run_dir=run_dir,
                relative=relative,
                role=role,
                operator=operator,
                parent_bundle=bare_bundle,
                archive=archives[role],
                failures=failures,
                smoke_examples=smoke_examples,
                llm=llm,
                workers=workers,
                strict=False,
                degraded_prompt_only=False,
            )
            attempts.append(summary)
            if not summary["passed_80_percent"]:
                relative = Path("04_operator_qualification") / role / operator / "batch_02_strict"
                _, summary = generate_operator_batch(
                    run_dir=run_dir,
                    relative=relative,
                    role=role,
                    operator=operator,
                    parent_bundle=bare_bundle,
                    archive=archives[role],
                    failures=failures,
                    smoke_examples=smoke_examples,
                    llm=llm,
                    workers=workers,
                    strict=True,
                    degraded_prompt_only=False,
                )
                attempts.append(summary)
            if not summary["passed_80_percent"] and operator == "direct_mutation":
                relative = (
                    Path("04_operator_qualification")
                    / role
                    / operator
                    / "batch_03_prompt_only_fallback"
                )
                _, summary = generate_operator_batch(
                    run_dir=run_dir,
                    relative=relative,
                    role=role,
                    operator=operator,
                    parent_bundle=bare_bundle,
                    archive=archives[role],
                    failures=failures,
                    smoke_examples=smoke_examples,
                    llm=llm,
                    workers=workers,
                    strict=True,
                    degraded_prompt_only=True,
                )
                attempts.append(summary)
            selected = copy.deepcopy(summary)
            selected["batches_run"] = len(attempts)
            selected["all_batches"] = attempts
            result["roles"][role][operator] = selected
            selected_batches.append(selected)

    result["by_operator"] = {}
    result["threshold_scope"] = "operator aggregate across five roles (15 candidates/operator)"
    for operator in OPERATORS:
        batches = [item for item in selected_batches if item["operator"] == operator]
        generated = sum(item["generated"] for item in batches)
        valid = sum(item["valid_and_executable"] for item in batches)
        result["by_operator"][operator] = {
            "generated": generated,
            "valid_and_executable": valid,
            "qualification_rate": valid / generated,
            "passed_80_percent": valid / generated >= 0.8,
            "all_role_cells_passed": all(item["passed_80_percent"] for item in batches),
            "prompt_only_fallback_used": any(item["degraded_prompt_only"] for item in batches),
            "sum_role_unique_chain_count": sum(item["unique_chain_count"] for item in batches),
            "duplicate_valid_candidate_count": sum(
                item["duplicate_valid_candidate_count"] for item in batches
            ),
        }
    result["passed"] = all(
        item["passed_80_percent"] for item in result["by_operator"].values()
    )
    write_json(
        run_dir / "04_operator_qualification" / "operator_qualification_summary.json",
        result,
    )
    return result


def run_probe(
    *,
    run_dir: Path,
    bare_bundle: dict[str, Any],
    archives: dict[str, list[dict[str, Any]]],
    baseline_records: list[dict[str, Any]],
    baseline_summary: dict[str, Any],
    qualification: dict[str, Any],
    dev_examples: list[dict[str, Any]],
    smoke_examples: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
    progress_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    active_bundle = copy.deepcopy(bare_bundle)
    current_records = baseline_records
    current_f1 = float(baseline_summary["answer_f1"])
    initial_f1 = current_f1
    steps = []

    for step_index, role in enumerate(ROLE_ORDER, start=1):
        step_dir = Path("05_headroom_probe") / f"step_{step_index:02d}_{role}"
        failures = build_failure_samples(role, current_records)
        write_json(run_dir / step_dir / "failure_samples.json", failures)
        candidates = []
        forbidden: set[str] = {
            chain_fingerprint(active_bundle["roles"][role]["chain"]),
        }
        probe_candidates = [
            ("direct_mutation", 1, "direct_variant_1"),
            ("direct_mutation", 2, "direct_variant_2"),
            ("crossover", 3, "crossover"),
        ]
        for candidate_slot, (operator, recipe_index, variant_name) in enumerate(
            probe_candidates, start=1
        ):
            degraded_prompt_only = (
                operator == "direct_mutation"
                and qualification["roles"][role][operator]["degraded_prompt_only"]
            )
            candidate_relative = step_dir / f"candidate_{candidate_slot:02d}_{variant_name}"
            smoke = make_smoke_check(
                run_dir=run_dir,
                relative_dir=candidate_relative,
                base_bundle=active_bundle,
                role=role,
                smoke_examples=smoke_examples,
                llm=llm,
                workers=workers,
            )
            generation = generate_candidate(
                llm,
                role,
                operator,
                active_bundle["roles"][role]["chain"],
                [item["chain"] for item in archives[role][-8:]],
                failures,
                recipe_index,
                smoke,
                degraded_prompt_only=degraded_prompt_only,
                forbidden_fingerprints=forbidden,
            )
            directory = run_dir / candidate_relative
            save_generation(directory, generation)
            candidate: dict[str, Any] = {
                "operator": operator,
                "variant": variant_name,
                "valid": generation.valid,
                "generation_attempts": len(generation.attempts),
                "degraded_prompt_only": degraded_prompt_only,
                "dev_f1": None,
                "gain_vs_step_baseline": None,
                "artifact": str(candidate_relative),
                "chain": generation.chain,
                "chain_fingerprint": (
                    chain_fingerprint(generation.chain) if generation.chain is not None else None
                ),
                "records": None,
            }
            if generation.valid and generation.chain is not None:
                candidate_bundle = replace_role_chain(active_bundle, role, generation.chain)
                records, summary = evaluate_bundle(
                    candidate_bundle,
                    dev_examples,
                    llm,
                    workers,
                    f"probe:step={step_index}:role={role}:operator={operator}",
                    progress_path,
                )
                save_evaluation(directory / "dev20_evaluation", records, summary)
                candidate["dev_f1"] = summary["answer_f1"]
                candidate["gain_vs_step_baseline"] = summary["answer_f1"] - current_f1
                candidate["records"] = records
            candidates.append(candidate)

        valid_candidates = [item for item in candidates if item["dev_f1"] is not None]
        best = max(
            valid_candidates,
            key=lambda item: (item["dev_f1"], -OPERATORS.index(item["operator"])),
        ) if valid_candidates else None
        accepted = best is not None and float(best["dev_f1"]) >= current_f1
        before = current_f1
        accepted_operator = None
        accepted_variant = None
        if accepted and best is not None:
            accepted_operator = best["operator"]
            accepted_variant = best["variant"]
            assert best["chain"] is not None and best["records"] is not None
            active_bundle = replace_role_chain(active_bundle, role, best["chain"])
            active_bundle["version"] = f"gate1-probe-after-{role}"
            current_records = best["records"]
            current_f1 = float(best["dev_f1"])
            archives[role].append(
                {
                    "archive_id": f"{role}_probe_accepted_{accepted_variant}",
                    "source": "headroom_probe",
                    "dev_f1": current_f1,
                    "chain": best["chain"],
                    "fingerprint": chain_fingerprint(best["chain"]),
                    "structural_signature": structural_signature(best["chain"]),
                }
            )
            archives[role] = archives[role][-8:]

        public_candidates = [
            {key: value for key, value in item.items() if key not in {"chain", "records"}}
            for item in candidates
        ]
        step_record = {
            "step": step_index,
            "role": role,
            "baseline_dev_f1": before,
            "candidates": public_candidates,
            "positive_candidate_exists": any(
                item["gain_vs_step_baseline"] is not None
                and item["gain_vs_step_baseline"] > 0
                for item in candidates
            ),
            "accepted": accepted,
            "accepted_operator": accepted_operator,
            "accepted_variant": accepted_variant,
            "accepted_dev_f1": current_f1 if accepted else before,
            "accepted_gain": current_f1 - before if accepted else 0.0,
        }
        steps.append(step_record)
        write_json(run_dir / step_dir / "step_summary.json", step_record)
        write_json(run_dir / step_dir / "active_workflows_after_step.json", active_bundle)
        write_json(run_dir / "08_archives" / f"{role}_archive.json", archives[role])

    positive_roles = sum(step["positive_candidate_exists"] for step in steps)
    cumulative_gain = current_f1 - initial_f1
    if positive_roles >= 3 and cumulative_gain >= 0.02:
        light = "green"
    elif positive_roles == 0:
        light = "red"
    else:
        light = "yellow"
    summary = {
        "role_order": ROLE_ORDER,
        "initial_dev_f1": initial_f1,
        "final_dev_f1": current_f1,
        "cumulative_accepted_gain": cumulative_gain,
        "sum_of_step_accepted_gains": sum(step["accepted_gain"] for step in steps),
        "roles_with_positive_candidate": positive_roles,
        "steps": steps,
        "headroom_light": light,
        "interpretation": {
            "green": "at least 3 roles positive and cumulative gain >= 0.02",
            "yellow": "some headroom, but expected arm separation may be hard to detect",
            "red": "no role produced any positive candidate; stop before three-arm runs",
        }[light],
        "paper_claim_allowed": False,
        "use": ["feasibility gate", "greedy initial delta-hat warmup"],
    }
    write_json(run_dir / "05_headroom_probe" / "probe_summary.json", summary)
    write_json(run_dir / "06_final_active_workflows.json", active_bundle)
    return active_bundle, current_records, summary


def run_final_replay(
    *,
    run_dir: Path,
    active_bundle: dict[str, Any],
    final_records: list[dict[str, Any]],
    dev_examples: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
) -> dict[str, Any]:
    reference_dir = run_dir / "05_headroom_probe" / "final_reference"
    save_evaluation(
        reference_dir,
        final_records,
        {"label": "probe-final-reference", "n": len(final_records), "answer_f1": mean_f1(final_records)},
    )
    replay_dir = run_dir / "07_final_dev_cache_replay"
    replay_records, replay_summary = evaluate_bundle(
        active_bundle,
        dev_examples,
        llm,
        workers,
        "gate1:final-dev-cache-replay",
    )
    save_evaluation(replay_dir, replay_records, replay_summary)
    reference_predictions = reference_dir / "predictions.json"
    replay_predictions = replay_dir / "predictions.json"
    verification = {
        "reference_sha256": sha256_file(reference_predictions),
        "replay_sha256": sha256_file(replay_predictions),
        "byte_identical": reference_predictions.read_bytes() == replay_predictions.read_bytes(),
        "real_calls": replay_summary["llm_stats_delta"]["calls"],
        "cache_hits": replay_summary["llm_stats_delta"]["cache_hits"],
        "zero_real_calls": replay_summary["llm_stats_delta"]["calls"] == 0,
        "same_f1": abs(replay_summary["answer_f1"] - mean_f1(final_records)) < 1e-15,
    }
    verification["passed"] = (
        verification["byte_identical"]
        and verification["zero_real_calls"]
        and verification["same_f1"]
        and replay_summary["error_count"] == 0
    )
    write_json(replay_dir / "cache_replay_verification.json", verification)
    return {"evaluation": replay_summary, "verification": verification}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate0-data", type=Path, default=Path("data/splits/gate0_100.json"))
    parser.add_argument("--dev-data", type=Path, default=Path("data/splits/dev_seed0_20.json"))
    parser.add_argument(
        "--workflow",
        type=Path,
        default=Path("roles/bare/gate1_bare_executable_workflows.json"),
    )
    parser.add_argument(
        "--reference-predictions",
        type=Path,
        default=Path(
            "results/gate0_baseline/predictions.json"
        ),
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--run-name", default="")
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        raise ValueError("workers must be between 1 and 12")

    gate0_examples = load_json(args.gate0_data)
    dev_examples = load_json(args.dev_data)
    bare_bundle = load_json(args.workflow)
    validate_bundle(bare_bundle)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = args.run_name or f"gate1_chain_operators_headroom_devseed0_{timestamp}"
    run_dir = Path("results") / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    progress_path = Path("logs") / f"{run_name}_progress.jsonl"
    usage_path = Path("logs") / f"{run_name}_llm_usage.jsonl"
    write_json(run_dir / "00_primitive_registry.json", primitive_catalog())
    config = {
        "experiment": "operator qualification",
        "run_name": run_name,
        "timestamp_utc": timestamp,
        "gate0_data": str(args.gate0_data),
        "gate0_data_sha256": sha256_file(args.gate0_data),
        "dev_data": str(args.dev_data),
        "dev_data_sha256": sha256_file(args.dev_data),
        "workflow": str(args.workflow),
        "workflow_sha256": sha256_file(args.workflow),
        "reference_predictions": str(args.reference_predictions),
        "model": args.model,
        "base_url": args.base_url,
        "temperature": 0.0,
        "enable_thinking": False,
        "workers": args.workers,
        "resource_guards": {
            "role_llm_calls_per_question": MAX_ROLE_LLM_CALLS,
            "pipeline_wall_seconds_per_question": MAX_PIPELINE_SECONDS,
            "chain_nodes": MAX_CHAIN_NODES,
        },
        "operator_candidate_order": OPERATORS,
        "probe_candidate_layout": [
            "direct_mutation:recipe_1",
            "direct_mutation:recipe_2",
            "crossover:recipe_3",
        ],
        "probe_role_order": ROLE_ORDER,
        "heldout_used": False,
    }
    write_json(run_dir / "config.json", config)

    llm = LLMClient(
        model=args.model,
        api_key="EMPTY",
        base_url=args.base_url,
        cache_dir=Path("cache") / "qwen35_4b_nothink",
        usage_log=usage_path,
        temperature=0.0,
        max_tokens=6144,
        timeout=90.0,
        max_retries=3,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    started = time.perf_counter()
    regression = run_regression(
        run_dir=run_dir,
        bundle=bare_bundle,
        examples=gate0_examples,
        reference_predictions=args.reference_predictions,
        llm=llm,
        workers=args.workers,
        progress_path=progress_path,
    )
    if not regression["verification"]["passed"]:
        write_json(run_dir / "summary.json", {"config": config, "interpreter_regression": regression})
        raise RuntimeError("interpreter regression failed")

    baseline_records, baseline_summary = evaluate_bundle(
        bare_bundle,
        dev_examples,
        llm,
        args.workers,
        "gate1:bare-dev20-baseline",
        progress_path,
    )
    save_evaluation(run_dir / "02_bare_dev20_baseline", baseline_records, baseline_summary)
    archives, initialization = run_initialization(
        run_dir=run_dir,
        bare_bundle=bare_bundle,
        baseline_summary=baseline_summary,
        dev_examples=dev_examples,
        smoke_examples=dev_examples[:3],
        llm=llm,
        workers=args.workers,
        progress_path=progress_path,
    )

    qualification = run_operator_qualification(
        run_dir=run_dir,
        bare_bundle=bare_bundle,
        archives=archives,
        baseline_records=baseline_records,
        smoke_examples=dev_examples[:3],
        llm=llm,
        workers=args.workers,
    )

    active_bundle, final_records, probe = run_probe(
        run_dir=run_dir,
        bare_bundle=bare_bundle,
        archives=archives,
        baseline_records=baseline_records,
        baseline_summary=baseline_summary,
        qualification=qualification,
        dev_examples=dev_examples,
        smoke_examples=dev_examples[:3],
        llm=llm,
        workers=args.workers,
        progress_path=progress_path,
    )

    replay = run_final_replay(
        run_dir=run_dir,
        active_bundle=active_bundle,
        final_records=final_records,
        dev_examples=dev_examples,
        llm=llm,
        workers=args.workers,
    )
    summary = {
        "experiment": config["experiment"],
        "run_name": run_name,
        "timestamp_utc": timestamp,
        "config": config,
        "interpreter_regression": regression,
        "bare_dev20_baseline": baseline_summary,
        "initialization": initialization,
        "operator_qualification": qualification,
        "headroom_probe": probe,
        "final_cache_replay": replay,
        "llm_stats_total": llm.stats(),
        "wall_seconds": time.perf_counter() - started,
        "gate_decision": {
            "interpreter_pass": regression["verification"]["passed"],
            "initialization_pass": initialization["passed"],
            "operator_pass": qualification["passed"],
            "cache_replay_pass": replay["verification"]["passed"],
            "headroom_light": probe["headroom_light"],
        },
    }
    summary["gate_decision"]["gate1_pass"] = (
        summary["gate_decision"]["interpreter_pass"]
        and summary["gate_decision"]["initialization_pass"]
        and summary["gate_decision"]["operator_pass"]
        and summary["gate_decision"]["cache_replay_pass"]
        and summary["gate_decision"]["headroom_light"] != "red"
    )
    write_json(run_dir / "summary.json", summary)
    print(f"qualification finished: {run_dir}")


if __name__ == "__main__":
    main()
