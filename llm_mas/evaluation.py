from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from workflow import ChainPipeline, ResourceLimitError
from metrics import answer_metrics
from client import LLMClient


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(probability * len(ordered)) - 1))
    return ordered[index]


def evaluate_bundle(
    bundle: dict[str, Any],
    examples: list[dict[str, Any]],
    llm: LLMClient,
    workers: int,
    label: str,
    progress_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not 1 <= workers <= 12:
        raise ValueError("workers must be between 1 and 12")
    pipeline = ChainPipeline(llm, bundle)
    records: list[dict[str, Any]] = []
    append_lock = threading.Lock()
    stats_before = llm.stats()
    run_started = time.perf_counter()

    def evaluate(example: dict[str, Any]) -> dict[str, Any]:
        item_started = time.perf_counter()
        try:
            result = pipeline.run(example)
            return {
                **result.to_dict(),
                "question": example["question"],
                "gold_answer": example["answer"],
                "question_type": example.get("type"),
                "supporting_facts": example.get("supporting_facts", []),
                "answer_metrics": answer_metrics(result.prediction, str(example["answer"])),
                "timeout": False,
                "resource_guard": None,
                "error": None,
            }
        except Exception as exc:
            is_timeout = isinstance(exc, ResourceLimitError) and exc.guard == "pipeline_wall_seconds"
            return {
                "question_id": str(example.get("_id", "")),
                "question": example.get("question", ""),
                "gold_answer": example.get("answer", ""),
                "question_type": example.get("type"),
                "supporting_facts": example.get("supporting_facts", []),
                "prediction": "",
                "selected_titles": [],
                "selector_title_recall": 0.0,
                "latency_seconds": time.perf_counter() - item_started,
                "trace": {},
                "answer_metrics": {
                    "em": 0.0,
                    "f1": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                },
                "timeout": is_timeout,
                "resource_guard": exc.guard if isinstance(exc, ResourceLimitError) else None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(evaluate, example): example for example in examples}
        for completed, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            records.append(record)
            if progress_path is not None:
                progress = {
                    "label": label,
                    "completed": completed,
                    "total": len(examples),
                    "question_id": record["question_id"],
                    "prediction": record["prediction"],
                    "f1": record["answer_metrics"]["f1"],
                    "latency_seconds": record["latency_seconds"],
                    "timeout": record["timeout"],
                    "error": record["error"],
                    "timestamp": time.time(),
                }
                with append_lock:
                    progress_path.parent.mkdir(parents=True, exist_ok=True)
                    with progress_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(progress, ensure_ascii=False) + "\n")

    records.sort(key=lambda item: item["question_id"])
    stats_after = llm.stats()
    f1_values = [float(item["answer_metrics"]["f1"]) for item in records]
    em_values = [float(item["answer_metrics"]["em"]) for item in records]
    latencies = [float(item["latency_seconds"]) for item in records]
    recalls = [float(item["selector_title_recall"]) for item in records]
    summary = {
        "label": label,
        "n": len(records),
        "answer_em": statistics.fmean(em_values) if em_values else 0.0,
        "answer_f1": statistics.fmean(f1_values) if f1_values else 0.0,
        "selector_title_recall": statistics.fmean(recalls) if recalls else 0.0,
        "error_count": sum(item["error"] is not None for item in records),
        "timeout_count": sum(bool(item["timeout"]) for item in records),
        "resource_guard_count": sum(item["resource_guard"] is not None for item in records),
        "mean_question_latency_seconds": statistics.fmean(latencies) if latencies else 0.0,
        "p95_question_latency_seconds": percentile(latencies, 0.95),
        "wall_seconds": time.perf_counter() - run_started,
        "llm_stats_delta": {
            key: stats_after[key] - stats_before[key]
            for key in ("calls", "cache_hits", "prompt_tokens", "completion_tokens")
        },
    }
    return records, summary


def save_evaluation(directory: Path, records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "per_question_results.json", records)
    write_json(
        directory / "predictions.json",
        {item["question_id"]: item["prediction"] for item in records},
    )
    write_json(directory / "summary.json", summary)
