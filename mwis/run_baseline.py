from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

from blackbox_search import run_search
from engine_basic import read_graph
from order_portfolio import run_gated_order, run_multistart_greedy

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "results/baseline"

FIELDS = (
    "family",
    "source_subfamily",
    "instance_id",
    "seed",
    "n",
    "k",
    "greedy_score",
    "balanced_score",
    "multistart_score",
    "order_score",
    "order_triggered",
    "order_branch_score",
    "shadow_score",
    "evaluations",
)


def _safe(value: object) -> str:
    return "".join(
        character if character.isalnum() or character in "-._" else "-"
        for character in str(value)
    )


def _write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    values = list(rows)
    if not values:
        raise ValueError(f"no rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(values)


def _load_manifest(path: Path) -> dict[str, object]:
    frozen = json.loads(path.read_text(encoding="utf-8"))
    for field in ("instances", "search_seeds", "total_budget"):
        if field not in frozen:
            raise SystemExit(f"manifest is missing {field}: {path}")
    return frozen


def _cell(task: tuple[dict[str, object], int, int]) -> dict[str, object]:
    instance, seed, total_budget = task
    graph = read_graph(HERE / str(instance["graph_path"]))
    greedy = run_search(graph, seed, total_budget, "greedy", 0.0)
    balanced = run_search(graph, seed, total_budget, "balanced", 0.0)
    multistart = run_multistart_greedy(graph, seed, total_budget)
    order = run_gated_order(graph, seed, total_budget)
    return {
        "family": instance["family"],
        "source_subfamily": instance.get("source_subfamily", ""),
        "instance_id": instance["instance_id"],
        "seed": seed,
        "n": graph.n,
        "k": graph.k,
        "greedy_score": float(greedy["final_score"]),
        "balanced_score": float(balanced["final_score"]),
        "multistart_score": float(multistart["final_score"]),
        "order_score": float(order["final_score"]),
        "order_triggered": bool(order["triggered"]),
        "order_branch_score": float(order["order_branch_score"]),
        "shadow_score": float(order["greedy_shadow_score"]),
        "evaluations": int(order["evaluations"]),
    }


def _cell_name(instance_id: object, seed: int) -> str:
    return f"{_safe(instance_id)}-seed-{seed}.json"


def _tasks(
    frozen: dict[str, object], shard_index: int, shard_count: int
) -> list[tuple[dict[str, object], int, int]]:
    budget = int(frozen["total_budget"])
    tasks = [
        (instance, int(seed), budget)
        for instance in frozen["instances"]
        for seed in frozen["search_seeds"]
    ]
    return [task for index, task in enumerate(tasks) if index % shard_count == shard_index]


def command_run(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    frozen = _load_manifest(args.manifest.resolve())
    cache = output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    tasks = _tasks(frozen, args.shard_index, args.shard_count)
    pending = [
        task
        for task in tasks
        if not (cache / _cell_name(task[0]["instance_id"], task[1])).exists()
    ]

    def store(row: dict[str, object]) -> None:
        path = cache / _cell_name(row["instance_id"], int(row["seed"]))
        path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.workers <= 1:
        for index, task in enumerate(pending, start=1):
            store(_cell(task))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_cell, task) for task in pending]
            for index, future in enumerate(as_completed(futures), start=1):
                store(future.result())

    if args.shard_count > 1:
        print("shard complete; run collect once every shard has finished", flush=True)
        return
    command_collect(args)


def command_collect(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    frozen = _load_manifest(args.manifest.resolve())
    cache = output / "cache"
    expected = len(frozen["instances"]) * len(frozen["search_seeds"])
    rows: list[dict[str, object]] = []
    for instance in frozen["instances"]:
        for seed in frozen["search_seeds"]:
            path = cache / _cell_name(instance["instance_id"], int(seed))
            if not path.exists():
                raise SystemExit(f"baseline cell missing: {path.name}")
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    if len(rows) != expected:
        raise SystemExit(f"baseline incomplete: {len(rows)}/{expected}")
    _write_csv(output / "baseline_raw.csv", rows)
    triggered = sum(bool(row["order_triggered"]) for row in rows)
    print(f"finished: {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, function in (("run", command_run), ("collect", command_collect)):
        command = subparsers.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
        if name == "run":
            command.add_argument("--workers", type=int, default=1)
            command.add_argument("--shard-index", type=int, default=0)
            command.add_argument("--shard-count", type=int, default=1)
        command.set_defaults(function=function)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if getattr(args, "workers", 1) <= 0:
        raise SystemExit("workers must be positive")
    if getattr(args, "shard_count", 1) <= 0:
        raise SystemExit("shard-count must be positive")
    args.function(args)


if __name__ == "__main__":
    main()
