from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Sequence, TextIO

import networkx as nx

from engine_basic import write_graph
from graph import MWISGraph, _bits, _seed, screen_natural_gates

HERE = Path(__file__).resolve().parent
DEFAULT_SOURCES = HERE / "sources"
DEFAULT_OUTPUT = HERE / "results" / "instances"

GRAPH_SEED = 0
GATE_MULTIPLIER = 1.25
SEARCH_SEEDS = tuple(range(700, 710))
TOTAL_BUDGET = 30_000

DIMACS_WEIGHT_MODULUS = 200
FAMILY_COUNTS = {"wdp": 30, "kidney": 79, "dimacs-weighted": 77}


def _open_text(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open(encoding="utf-8", errors="replace")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _safe(value: object) -> str:
    return "".join(
        character if character.isalnum() or character in "-._" else "-"
        for character in str(value)
    )


def _cats_header(path: Path) -> int:
    bids = None
    with _open_text(path) as handle:
        for raw in handle:
            parts = raw.split()
            if len(parts) == 2 and parts[0] == "bids":
                bids = int(parts[1])
            elif len(parts) == 2 and parts[0] == "dummy":
                break
    if bids is None:
        raise ValueError(f"invalid CATS header: {path}")
    return bids


def _read_cats(path: Path) -> tuple[int, tuple[int, ...], tuple[float, ...]]:
    declared = _cats_header(path)
    rows: list[tuple[int, float, tuple[int, ...]]] = []
    with _open_text(path) as handle:
        after_header = False
        for raw in handle:
            parts = raw.split()
            if len(parts) == 2 and parts[0] == "dummy":
                after_header = True
                continue
            if not after_header or not parts or parts[0].startswith("%"):
                continue
            if parts[-1] != "#" or len(parts) < 4:
                raise ValueError(f"invalid CATS bid row in {path}: {raw.rstrip()}")
            rows.append(
                (int(parts[0]), float(parts[1]), tuple(int(v) for v in parts[2:-1]))
            )
    if len(rows) != declared:
        raise ValueError(f"CATS bid count drift: {path} {len(rows)}/{declared}")
    rows.sort()
    if [row[0] for row in rows] != list(range(declared)):
        raise ValueError(f"CATS bid ids are not contiguous: {path}")

    adjacency = [0] * declared
    weights = [0.0] * declared
    by_good: dict[int, list[int]] = {}
    for vertex, weight, goods in rows:
        if weight <= 0.0:
            raise ValueError(f"non-positive CATS weight: {path}")
        weights[vertex] = weight
        for good in goods:
            by_good.setdefault(good, []).append(vertex)
    for vertices in by_good.values():
        mask = sum(1 << vertex for vertex in vertices)
        for vertex in vertices:
            adjacency[vertex] |= mask & ~(1 << vertex)
    return declared, tuple(adjacency), tuple(weights)


def _read_dimacs(path: Path) -> tuple[int, tuple[int, ...], tuple[float, ...]]:
    n = 0
    edges: list[tuple[int, int]] = []
    weights: dict[int, float] = {}
    with _open_text(path) as handle:
        for raw in handle:
            parts = raw.split()
            if not parts or parts[0] in {"c", "#"}:
                continue
            if parts[0] == "p":
                n = int(parts[2])
            elif parts[0] == "e":
                left, right = int(parts[1]) - 1, int(parts[2]) - 1
                if left != right:
                    edges.append((left, right))
            elif parts[0] in {"n", "v"}:
                weights[int(parts[1]) - 1] = float(parts[2])
    if n <= 0:
        raise ValueError(f"empty graph: {path}")
    adjacency = [0] * n
    for left, right in edges:
        adjacency[left] |= 1 << right
        adjacency[right] |= 1 << left
    return n, tuple(adjacency), tuple(weights.get(v, 1.0) for v in range(n))


def _standard_weights(n: int) -> tuple[float, ...]:
    return tuple(float((index % DIMACS_WEIGHT_MODULUS) + 1) for index in range(n))


def _complement(n: int, adjacency: Sequence[int]) -> tuple[int, ...]:
    full = (1 << n) - 1
    return tuple(
        (full & ~(1 << vertex)) & ~neighbors
        for vertex, neighbors in enumerate(adjacency)
    )


def _load_source(entry: dict[str, object]) -> tuple[int, tuple[int, ...], tuple[float, ...]]:
    path = Path(str(entry["source"]))
    if entry["family"] == "wdp":
        return _read_cats(path)
    n, adjacency, weights = _read_dimacs(path)
    if entry["family"] == "dimacs-weighted":
        weights = _standard_weights(n)
    return n, _complement(n, adjacency), weights


def _partition(
    entry: dict[str, object],
    n: int,
    adjacency: tuple[int, ...],
    weights: tuple[float, ...],
) -> MWISGraph:
    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(range(n))
    nx_graph.add_edges_from(
        (left, right)
        for left, neighbors in enumerate(adjacency)
        for right in _bits(neighbors)
        if left < right
    )
    raw = nx.community.louvain_communities(
        nx_graph, seed=_seed(GRAPH_SEED, str(entry["instance_id"]))
    )
    raw.sort(key=lambda values: min(values))
    communities = [0] * n
    for community, vertices in enumerate(raw):
        for vertex in vertices:
            communities[vertex] = community
    base = MWISGraph(
        instance_id=str(entry["instance_id"]),
        family=str(entry["family"]),
        weights=weights,
        adjacency=adjacency,
        communities=tuple(communities),
        k=len(raw),
        gates=(),
        gate_victims=(),
        gate_targets=(),
        boundary_fillers=(),
        affected_communities=(),
        metadata={
            "condition": "natural",
            "source": str(entry["source"]),
            "graph_seed": GRAPH_SEED,
        },
    )
    return screen_natural_gates(base)


def _screen_gates(graph: MWISGraph, multiplier: float) -> MWISGraph:
    candidates: list[tuple[float, int, int, tuple[int, ...], tuple[int, ...]]] = []
    for vertex in range(graph.n):
        neighboring = {
            graph.communities[neighbor] for neighbor in _bits(graph.adjacency[vertex])
        }
        if len(neighboring) < 2:
            continue
        for victim in sorted(neighboring):
            if victim == graph.communities[vertex]:
                continue
            local = [
                neighbor
                for neighbor in _bits(graph.adjacency[vertex])
                if graph.communities[neighbor] == victim
            ]
            if len(local) < 3:
                continue
            independent: list[int] = []
            for candidate in sorted(local, key=lambda value: -graph.weights[value]):
                if all(
                    not graph.adjacency[candidate] & (1 << other)
                    for other in independent
                ):
                    independent.append(candidate)
            target_weight = sum(graph.weights[value] for value in independent)
            max_target = max((graph.weights[v] for v in independent), default=0.0)
            if multiplier * max_target < graph.weights[vertex] < target_weight:
                affected = tuple(sorted({graph.communities[vertex], victim}))
                candidates.append(
                    (
                        target_weight / graph.weights[vertex],
                        vertex,
                        victim,
                        tuple(independent),
                        affected,
                    )
                )
    candidates.sort(reverse=True)
    chosen: list[tuple[float, int, int, tuple[int, ...], tuple[int, ...]]] = []
    used_gates: set[int] = set()
    used_victims: set[int] = set()
    for item in candidates:
        _, gate, victim, _, _ = item
        if gate in used_gates or victim in used_victims:
            continue
        chosen.append(item)
        used_gates.add(gate)
        used_victims.add(victim)
    return replace(
        graph,
        gates=tuple(item[1] for item in chosen),
        gate_victims=tuple(item[2] for item in chosen),
        gate_targets=tuple(item[3] for item in chosen),
        affected_communities=tuple(item[4] for item in chosen),
        metadata={**graph.metadata, "gate_multiplier": multiplier},
    )


def _gate_is_defensible(graph: MWISGraph, gate_index: int) -> bool:
    gate = graph.gates[gate_index]
    defence = tuple(graph.gate_targets[gate_index])
    defence_mask = sum(1 << vertex for vertex in defence)
    defence_value = sum(graph.weights[vertex] for vertex in defence)
    theta = graph.weights[gate]
    exposure = defence_value - theta
    if exposure <= 1e-12:
        return False
    max_break_gain = 0.0
    breaking_moves = 0
    for vertex in range(graph.n):
        if defence_mask & (1 << vertex):
            continue
        removed = defence_mask & graph.adjacency[vertex]
        if not removed:
            continue
        removed_weight = sum(graph.weights[value] for value in _bits(removed))
        delta = graph.weights[vertex] - removed_weight
        if delta > 1e-12 and defence_value - removed_weight < theta - 1e-12:
            breaking_moves += 1
            max_break_gain = max(max_break_gain, delta)
    if breaking_moves == 0:
        return False
    return exposure + 1e-12 >= max(0.1 * theta, max_break_gain)


def _inventory(sources: Path) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    for path in sorted((sources / "cats").glob("*.txt")):
        entries.append(
            {
                "instance_id": f"wdp:{path.stem}",
                "family": "wdp",
                "source_subfamily": path.stem.split("-")[0],
                "dataset": "CATS",
                "source": str(path),
            }
        )
    for path in sorted((sources / "kidney").glob("*.wclq.gz")):
        entries.append(
            {
                "instance_id": f"kidney:{path.name.split('.')[0]}",
                "family": "kidney",
                "source_subfamily": "",
                "dataset": "PrefLib",
                "source": str(path),
            }
        )
    for path in sorted((sources / "dimacs").glob("*.clq")):
        entries.append(
            {
                "instance_id": f"dimacs:{path.stem}",
                "family": "dimacs-weighted",
                "source_subfamily": path.stem.rstrip("0123456789._"),
                "dataset": "DIMACS",
                "source": str(path),
            }
        )
    counts = {family: 0 for family in FAMILY_COUNTS}
    for entry in entries:
        counts[str(entry["family"])] += 1
    if counts != FAMILY_COUNTS:
        raise SystemExit(f"source inventory is {counts}, expected {FAMILY_COUNTS}")
    return entries


def _prepare(entry: dict[str, object], output: Path) -> dict[str, object]:
    n, adjacency, weights = _load_source(entry)
    graph = _screen_gates(_partition(entry, n, adjacency, weights), GATE_MULTIPLIER)
    triggered = any(
        _gate_is_defensible(graph, index) for index in range(len(graph.gates))
    )
    graph_path = output / "graphs" / f"{_safe(entry['instance_id'])}.txt"
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    write_graph(graph_path, graph)
    try:
        stored = graph_path.relative_to(HERE)
    except ValueError:
        stored = graph_path
    return {
        "instance_id": entry["instance_id"],
        "family": entry["family"],
        "source_subfamily": entry["source_subfamily"],
        "dataset": entry["dataset"],
        "graph_path": str(stored),
        "graph_sha256": _sha256(graph_path),
        "graph_seed": GRAPH_SEED,
        "n": graph.n,
        "communities": graph.k,
        "gate_count": len(graph.gates),
        "behavior_triggered": triggered,
    }


def command_build(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    entries = _inventory(args.sources.resolve())
    instances: list[dict[str, object]] = []
    for index, entry in enumerate(entries, start=1):
        instances.append(_prepare(entry, output))
    triggered = [
        row["instance_id"] for row in instances if row["behavior_triggered"]
    ]
    manifest = {
        "instances": instances,
        "triggered_instances": triggered,
        "planted_instances": [],
        "search_seeds": list(SEARCH_SEEDS),
        "total_budget": TOTAL_BUDGET,
        "graph_seed": GRAPH_SEED,
        "gate_multiplier": GATE_MULTIPLIER,
    }
    _write_json(output / "MANIFEST.json", manifest)
    print(f"finished: {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    build.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    build.set_defaults(function=command_build)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
