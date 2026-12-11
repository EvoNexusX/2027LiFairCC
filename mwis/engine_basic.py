from __future__ import annotations

import json
from pathlib import Path
import time

from graph import MWISGraph


def graph_to_payload(graph: MWISGraph) -> dict[str, object]:
    return {
        "instance_id": graph.instance_id,
        "family": graph.family,
        "weights": graph.weights,
        "adjacency": graph.adjacency,
        "communities": graph.communities,
        "k": graph.k,
        "gates": graph.gates,
        "gate_victims": graph.gate_victims,
        "gate_targets": graph.gate_targets,
        "boundary_fillers": graph.boundary_fillers,
        "affected_communities": graph.affected_communities,
        "metadata": graph.metadata,
    }


def graph_from_payload(payload: dict[str, object]) -> MWISGraph:
    return MWISGraph(
        instance_id=str(payload["instance_id"]),
        family=str(payload["family"]),
        weights=tuple(map(float, payload["weights"])),
        adjacency=tuple(map(int, payload["adjacency"])),
        communities=tuple(map(int, payload["communities"])),
        k=int(payload["k"]),
        gates=tuple(map(int, payload["gates"])),
        gate_victims=tuple(map(int, payload["gate_victims"])),
        gate_targets=tuple(
            tuple(map(int, values)) for values in payload["gate_targets"]
        ),
        boundary_fillers=tuple(map(int, payload["boundary_fillers"])),
        affected_communities=tuple(
            tuple(map(int, values)) for values in payload["affected_communities"]
        ),
        metadata=dict(payload["metadata"]),
    )


def write_graph(path: Path, graph: MWISGraph) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{time.time_ns()}.tmp")
    temporary.write_text(json.dumps(graph_to_payload(graph)), encoding="utf-8")
    temporary.replace(path)


def read_graph(path: Path) -> MWISGraph:
    return graph_from_payload(json.loads(path.read_text()))
