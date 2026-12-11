from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pipeline import (
    compact_json,
    parse_json_object,
    render_context,
    sanitize_indices,
)
from metrics import selected_title_recall
from client import LLMClient


ROLE_ORDER = ["planner", "selector", "reasoner", "verifier", "synthesizer"]
ROLE_INTERFACES = {
    "planner": ("question_loaded", "plan_ready", "plan"),
    "selector": ("plan_ready", "evidence_ready", "selected_indices"),
    "reasoner": ("evidence_ready", "candidate_answer_ready", "reasoning"),
    "verifier": ("candidate_answer_ready", "verified_answer_ready", "verification"),
    "synthesizer": ("verified_answer_ready", "answer_ready", "prediction"),
}
CHAIN_FIELDS = {"phase", "type", "action", "start_state", "end_state", "key"}
MAX_CHAIN_NODES = 20
MAX_ROLE_LLM_CALLS = 8
MAX_PIPELINE_SECONDS = 90.0
MAX_EXECUTED_NODES_PER_ROLE = 80


class ChainValidationError(ValueError):
    pass


class ResourceLimitError(RuntimeError):

    def __init__(self, guard: str, message: str) -> None:
        super().__init__(message)
        self.guard = guard


@dataclass
class ChainPipelineResult:
    question_id: str
    prediction: str
    selected_titles: list[str]
    selector_title_recall: float
    latency_seconds: float
    trace: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get_path(values: dict[str, Any], path: str, default: Any = None) -> Any:
    current: Any = values
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def _set_path(values: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    current = values
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    current[parts[-1]] = value


def _resolve(value: Any, values: dict[str, Any]) -> Any:
    if isinstance(value, dict) and set(value) == {"$ref"}:
        return copy.deepcopy(_get_path(values, str(value["$ref"])))
    if isinstance(value, dict) and set(value) == {"$strip_ref"}:
        resolved = _get_path(values, str(value["$strip_ref"]), "")
        return str(resolved).strip()
    if isinstance(value, list):
        return [_resolve(item, values) for item in value]
    if isinstance(value, dict):
        return {key: _resolve(item, values) for key, item in value.items()}
    return copy.deepcopy(value)


def _render_template(template: str, values: dict[str, Any]) -> str:
    import re

    pattern = re.compile(r"\{\{([A-Za-z0-9_.]+)\}\}")

    def replace(match: re.Match[str]) -> str:
        path = match.group(1)
        sentinel = object()
        value = _get_path(values, path, sentinel)
        if value is sentinel:
            raise KeyError(f"unresolved template variable: {path}")
        return value if isinstance(value, str) else compact_json(value)

    return pattern.sub(replace, template)


def _type_matches(value: Any, name: str) -> bool:
    expected = {
        "str": str,
        "string": str,
        "list": list,
        "array": list,
        "dict": dict,
        "object": dict,
        "bool": bool,
        "boolean": bool,
        "int": int,
        "integer": int,
        "number": (int, float),
    }.get(name)
    if expected is None:
        raise ChainValidationError(f"unknown JSON field type: {name}")
    return isinstance(value, expected)


def _condition(spec: dict[str, Any], values: dict[str, Any]) -> bool:
    if not isinstance(spec, dict) or not isinstance(spec.get("path"), str):
        raise ChainValidationError("condition must contain a string path")
    sentinel = object()
    actual = _get_path(values, spec["path"], sentinel)
    operator = spec.get("op", "truthy")
    expected = _resolve(spec.get("value"), values)
    if operator == "exists":
        return actual is not sentinel
    if operator == "truthy":
        return actual is not sentinel and bool(actual)
    if operator == "empty":
        return actual is sentinel or not bool(actual)
    if operator == "eq":
        return actual is not sentinel and actual == expected
    if operator == "ne":
        return actual is sentinel or actual != expected
    if operator == "lt":
        return actual is not sentinel and actual < expected
    if operator == "ge":
        return actual is not sentinel and actual >= expected
    if operator == "contains":
        return actual is not sentinel and expected in actual
    if operator == "len_lt":
        return (
            actual is not sentinel
            and isinstance(actual, (list, str))
            and isinstance(expected, int)
            and not isinstance(expected, bool)
            and len(actual) < expected
        )
    raise ChainValidationError(f"unsupported condition operator: {operator}")


CODE_PRIMITIVES = {
    "render_titles",
    "render_context",
    "parse_json",
    "sanitize_ids",
    "normalize_answer",
    "union",
    "set",
    "retry",
    "foreach",
    "if",
    "exit_if",
}
TOOL_PRIMITIVES = {"retrieve_context", "single_call"}


def primitive_catalog() -> dict[str, Any]:

    return {
        "code": {
            "render_titles": "args: {target}",
            "render_context": "args: {target, indices?}; indices is a context path",
            "parse_json": (
                "args: {source,target,required?:{field:type},defaults?:{field:value}}"
            ),
            "sanitize_ids": "args: {source,target}; adds selected_titles",
            "normalize_answer": "args: {source,fallback,target}",
            "union": (
                "args: {sources:[path,...],target}; ordered de-duplicating union "
                "of integer index lists"
            ),
            "set": "args: {target,value}; value may be {$ref:path}",
            "retry": (
                "args: {source,required?:{field:type},max}; bounded JSON repair of the "
                "most recent prompt"
            ),
            "foreach": (
                "args: {items,item_var,body_start_state,body_stop_state,collect,target," 
                "max_items}; executes a bounded body subchain"
            ),
            "if": "args: {condition,then_state,else_state}; condition uses path/op/value",
            "exit_if": "args: {condition}; early role exit when true",
        },
        "tool": {
            "retrieve_context": "same args as render_context; local supplied-context render",
            "single_call": (
                "args: {messages,max_tokens,output}; one LLM call followed by a fixed, "
                "role-specific minimal adapter (no retry, fallback, or evidence augmentation)"
            ),
        },
        "condition_ops": [
            "exists",
            "truthy",
            "empty",
            "eq",
            "ne",
            "lt",
            "ge",
            "contains",
            "len_lt",
        ],
        "limits": {
            "chain_nodes": MAX_CHAIN_NODES,
            "role_llm_calls_per_question": MAX_ROLE_LLM_CALLS,
            "pipeline_wall_seconds_per_question": MAX_PIPELINE_SECONDS,
        },
    }


def _primitive_name(node: dict[str, Any]) -> str | None:
    key = node.get("key")
    return str(key.get("primitive")) if isinstance(key, dict) and "primitive" in key else None


def structural_signature(chain: list[dict[str, Any]]) -> str:

    signature = []
    for node in chain:
        signature.append(
            {
                "type": node.get("type"),
                "start": node.get("start_state"),
                "end": node.get("end_state"),
                "primitive": _primitive_name(node),
            }
        )
    return compact_json(signature)


_TEMPLATE_VARIABLE = re.compile(r"\{\{([A-Za-z0-9_.]+)\}\}")
_ROLE_ENTRY_VALUES = {
    "planner": {"question", "QUESTION", "context"},
    "selector": {"question", "QUESTION", "context", "plan"},
    "reasoner": {
        "question",
        "QUESTION",
        "context",
        "plan",
        "selected_indices",
    },
    "verifier": {
        "question",
        "QUESTION",
        "context",
        "plan",
        "selected_indices",
        "reasoning",
    },
    "synthesizer": {
        "question",
        "QUESTION",
        "context",
        "plan",
        "selected_indices",
        "reasoning",
        "verification",
    },
}
_SINGLE_CALL_RENDER_VALUES = {
    "TITLES",
    "CONTEXT",
    "PLAN",
    "SELECTED_CONTEXT",
    "REASONING",
    "VERIFICATION",
}


def _path_and_parents(path: str) -> set[str]:
    parts = path.split(".")
    return {".".join(parts[:index]) for index in range(1, len(parts) + 1)}


def _literal_paths(target: str, value: Any) -> set[str]:
    paths = _path_and_parents(target)
    if not isinstance(value, dict) or set(value) in ({"$ref"}, {"$strip_ref"}):
        return paths
    for key, child in value.items():
        child_target = f"{target}.{key}"
        paths.update(_literal_paths(child_target, child))
    return paths


def _node_produced_paths(node: dict[str, Any], role: str) -> set[str]:
    key = node["key"]
    if node["type"] == "prompt":
        return _path_and_parents(key["output"])
    primitive = key["primitive"]
    args = key["args"]
    if primitive == "single_call":
        produced = _path_and_parents(args["output"])
        role_outputs = {
            "planner": {"plan", "PLAN"},
            "selector": {"selection", "selected_indices", "selected_titles"},
            "reasoner": {"reasoning", "REASONING"},
            "verifier": {"verification", "VERIFICATION"},
            "synthesizer": {"synthesis", "prediction"},
        }
        return produced | role_outputs[role]
    if primitive in {
        "render_titles",
        "render_context",
        "retrieve_context",
        "sanitize_ids",
        "normalize_answer",
        "union",
        "foreach",
    }:
        produced = _path_and_parents(str(args["target"]))
        if primitive == "sanitize_ids" or (
            primitive == "union" and args["target"] == "selected_indices"
        ):
            produced.add("selected_titles")
        return produced
    if primitive == "set":
        return _literal_paths(str(args["target"]), args.get("value"))
    if primitive == "parse_json":
        target = str(args["target"])
        produced = _path_and_parents(target)
        produced.add(target.upper())
        required = args.get("required", {})
        defaults = args.get("defaults", {})
        for field in set(required) & set(defaults):
            produced.update(_path_and_parents(f"{target}.{field}"))
        return produced
    return set()


def _node_template_references(node: dict[str, Any]) -> set[str]:
    if node["type"] == "prompt":
        messages = node["key"]["messages"]
    elif node["key"].get("primitive") == "single_call":
        messages = node["key"]["args"]["messages"]
    else:
        return set()
    return {
        match.group(1)
        for message in messages
        for match in _TEMPLATE_VARIABLE.finditer(message["content"])
    }


def validate_template_dataflow(chain: Any, role: str) -> None:

    validate_chain(chain, role)
    assert isinstance(chain, list)
    entry_state, exit_state, _ = ROLE_INTERFACES[role]
    nodes = {node["start_state"]: node for node in chain}
    successors: dict[str, set[str]] = {state: set() for state in nodes}
    predecessors: dict[str, set[str]] = {state: set() for state in nodes}
    for state, node in nodes.items():
        primitive = _primitive_name(node)
        args = node["key"].get("args", {})
        destinations = [node["end_state"]]
        if primitive == "if":
            destinations = [args["then_state"], args["else_state"]]
        elif primitive == "foreach":
            destinations.append(args["body_start_state"])
        for destination in destinations:
            if destination == exit_state:
                continue
            successors[state].add(destination)
            predecessors[destination].add(state)

    indegree = {state: len(predecessors[state]) for state in nodes}
    ready = [state for state in nodes if indegree[state] == 0]
    ordered: list[str] = []
    while ready:
        state = ready.pop(0)
        ordered.append(state)
        for destination in successors[state]:
            indegree[destination] -= 1
            if indegree[destination] == 0:
                ready.append(destination)
    if len(ordered) != len(nodes):
        raise ChainValidationError(f"{role}: template analysis requires an acyclic graph")

    guaranteed_after: dict[str, set[str]] = {}
    for state in ordered:
        if state == entry_state:
            guaranteed_before = set(_ROLE_ENTRY_VALUES[role])
        else:
            incoming = [
                guaranteed_after[predecessor]
                for predecessor in predecessors[state]
            ]
            guaranteed_before = (
                set.intersection(*incoming) if incoming else set()
            )
        node = nodes[state]
        available = set(guaranteed_before)
        if _primitive_name(node) == "single_call":
            available.update(_SINGLE_CALL_RENDER_VALUES)
        missing = sorted(
            reference
            for reference in _node_template_references(node)
            if reference not in available
        )
        if missing:
            raise ChainValidationError(
                f"{role}: state {state} has template variables not guaranteed "
                f"on every incoming path: {missing}"
            )
        guaranteed_after[state] = (
            guaranteed_before | _node_produced_paths(node, role)
        )


def validate_chain(chain: Any, role: str) -> None:
    if role not in ROLE_INTERFACES:
        raise ChainValidationError(f"unknown role: {role}")
    if not isinstance(chain, list) or not chain:
        raise ChainValidationError(f"{role}: chain must be a non-empty list")
    if len(chain) > MAX_CHAIN_NODES:
        raise ChainValidationError(
            f"{role}: {len(chain)} nodes exceeds hard limit {MAX_CHAIN_NODES}"
        )

    entry_state, exit_state, _ = ROLE_INTERFACES[role]
    starts: dict[str, dict[str, Any]] = {}
    for index, node in enumerate(chain):
        if not isinstance(node, dict) or set(node) != CHAIN_FIELDS:
            raise ChainValidationError(
                f"{role}[{index}]: every node must have exactly {sorted(CHAIN_FIELDS)}"
            )
        for field in ("phase", "type", "action", "start_state", "end_state"):
            if not isinstance(node[field], str) or not node[field].strip():
                raise ChainValidationError(f"{role}[{index}].{field} must be non-empty")
        if node["type"] not in {"prompt", "code", "tool"}:
            raise ChainValidationError(f"{role}[{index}]: invalid node type")
        if node["start_state"] in starts:
            raise ChainValidationError(f"{role}: duplicate start_state {node['start_state']}")
        starts[node["start_state"]] = node

        key = node["key"]
        if node["type"] == "prompt":
            if not isinstance(key, dict) or set(key) != {"messages", "max_tokens", "output"}:
                raise ChainValidationError(
                    f"{role}[{index}]: prompt key needs messages/max_tokens/output"
                )
            if (
                not isinstance(key["messages"], list)
                or not key["messages"]
                or not all(
                    isinstance(message, dict)
                    and set(message) == {"role", "content"}
                    and message["role"] in {"system", "user", "assistant"}
                    and isinstance(message["content"], str)
                    for message in key["messages"]
                )
            ):
                raise ChainValidationError(f"{role}[{index}]: invalid messages template")
            if not isinstance(key["max_tokens"], int) or key["max_tokens"] <= 0:
                raise ChainValidationError(f"{role}[{index}]: invalid max_tokens")
            if not isinstance(key["output"], str) or not key["output"]:
                raise ChainValidationError(f"{role}[{index}]: invalid output variable")
        else:
            allowed = CODE_PRIMITIVES if node["type"] == "code" else TOOL_PRIMITIVES
            if (
                not isinstance(key, dict)
                or set(key) != {"primitive", "args"}
                or key.get("primitive") not in allowed
                or not isinstance(key.get("args"), dict)
            ):
                raise ChainValidationError(
                    f"{role}[{index}]: primitive must be in the {node['type']} registry"
                )
            args = key["args"]
            if key["primitive"] == "retry" and not 0 <= args.get("max", 0) <= 3:
                raise ChainValidationError(f"{role}[{index}]: retry max must be 0..3")
            if key["primitive"] == "foreach" and not 1 <= args.get("max_items", 0) <= 8:
                raise ChainValidationError(f"{role}[{index}]: foreach max_items must be 1..8")
            if key["primitive"] == "union":
                if (
                    set(args) != {"sources", "target"}
                    or not isinstance(args["sources"], list)
                    or not args["sources"]
                    or not all(
                        isinstance(source, str) and source
                        for source in args["sources"]
                    )
                    or not isinstance(args["target"], str)
                    or not args["target"]
                ):
                    raise ChainValidationError(
                        f"{role}[{index}]: union needs non-empty sources paths and target"
                    )
            if key["primitive"] == "single_call":
                if set(args) != {"messages", "max_tokens", "output"}:
                    raise ChainValidationError(
                        f"{role}[{index}]: single_call needs messages/max_tokens/output"
                    )
                if (
                    not isinstance(args["messages"], list)
                    or not args["messages"]
                    or not all(
                        isinstance(message, dict)
                        and set(message) == {"role", "content"}
                        and message["role"] in {"system", "user", "assistant"}
                        and isinstance(message["content"], str)
                        for message in args["messages"]
                    )
                ):
                    raise ChainValidationError(
                        f"{role}[{index}]: invalid single_call messages template"
                    )
                if not isinstance(args["max_tokens"], int) or args["max_tokens"] <= 0:
                    raise ChainValidationError(f"{role}[{index}]: invalid single_call max_tokens")
                if not isinstance(args["output"], str) or not args["output"]:
                    raise ChainValidationError(f"{role}[{index}]: invalid single_call output")

    if chain[0]["start_state"] != entry_state:
        raise ChainValidationError(f"{role}: entry must be {entry_state}")

    graph: dict[str, set[str]] = {state: set() for state in starts}
    terminal_seen = False
    for node in chain:
        if node["end_state"] == exit_state:
            terminal_seen = True
        elif node["end_state"] not in starts:
            raise ChainValidationError(
                f"{role}: end_state {node['end_state']} is neither declared nor terminal"
            )
        primitive = _primitive_name(node)
        destinations = [node["end_state"]]
        args = node["key"].get("args", {}) if isinstance(node["key"], dict) else {}
        if primitive == "if":
            destinations = [args.get("then_state"), args.get("else_state")]
        elif primitive == "foreach":
            destinations.append(args.get("body_start_state"))
            body_stop = args.get("body_stop_state")
            if not isinstance(body_stop, str):
                raise ChainValidationError(f"{role}: foreach needs body_stop_state")
        for destination in destinations:
            if not isinstance(destination, str):
                raise ChainValidationError(f"{role}: control destination must be a state")
            if destination == exit_state:
                terminal_seen = True
            elif destination not in starts:
                raise ChainValidationError(
                    f"{role}: state {node['start_state']} points to missing {destination}"
                )
            else:
                graph[node["start_state"]].add(destination)

    if not terminal_seen:
        raise ChainValidationError(f"{role}: no path names terminal state {exit_state}")

    reachable: set[str] = set()

    def visit(state: str, stack: set[str]) -> None:
        if state in stack:
            raise ChainValidationError(
                f"{role}: explicit graph cycle at {state}; use bounded retry/foreach"
            )
        if state in reachable:
            return
        reachable.add(state)
        for destination in graph[state]:
            visit(destination, stack | {state})

    visit(entry_state, set())
    unreachable = set(starts) - reachable
    if unreachable:
        raise ChainValidationError(f"{role}: unreachable states {sorted(unreachable)}")


def validate_bundle(bundle: Any) -> None:
    if not isinstance(bundle, dict) or not isinstance(bundle.get("roles"), dict):
        raise ChainValidationError("workflow bundle must contain roles")
    if bundle.get("role_order") != ROLE_ORDER:
        raise ChainValidationError(f"role_order must be exactly {ROLE_ORDER}")
    if bundle.get("chain_schema") != [
        "phase",
        "type",
        "action",
        "start_state",
        "end_state",
        "key",
    ]:
        raise ChainValidationError("chain_schema must preserve the six-field contract")
    if set(bundle["roles"]) != set(ROLE_ORDER):
        raise ChainValidationError("bundle must define exactly the five roles")
    for role in ROLE_ORDER:
        spec = bundle["roles"][role]
        if not isinstance(spec, dict) or set(spec) != {"chain"}:
            raise ChainValidationError(f"{role}: role spec must contain only chain")
        validate_chain(spec["chain"], role)


class ChainInterpreter:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    @staticmethod
    def _check_deadline(values: dict[str, Any]) -> None:
        if time.perf_counter() >= values["_deadline"]:
            raise ResourceLimitError("pipeline_wall_seconds", "90-second pipeline guard hit")

    def _call_prompt(
        self,
        role: str,
        key: dict[str, Any],
        values: dict[str, Any],
        tag_suffix: str,
    ) -> str:
        self._check_deadline(values)
        counts = values["_role_llm_calls"]
        counts[role] = counts.get(role, 0) + 1
        if counts[role] > MAX_ROLE_LLM_CALLS:
            raise ResourceLimitError(
                "role_llm_calls",
                f"{role} exceeded {MAX_ROLE_LLM_CALLS} logical LLM calls",
            )
        messages = [
            {"role": message["role"], "content": _render_template(message["content"], values)}
            for message in key["messages"]
        ]
        try:
            raw = self.llm.chat(
                messages,
                tag=f"gate1:role={role}:{tag_suffix}",
                max_tokens=key["max_tokens"],
                deadline=values["_deadline"],
            )
        except TimeoutError as exc:
            raise ResourceLimitError(
                "pipeline_wall_seconds", "90-second pipeline guard hit during an LLM call"
            ) from exc
        values["_last_prompt"] = {
            "messages": messages,
            "max_tokens": key["max_tokens"],
            "output": key["output"],
        }
        _set_path(values, key["output"], raw)
        return raw

    def _parse_json(self, args: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
        source = str(_get_path(values, args["source"], ""))
        parsed = parse_json_object(source)
        requirements = args.get("required", {})
        defaults = args.get("defaults", {})
        for field, type_name in requirements.items():
            if not _type_matches(parsed.get(field), type_name):
                if field in defaults:
                    parsed[field] = _resolve(defaults[field], values)
        _set_path(values, args["target"], parsed)
        values[args["target"].upper()] = compact_json(parsed)
        return parsed

    def _retry(self, role: str, args: dict[str, Any], values: dict[str, Any]) -> None:
        required = args.get("required", {})

        def valid(raw: str) -> bool:
            parsed = parse_json_object(raw)
            return all(_type_matches(parsed.get(field), name) for field, name in required.items())

        source_path = args["source"]
        raw = str(_get_path(values, source_path, ""))
        previous = values.get("_last_prompt")
        if not isinstance(previous, dict):
            raise RuntimeError("retry requires a preceding prompt node")
        for attempt in range(args.get("max", 0)):
            if valid(raw):
                return
            repair = {
                "role": "user",
                "content": (
                    "The previous response was invalid for the required JSON fields "
                    f"{compact_json(required)}. Return one corrected JSON object only. "
                    "Do not add markdown.\nPrevious response:\n" + raw
                ),
            }
            repair_key = {
                "messages": previous["messages"] + [repair],
                "max_tokens": previous["max_tokens"],
                "output": source_path,
            }
            raw = self._call_prompt(role, repair_key, values, f"repair={attempt + 1}")

    def _execute_primitive(
        self,
        role: str,
        node: dict[str, Any],
        nodes: dict[str, dict[str, Any]],
        values: dict[str, Any],
    ) -> str:
        key = node["key"]
        name = key["primitive"]
        args = key["args"]
        if name == "render_titles":
            rendered = "\n".join(
                f"P{i}: {paragraph[0]}" for i, paragraph in enumerate(values["context"])
            )
            _set_path(values, args["target"], rendered)
        elif name in {"render_context", "retrieve_context"}:
            indices = None
            if isinstance(args.get("indices"), str):
                indices = _get_path(values, args["indices"])
            _set_path(values, args["target"], render_context(values["context"], indices))
        elif name == "parse_json":
            self._parse_json(args, values)
        elif name == "sanitize_ids":
            raw = _get_path(values, args["source"])
            selected = sanitize_indices(raw, values["question"], values["context"])
            _set_path(values, args["target"], selected)
            values["selected_titles"] = [str(values["context"][index][0]) for index in selected]
        elif name == "normalize_answer":
            prediction = _get_path(values, args["source"])
            if not isinstance(prediction, str) or not prediction.strip():
                prediction = _get_path(values, args["fallback"], "")
            _set_path(values, args["target"], str(prediction).strip().strip('"').strip())
        elif name == "union":
            merged: list[int] = []
            for source in args["sources"]:
                items = _get_path(values, source, [])
                if not isinstance(items, list):
                    continue
                for item in items:
                    if (
                        isinstance(item, int)
                        and not isinstance(item, bool)
                        and item not in merged
                    ):
                        merged.append(item)
            _set_path(values, args["target"], merged)
            values[args["target"].upper()] = compact_json(merged)
            if args["target"] == "selected_indices":
                context = values.get("context", [])
                values["selected_titles"] = [
                    str(context[index][0])
                    for index in merged
                    if (
                        isinstance(context, list)
                        and 0 <= index < len(context)
                        and isinstance(context[index], (list, tuple))
                        and context[index]
                    )
                ]
        elif name == "set":
            resolved = _resolve(args.get("value"), values)
            _set_path(values, args["target"], resolved)
            values[args["target"].upper()] = (
                resolved if isinstance(resolved, str) else compact_json(resolved)
            )
        elif name == "single_call":
            values["TITLES"] = "\n".join(
                f"P{i}: {paragraph[0]}" for i, paragraph in enumerate(values["context"])
            )
            values["CONTEXT"] = render_context(values["context"])
            values["PLAN"] = compact_json(values.get("plan", {}))
            values["SELECTED_CONTEXT"] = render_context(
                values["context"], values.get("selected_indices", [])
            )
            values["REASONING"] = compact_json(values.get("reasoning", {}))
            values["VERIFICATION"] = compact_json(values.get("verification", {}))
            call_key = {
                "messages": args["messages"],
                "max_tokens": args["max_tokens"],
                "output": args["output"],
            }
            raw = self._call_prompt(role, call_key, values, node["end_state"])
            stripped = raw.strip().strip('"').strip()
            if role == "planner":
                values["plan"] = {"subquestions": [stripped]}
                values["PLAN"] = compact_json(values["plan"])
            elif role == "selector":
                selected: list[int] = []
                for matched in re.findall(r"(?<![A-Za-z0-9])P?(\d+)(?![A-Za-z0-9])", raw):
                    index = int(matched)
                    if 0 <= index < len(values["context"]) and index not in selected:
                        selected.append(index)
                values["selection"] = {"paragraph_ids": selected}
                values["selected_indices"] = selected
                values["selected_titles"] = [
                    str(values["context"][index][0]) for index in selected
                ]
            elif role == "reasoner":
                values["reasoning"] = {"provisional_answer": stripped}
                values["REASONING"] = compact_json(values["reasoning"])
            elif role == "verifier":
                values["verification"] = {"final_answer": stripped, "verdict": "pass"}
                values["VERIFICATION"] = compact_json(values["verification"])
            elif role == "synthesizer":
                values["synthesis"] = {"answer": stripped}
                values["prediction"] = stripped
        elif name == "retry":
            self._retry(role, args, values)
        elif name == "if":
            return args["then_state"] if _condition(args["condition"], values) else args["else_state"]
        elif name == "exit_if":
            if _condition(args["condition"], values):
                return "__role_exit__"
        elif name == "foreach":
            items = _get_path(values, args["items"], [])
            if not isinstance(items, list):
                items = []
            collected = []
            for item in items[: args["max_items"]]:
                values[args["item_var"]] = item
                self._run_states(
                    role,
                    nodes,
                    values,
                    args["body_start_state"],
                    args["body_stop_state"],
                )
                collected.append(copy.deepcopy(_get_path(values, args["collect"])))
            _set_path(values, args["target"], collected)
            values[args["target"].upper()] = compact_json(collected)
        else:  # pragma: no cover - validator makes this unreachable
            raise ChainValidationError(f"unknown primitive {name}")
        return node["end_state"]

    def _run_states(
        self,
        role: str,
        nodes: dict[str, dict[str, Any]],
        values: dict[str, Any],
        start_state: str,
        stop_state: str,
    ) -> str:
        state = start_state
        while state != stop_state:
            self._check_deadline(values)
            values["_executed_nodes"][role] = values["_executed_nodes"].get(role, 0) + 1
            if values["_executed_nodes"][role] > MAX_EXECUTED_NODES_PER_ROLE:
                raise ResourceLimitError("executed_nodes", f"{role} execution did not terminate")
            if state not in nodes:
                raise RuntimeError(f"{role}: no node starts at state {state}")
            node = nodes[state]
            step: dict[str, Any] = {
                "phase": node["phase"],
                "type": node["type"],
                "action": node["action"],
                "start_state": state,
                "end_state": node["end_state"],
            }
            if node["type"] == "prompt":
                raw = self._call_prompt(role, node["key"], values, node["end_state"])
                step["output"] = node["key"]["output"]
                step["raw"] = raw
                next_state = node["end_state"]
            else:
                step["primitive"] = node["key"]["primitive"]
                next_state = self._execute_primitive(role, node, nodes, values)
            values["_steps"][role].append(step)
            if next_state == "__role_exit__":
                return stop_state
            state = next_state
        return state

    def execute_role(
        self,
        role: str,
        chain: list[dict[str, Any]],
        values: dict[str, Any],
    ) -> None:
        validate_chain(chain, role)
        entry_state, exit_state, required_output = ROLE_INTERFACES[role]
        nodes = {node["start_state"]: node for node in chain}
        values["_steps"][role] = []
        self._run_states(role, nodes, values, entry_state, exit_state)
        if _get_path(values, required_output) is None:
            raise RuntimeError(f"{role} did not produce required output {required_output}")


class ChainPipeline:
    def __init__(
        self,
        llm: LLMClient,
        workflow: Path | str | dict[str, Any],
        wall_seconds: float = MAX_PIPELINE_SECONDS,
    ) -> None:
        self.llm = llm
        if isinstance(workflow, (Path, str)):
            with Path(workflow).open("r", encoding="utf-8") as handle:
                self.workflow = json.load(handle)
        else:
            self.workflow = copy.deepcopy(workflow)
        validate_bundle(self.workflow)
        self.wall_seconds = min(float(wall_seconds), MAX_PIPELINE_SECONDS)
        self.interpreter = ChainInterpreter(llm)

    def run(self, example: dict[str, Any]) -> ChainPipelineResult:
        started = time.perf_counter()
        values: dict[str, Any] = {
            "question": str(example["question"]),
            "QUESTION": str(example["question"]),
            "context": example["context"],
            "_deadline": started + self.wall_seconds,
            "_role_llm_calls": {},
            "_executed_nodes": {},
            "_steps": {},
        }
        for role in ROLE_ORDER:
            self.interpreter.execute_role(role, self.workflow["roles"][role]["chain"], values)

        selected_titles = [str(value) for value in values.get("selected_titles", [])]
        trace = {
            "workflow_version": self.workflow.get("version"),
            "planner": {
                "raw": values.get("planner_raw", ""),
                "parsed": values.get("plan", {}),
                "steps": values["_steps"]["planner"],
            },
            "selector": {
                "raw": values.get("selector_raw", ""),
                "parsed": values.get("selection", {}),
                "selected_indices": values.get("selected_indices", []),
                "steps": values["_steps"]["selector"],
            },
            "reasoner": {
                "raw": values.get("reasoner_raw", ""),
                "parsed": values.get("reasoning", {}),
                "steps": values["_steps"]["reasoner"],
            },
            "verifier": {
                "raw": values.get("verifier_raw", ""),
                "parsed": values.get("verification", {}),
                "steps": values["_steps"]["verifier"],
            },
            "synthesizer": {
                "raw": values.get("synthesizer_raw", ""),
                "parsed": values.get("synthesis", {}),
                "steps": values["_steps"]["synthesizer"],
            },
            "resource_usage": {
                "role_llm_calls": values["_role_llm_calls"],
                "executed_nodes": values["_executed_nodes"],
                "timed_out": False,
            },
        }
        return ChainPipelineResult(
            question_id=str(example["_id"]),
            prediction=str(values["prediction"]),
            selected_titles=selected_titles,
            selector_title_recall=selected_title_recall(
                selected_titles, example.get("supporting_facts", [])
            ),
            latency_seconds=time.perf_counter() - started,
            trace=trace,
        )


def replace_role_chain(
    bundle: dict[str, Any], role: str, chain: list[dict[str, Any]]
) -> dict[str, Any]:
    candidate = copy.deepcopy(bundle)
    candidate["roles"][role]["chain"] = copy.deepcopy(chain)
    candidate["version"] = f"{bundle.get('version', 'workflow')}+{role}-candidate"
    validate_bundle(candidate)
    return candidate
