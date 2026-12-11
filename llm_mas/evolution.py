from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable

from pipeline import compact_json, parse_json_object
from workflow import (
    ROLE_INTERFACES,
    primitive_catalog,
    structural_signature,
    validate_chain,
    validate_template_dataflow,
)
from client import LLMClient


OPERATORS = ["direct_mutation", "crossover"]
OPERATOR_MAX_TOKENS = 3072
OPERATOR_LABELS = {
    "initialization": "structurally different initialization",
    "direct_mutation": "direct semantic mutation",
    "crossover": "archive crossover",
}

ROLE_TASKS = {
    "planner": (
        "Classify a HotpotQA bridge/comparison question and form useful subquestions. "
        "It must finish with a dict variable plan and a compact PLAN rendering."
    ),
    "selector": (
        "Select jointly sufficient paragraph ids from the supplied ten distractor paragraphs. "
        "It must finish with selected_indices and selected_titles via sanitize_ids."
    ),
    "reasoner": (
        "Resolve every hop using selected evidence and produce reasoning.provisional_answer."
    ),
    "verifier": (
        "Independently check/correct the candidate using all supplied context and produce "
        "verification.final_answer."
    ),
    "synthesizer": (
        "Choose and normalize the shortest exact answer, finishing with prediction."
    ),
}

AVAILABLE_VALUES = {
    "planner": ["QUESTION", "question", "context"],
    "selector": ["QUESTION", "PLAN", "question", "context", "plan", "plan.subquestions"],
    "reasoner": [
        "QUESTION",
        "PLAN",
        "question",
        "context",
        "plan",
        "plan.subquestions",
        "selection",
        "selected_indices",
        "selected_titles",
    ],
    "verifier": [
        "QUESTION",
        "REASONING",
        "question",
        "context",
        "plan",
        "selection",
        "selected_indices",
        "selected_titles",
        "reasoning",
        "reasoning.provisional_answer",
    ],
    "synthesizer": [
        "QUESTION",
        "REASONING",
        "VERIFICATION",
        "question",
        "context",
        "plan",
        "selection",
        "reasoning",
        "reasoning.provisional_answer",
        "verification",
        "verification.final_answer",
    ],
}

DERIVED_VALUES = {
    "planner": ["TITLES after render_titles"],
    "selector": ["CONTEXT after render_context/retrieve_context"],
    "reasoner": ["SELECTED_CONTEXT after render_context"],
    "verifier": ["CONTEXT after render_context/retrieve_context"],
    "synthesizer": [],
}

STATE_MACHINE_INVARIANTS = """
Mechanically check these state-machine invariants before answering:
1. chain[0].start_state is the fixed role entry and every start_state is unique.
2. EVERY end_state, including the otherwise descriptive end_state on an if node, is
   either the fixed role terminal or exactly the start_state of a declared node.
3. For an if node, then_state and else_state are each a declared start_state or the
   role terminal. Set if.end_state equal to else_state unless another declared state
   is genuinely appropriate. BAD: end_state="merged" with no node starting at merged.
   GOOD: end_state equals a declared else_state or the role terminal.
4. For foreach, body_start_state is declared and the body reaches body_stop_state.
5. Every declared node is reachable from the role entry; do not leave a decorative
   merge/check/fallback node disconnected.
6. At least one reachable path reaches the fixed role terminal and creates the
   required role output.
7. retry repairs the raw string in source only. It does NOT create a parsed object.
   Run parse_json before referencing a dotted field such as analysis.type.
8. Every {{path}} placeholder and every condition/source path exists at that point.
9. Runtime entry values question, QUESTION, and context are read-only. In particular,
   never use context as the target of render_context/set/parse/union: it must remain
   the original paragraph list. Render text into CONTEXT, SELECTED_CONTEXT, or a new
   self-created variable instead.
These rules constrain wiring only. You remain free to choose prompts, primitives,
branches, retries, and intermediate variables that help the role.
""".strip()

CONTROL_FLOW_MICRO_EXAMPLES = {
    "retry": [
        {
            "phase": "example",
            "type": "prompt",
            "action": "draft JSON",
            "start_state": "input_ready",
            "end_state": "draft_generated",
            "key": {
                "messages": [{"role": "user", "content": "Return JSON for {{QUESTION}}."}],
                "max_tokens": 128,
                "output": "draft_raw",
            },
        },
        {
            "phase": "example",
            "type": "code",
            "action": "repair malformed JSON once",
            "start_state": "draft_generated",
            "end_state": "draft_repaired",
            "key": {
                "primitive": "retry",
                "args": {
                    "source": "draft_raw",
                    "required": {"paragraph_ids": "list"},
                    "max": 1,
                },
            },
        },
        {
            "phase": "example",
            "type": "code",
            "action": "parse repaired JSON",
            "start_state": "draft_repaired",
            "end_state": "done",
            "key": {
                "primitive": "parse_json",
                "args": {"source": "draft_raw", "target": "selection"},
            },
        },
    ],
    "if_len_lt": [
        {
            "phase": "select",
            "type": "tool",
            "action": "first selection",
            "start_state": "plan_ready",
            "end_state": "first_selected",
            "key": {
                "primitive": "single_call",
                "args": {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Select paragraph numbers for {{QUESTION}} from {{CONTEXT}}.",
                        }
                    ],
                    "max_tokens": 64,
                    "output": "selector_raw",
                },
            },
        },
        {
            "phase": "select",
            "type": "code",
            "action": "retry only when fewer than two were selected",
            "start_state": "first_selected",
            "end_state": "evidence_ready",
            "key": {
                "primitive": "if",
                "args": {
                    "condition": {
                        "path": "selected_indices",
                        "op": "len_lt",
                        "value": 2,
                    },
                    "then_state": "retry_select",
                    "else_state": "evidence_ready",
                },
            },
        },
        {
            "phase": "select",
            "type": "tool",
            "action": "one prompted reselection",
            "start_state": "retry_select",
            "end_state": "evidence_ready",
            "key": {
                "primitive": "single_call",
                "args": {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Select at least two jointly useful paragraph numbers for {{QUESTION}} from {{CONTEXT}}.",
                        }
                    ],
                    "max_tokens": 64,
                    "output": "selector_retry_raw",
                },
            },
        },
    ],
    "foreach": [
        {
            "phase": "reason",
            "type": "code",
            "action": "solve each bounded subquestion",
            "start_state": "evidence_ready",
            "end_state": "subanswers_ready",
            "key": {
                "primitive": "foreach",
                "args": {
                    "items": "plan.subquestions",
                    "item_var": "current_subquestion",
                    "body_start_state": "solve_one",
                    "body_stop_state": "subanswers_ready",
                    "collect": "partial_raw",
                    "target": "partial_answers",
                    "max_items": 3,
                },
            },
        },
        {
            "phase": "reason",
            "type": "tool",
            "action": "answer one subquestion",
            "start_state": "solve_one",
            "end_state": "subanswers_ready",
            "key": {
                "primitive": "single_call",
                "args": {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Answer {{current_subquestion}} from {{SELECTED_CONTEXT}}.",
                        }
                    ],
                    "max_tokens": 128,
                    "output": "partial_raw",
                },
            },
        },
        {
            "phase": "reason",
            "type": "code",
            "action": "publish collected reasoning",
            "start_state": "subanswers_ready",
            "end_state": "candidate_answer_ready",
            "key": {
                "primitive": "set",
                "args": {
                    "target": "reasoning",
                    "value": {"provisional_answer": {"$ref": "partial_answers"}},
                },
            },
        },
    ],
    "exit_if": [
        {
            "phase": "verify",
            "type": "code",
            "action": "copy a nonempty candidate",
            "start_state": "candidate_answer_ready",
            "end_state": "candidate_checked",
            "key": {
                "primitive": "set",
                "args": {
                    "target": "verification",
                    "value": {
                        "final_answer": {"$ref": "reasoning.provisional_answer"},
                        "verdict": "pass",
                    },
                },
            },
        },
        {
            "phase": "verify",
            "type": "code",
            "action": "exit when the copied answer is usable",
            "start_state": "candidate_checked",
            "end_state": "fallback_verify",
            "key": {
                "primitive": "exit_if",
                "args": {
                    "condition": {
                        "path": "verification.final_answer",
                        "op": "truthy",
                    }
                },
            },
        },
        {
            "phase": "verify",
            "type": "tool",
            "action": "verify only the empty case",
            "start_state": "fallback_verify",
            "end_state": "verified_answer_ready",
            "key": {
                "primitive": "single_call",
                "args": {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Return a short verified answer for {{QUESTION}}.",
                        }
                    ],
                    "max_tokens": 128,
                    "output": "verifier_raw",
                },
            },
        },
    ],
    "union": [
        {
            "phase": "select",
            "type": "code",
            "action": "save first selection",
            "start_state": "first_selected",
            "end_state": "first_saved",
            "key": {
                "primitive": "set",
                "args": {"target": "first_ids", "value": {"$ref": "selected_indices"}},
            },
        },
        {
            "phase": "select",
            "type": "tool",
            "action": "make a second selection",
            "start_state": "first_saved",
            "end_state": "second_selected",
            "key": {
                "primitive": "single_call",
                "args": {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Select additional paragraph numbers for {{QUESTION}} from {{CONTEXT}}.",
                        }
                    ],
                    "max_tokens": 64,
                    "output": "selector_second_raw",
                },
            },
        },
        {
            "phase": "select",
            "type": "code",
            "action": "merge both selections",
            "start_state": "second_selected",
            "end_state": "evidence_ready",
            "key": {
                "primitive": "union",
                "args": {
                    "sources": ["first_ids", "selected_indices"],
                    "target": "selected_indices",
                },
            },
        },
    ],
}

REQUIRED_JSON_FIELDS = {
    "planner": {"subquestions": "list"},
    "selector": {"paragraph_ids": "list"},
    "reasoner": {"provisional_answer": "str"},
    "verifier": {"final_answer": "str"},
    "synthesizer": {"answer": "str"},
}

ROLE_RAW_OUTPUTS = {
    "planner": "planner_raw",
    "selector": "selector_raw",
    "reasoner": "reasoner_raw",
    "verifier": "verifier_raw",
    "synthesizer": "synthesizer_raw",
}


@dataclass
class CandidateGeneration:
    role: str
    operator: str
    candidate_index: int
    chain: list[dict[str, Any]] | None
    valid: bool
    attempts: list[dict[str, Any]]
    final_error: str | None
    degraded_prompt_only: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "operator": self.operator,
            "candidate_index": self.candidate_index,
            "chain": self.chain,
            "valid": self.valid,
            "attempts": self.attempts,
            "final_error": self.final_error,
            "degraded_prompt_only": self.degraded_prompt_only,
        }


def chain_fingerprint(chain: list[dict[str, Any]]) -> str:
    blob = json.dumps(chain, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _code_signature(chain: list[dict[str, Any]]) -> list[str]:
    return [
        str(node["key"]["primitive"])
        for node in chain
        if node["type"] in {"code", "tool"}
    ]


def _operator_instruction(operator: str, degraded_prompt_only: bool) -> str:
    if degraded_prompt_only:
        return (
            "Fallback mode: preserve the complete node/state structure and every code/tool key "
            "verbatim. Rewrite only the messages inside existing prompt nodes."
        )
    if operator == "initialization":
        return (
            "Create a genuinely different control structure from the parent. A safe option is a "
            "bounded retry node or a second prompt that critiques/refines the first output."
        )
    if operator == "direct_mutation":
        return (
            "Directly improve the current chain in response to the concrete failures. Change prompt "
            "semantics and, when useful, add/remove a bounded check, retry, branch, or substep."
        )
    if operator == "crossover":
        return (
            "Merge compatible states across the archive, remove redundant paths, and select one new "
            "executable path. The result must be one chain, not a list of parents."
        )
    raise ValueError(f"unknown operator: {operator}")


def _generation_messages(
    role: str,
    operator: str,
    parent_chain: list[dict[str, Any]],
    archive_chains: list[list[dict[str, Any]]],
    failures: list[dict[str, Any]],
    candidate_index: int,
    attempt: int,
    strict: bool,
    degraded_prompt_only: bool,
    repair_error: str | None,
    repair_output: str | None,
) -> list[dict[str, str]]:
    entry, exit_state, required = ROLE_INTERFACES[role]
    archive = archive_chains[-8:]
    output_contract = (
        "Output exactly one JSON object {\"messages\":[{\"role\":\"system|user\","
        "\"content\":\"...\"},...]} and nothing else. Rewrite the existing prompt messages "
        "only; the harness will place them into the already validated parent chain. If the "
        "parent is a code-only pass-through stub, the harness will safely replace that stub "
        "with one role-adapted single_call node using your messages."
        if degraded_prompt_only
        else (
            "Output exactly one JSON object {\"chain\":[...]} and nothing else. Every node has "
            "exactly six fields phase,type,action,start_state,end_state,key. Prompt key has exactly "
            "messages,max_tokens,output and contains complete message templates. Code/tool key has "
            "exactly primitive,args. Never emit Python, imports, shell, eval, or a new primitive."
        )
    )
    sections = [
        f"Operator: {OPERATOR_LABELS[operator]}; candidate variant: {candidate_index}.",
        f"Role: {role}. Task: {ROLE_TASKS[role]}",
        (
            f"Fixed interface: first start_state={entry}; some reachable edge must finish at "
            f"{exit_state}; execution must create context value {required}."
        ),
        (
            f"Exact runtime paths available at role entry: "
            f"{compact_json(AVAILABLE_VALUES[role])}. Values derivable only after the named "
            f"primitive: {compact_json(DERIVED_VALUES[role])}. You may reference a self-created "
            "path only after an earlier reachable node creates it."
        ),
        (
            "There is no gold, answer-key, oracle, label, critique, candidate_answer, "
            "GOLD_ANSWER, or other answer-class variable at inference time. Never reference one."
        ),
        _operator_instruction(operator, degraded_prompt_only),
        (
            "This experiment has no knowledge base and no knowledge-guided mutation; use only "
            "ordinary failure-informed semantic mutation or archive crossover as named above."
        ),
        output_contract,
        (
            "Hard guards: at most 20 declared nodes, at most 8 logical LLM calls per role/question, "
            "bounded retry/foreach only. State names must be unique and every state reachable."
        ),
        STATE_MACHINE_INVARIANTS,
        "Primitive registry:\n" + json.dumps(primitive_catalog(), ensure_ascii=False, indent=2),
        (
            "Three-node micro examples for every control-flow primitive, plus ordered union. "
            "They are fragments, not one chain: do not mix their state names or role variables. "
            "Treat `done` as the surrounding role's appropriate terminal when adapting them:\n"
            + json.dumps(CONTROL_FLOW_MICRO_EXAMPLES, ensure_ascii=False, indent=2)
        ),
        "Concrete recent failures (these must inform the change; never memorize their answers):\n"
        + json.dumps(failures[-3:], ensure_ascii=False, indent=2),
    ]
    prompt_nodes = [node for node in parent_chain if node["type"] == "prompt"]
    single_call_nodes = [
        node
        for node in parent_chain
        if node["type"] == "tool" and node["key"].get("primitive") == "single_call"
    ]
    if prompt_nodes:
        primary_output = prompt_nodes[-1]["key"]["output"]
    elif single_call_nodes:
        primary_output = single_call_nodes[-1]["key"]["args"]["output"]
    else:
        primary_output = ROLE_RAW_OUTPUTS[role]
    single_node_stub = len(parent_chain) == 1
    if single_node_stub and not degraded_prompt_only:
        sections.append(
            "COMPLEXITY GUIDANCE FOR THIS SINGLE-NODE PARENT: target 1-6 nodes. More nodes are "
            "allowed only when every extra node is necessary for the concrete failures. A small "
            "closed graph is better than an ambitious graph with decorative merge states."
        )
    if operator == "initialization":
        if candidate_index == 1:
            sections.append(
                "MANDATORY STRUCTURAL RECIPE FOR ALTERNATIVE 1: insert exactly one code retry "
                "node immediately after the last prompt and before its parse_json node. The retry "
                f"args must be {{\"source\":\"{primary_output}\",\"required\":"
                f"{compact_json(REQUIRED_JSON_FIELDS[role])},\"max\":2}}. Give it a new unique "
                "end_state and change the following parse node's start_state to that state. Keep "
                "the rest executable. Returning an unchanged parent will be rejected."
            )
        else:
            sections.append(
                "MANDATORY STRUCTURAL RECIPE FOR ALTERNATIVE 2: insert a second prompt node after "
                "the last existing prompt and before parse_json. Its user message must inspect "
                f"{{{{{primary_output}}}}}, correct the role JSON, and return JSON only; set output "
                f"to the same variable {primary_output!r} so it replaces the first draft. Give the "
                "new prompt a unique end_state and update parse_json.start_state accordingly. Do "
                "not add a retry node. Returning an unchanged parent will be rejected."
            )
    elif degraded_prompt_only:
        prompt_only_recipes = {
            1: (
                "rewrite the existing role prompt to address the most frequent concrete failure; "
                "return only the replacement messages"
            ),
            2: (
                "rewrite the existing role prompt to address a different failure diagnosis, with "
                "stronger output-field discipline; return only replacement messages"
            ),
            3: (
                "rewrite the existing role prompt to improve evidence use and exact answer slicing; "
                "return only replacement messages"
            ),
        }
        sections.append(
            f"MANDATORY DISTINCT CANDIDATE RECIPE {candidate_index}: "
            f"{prompt_only_recipes[candidate_index]}. Do not return any archive/parent chain verbatim."
        )
    elif operator == "direct_mutation":
        if single_node_stub:
            mutation_recipes = {
                1: (
                    "ordinary direct mutation: replace or expand the one-node stub with the smallest "
                    "legal failure-informed workflow that adds one useful role capability"
                ),
                2: (
                    "ordinary direct mutation: produce a distinct failure-informed workflow, and use "
                    "at most one bounded parse/check/retry only when the role output needs it"
                ),
                3: (
                    "ordinary direct mutation: produce a distinct executable workflow using a second "
                    "draft-and-correct prompt only when justified by the failures"
                ),
            }
        else:
            mutation_recipes = {
                1: (
                    "keep the control skeleton and materially rewrite the main prompt using the concrete "
                    "failure diagnoses"
                ),
                2: (
                    "materially rewrite the main prompt and insert a code retry node immediately before "
                    f"parse_json with args {{\"source\":\"{primary_output}\",\"required\":"
                    f"{compact_json(REQUIRED_JSON_FIELDS[role])},\"max\":2}}"
                ),
                3: (
                    "materially rewrite the main prompt and insert a second JSON critique/correction "
                    f"prompt before parse_json; it must read {{{{{primary_output}}}}}, overwrite "
                    f"{primary_output}, and use a new state; do not add retry"
                ),
            }
        sections.append(
            f"MANDATORY DISTINCT CANDIDATE RECIPE {candidate_index}: "
            f"{mutation_recipes[candidate_index]}. Do not return any archive/parent chain verbatim."
        )
    elif operator == "crossover":
        unique_archive_count = len(
            {chain_fingerprint(chain) for chain in archive}
        )
        crossover_recipes = {
            1: (
                "preserve a lean control skeleton but synthesize new prompt instructions from at "
                "least two archive parents"
            ),
            2: (
                "combine prompt content from at least two archive parents and use exactly one bounded "
                f"retry before parse_json for {primary_output}"
            ),
            3: (
                "combine prompt content from at least two archive parents into a two-prompt draft then "
                f"critique/correct path that overwrites {primary_output}; do not use retry"
            ),
        }
        sections.append(
            f"MANDATORY DISTINCT CROSSOVER RECIPE {candidate_index}: "
            f"{crossover_recipes[candidate_index]}. You may select a non-active archive path, but "
            "must not return the current active parent. Prefer a path different from other candidates."
        )
        if unique_archive_count < 2:
            sections.append(
                "BOOTSTRAP CROSSOVER CONDITION: fewer than two unique archive paths exist for this "
                "new role population, so recombine distinct states/instructions within the sole "
                "parent and make a minimal failure-informed edit; record remains operator=crossover."
            )
    if operator == "crossover":
        sections.append("Archive, oldest to newest (maximum eight):\n" + json.dumps(archive, ensure_ascii=False))
    sections.extend(
        [
            "Current executable parent (also a complete legal example):\n"
            + json.dumps(parent_chain, ensure_ascii=False, indent=2),
            (
                "Preserve the standard variable contract unless fixed primitives deliberately produce "
                "the replacement. Placeholder syntax is {{path}} and every placeholder must resolve."
            ),
        ]
    )
    if strict:
        sections.append(
            "STRICT RETEST: return only a small, valid replacement messages array."
            if degraded_prompt_only
            else (
                "STRICT RETEST: make the smallest legal edit. Copy all necessary "
                "render/parse/fallback nodes verbatim from the parent and change only what the "
                "operator requires."
            )
        )
    if repair_error is not None:
        sections.append(
            "LOCAL REPAIR MODE: preserve the previous design and make the smallest edit that fixes "
            "the exact reported error. Do not add a new branch, feature, or intermediate state. "
            "Re-run the nine state-machine checks above, then output the complete corrected JSON.\n"
            "The previous attempt failed validation/execution. Fix this exact error:\n"
            + repair_error
            + "\nPrevious output:\n"
            + (repair_output or "")[-30000:]
        )
    return [
        {
            "role": "system",
            "content": (
                "You are a safe prompt mutation operator. Produce replacement messages JSON only."
                if degraded_prompt_only
                else (
                    "You are a safe workflow genetic operator. Produce executable chain JSON only. "
                    "You cannot create or run Python."
                )
            ),
        },
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def generate_candidate(
    llm: LLMClient,
    role: str,
    operator: str,
    parent_chain: list[dict[str, Any]],
    archive_chains: list[list[dict[str, Any]]],
    failures: list[dict[str, Any]],
    candidate_index: int,
    executable_check: Callable[[list[dict[str, Any]], int], dict[str, Any]],
    *,
    strict: bool = False,
    degraded_prompt_only: bool = False,
    forbidden_fingerprints: set[str] | None = None,
    forbidden_structures: set[str] | None = None,
    require_template_dataflow: bool = False,
) -> CandidateGeneration:

    forbidden_fingerprints = forbidden_fingerprints or set()
    forbidden_structures = forbidden_structures or set()
    attempts: list[dict[str, Any]] = []
    previous_error: str | None = None
    previous_output: str | None = None
    for attempt in range(1, 4):
        messages = _generation_messages(
            role,
            operator,
            parent_chain,
            archive_chains,
            failures,
            candidate_index,
            attempt,
            strict,
            degraded_prompt_only,
            previous_error,
            previous_output,
        )
        raw = llm.chat(
            messages,
            tag=(
                f"gate1:operator={operator}:role={role}:candidate={candidate_index}:"
                f"attempt={attempt}"
            ),
            max_tokens=OPERATOR_MAX_TOKENS,
        )
        attempt_record: dict[str, Any] = {
            "attempt": attempt,
            "operator_model": getattr(llm, "model", None),
            "operator_base_url": getattr(llm, "base_url", None),
            "messages": messages,
            "raw": raw,
            "static_valid": False,
            "executable_check": None,
            "error": None,
        }
        try:
            parsed = parse_json_object(raw)
            if degraded_prompt_only:
                generated_messages = parsed.get("messages")
                if (
                    set(parsed) != {"messages"}
                    or not isinstance(generated_messages, list)
                    or not generated_messages
                    or not all(
                        isinstance(message, dict)
                        and set(message) == {"role", "content"}
                        and message["role"] in {"system", "user", "assistant"}
                        and isinstance(message["content"], str)
                        for message in generated_messages
                    )
                ):
                    raise ValueError("prompt-only fallback must return exactly valid messages")
                chain = copy.deepcopy(parent_chain)
                prompt_nodes = [node for node in chain if node["type"] == "prompt"]
                single_call_nodes = [
                    node
                    for node in chain
                    if node["type"] == "tool"
                    and node["key"].get("primitive") == "single_call"
                ]
                if prompt_nodes:
                    prompt_nodes[-1]["key"]["messages"] = generated_messages
                elif single_call_nodes:
                    single_call_nodes[-1]["key"]["args"]["messages"] = generated_messages
                else:
                    entry_state, exit_state, _ = ROLE_INTERFACES[role]
                    chain = [
                        {
                            "phase": parent_chain[0]["phase"],
                            "type": "tool",
                            "action": "prompt-only fallback single call",
                            "start_state": entry_state,
                            "end_state": exit_state,
                            "key": {
                                "primitive": "single_call",
                                "args": {
                                    "messages": generated_messages,
                                    "max_tokens": 512,
                                    "output": ROLE_RAW_OUTPUTS[role],
                                },
                            },
                        }
                    ]
                    attempt_record["assembled_from_code_only_parent"] = True
                attempt_record["assembled_from_validated_parent"] = True
            else:
                chain = parsed.get("chain")
            validate_chain(chain, role)
            if require_template_dataflow:
                validate_template_dataflow(chain, role)
                attempt_record["template_dataflow_valid"] = True
            assert isinstance(chain, list)
            fingerprint = chain_fingerprint(chain)
            if fingerprint in forbidden_fingerprints:
                raise ValueError("candidate duplicates an already generated full chain")
            structure = structural_signature(chain)
            if structure in forbidden_structures:
                raise ValueError("candidate is not structurally different as required")
            assembled_from_code_only = attempt_record.get(
                "assembled_from_code_only_parent",
                False,
            )
            if (
                degraded_prompt_only
                and not assembled_from_code_only
                and _code_signature(chain) != _code_signature(parent_chain)
            ):
                raise ValueError("prompt-only fallback changed the code/tool primitive sequence")
            if (
                degraded_prompt_only
                and not assembled_from_code_only
                and structural_signature(chain) != structural_signature(parent_chain)
            ):
                raise ValueError("prompt-only fallback changed the fixed node/state structure")
            attempt_record["static_valid"] = True
            attempt_record["chain_fingerprint"] = fingerprint
            attempt_record["structural_signature"] = structure
            check = executable_check(chain, attempt)
            attempt_record["executable_check"] = check
            if not check.get("passed", False):
                raise RuntimeError("three-question executable check failed: " + compact_json(check))
            attempts.append(attempt_record)
            return CandidateGeneration(
                role=role,
                operator=operator,
                candidate_index=candidate_index,
                chain=chain,
                valid=True,
                attempts=attempts,
                final_error=None,
                degraded_prompt_only=degraded_prompt_only,
            )
        except Exception as exc:
            previous_error = f"{type(exc).__name__}: {exc}"
            previous_output = raw
            attempt_record["error"] = previous_error
            attempts.append(attempt_record)

    return CandidateGeneration(
        role=role,
        operator=operator,
        candidate_index=candidate_index,
        chain=None,
        valid=False,
        attempts=attempts,
        final_error=previous_error,
        degraded_prompt_only=degraded_prompt_only,
    )


def build_failure_samples(
    role: str, records: list[dict[str, Any]], maximum: int = 3
) -> list[dict[str, Any]]:

    ranked: list[tuple[float, str, dict[str, Any]]] = []
    for record in records:
        trace = record.get("trace") or {}
        role_trace = trace.get(role) or {}
        gold = str(record.get("gold_answer", ""))
        prediction = str(record.get("prediction", ""))
        f1 = float(record.get("answer_metrics", {}).get("f1", 0.0))
        diagnosis: str
        priority = 1.0 - f1
        if role == "planner":
            plan = role_trace.get("parsed") or {}
            diagnosis = (
                f"Dataset type is {record.get('question_type')}; plan labeled "
                f"{plan.get('question_type')!r}. Final prediction {prediction!r} vs gold {gold!r}, "
                f"F1={f1:.3f}. Check whether the subquestions expose both hops."
            )
        elif role == "selector":
            gold_titles = {str(item[0]) for item in record.get("supporting_facts", [])}
            selected = set(record.get("selected_titles", []))
            missed = sorted(gold_titles - selected)
            recall = float(record.get("selector_title_recall", 0.0))
            priority = 2.0 - recall + (1.0 - f1)
            diagnosis = (
                f"Selected-title recall={recall:.3f}; missed gold paragraph titles={missed}. "
                f"Final prediction {prediction!r} vs gold {gold!r}."
            )
        elif role == "reasoner":
            reasoning = role_trace.get("parsed") or {}
            provisional = reasoning.get("provisional_answer")
            diagnosis = (
                f"Provisional answer {provisional!r}; final prediction {prediction!r}; gold {gold!r}; "
                f"final F1={f1:.3f}. Recheck hop composition and answer span."
            )
        elif role == "verifier":
            reasoner = (trace.get("reasoner") or {}).get("parsed") or {}
            verification = role_trace.get("parsed") or {}
            diagnosis = (
                f"Reasoner proposed {reasoner.get('provisional_answer')!r}; verifier returned "
                f"{verification.get('final_answer')!r} with verdict {verification.get('verdict')!r}; "
                f"gold {gold!r}; final F1={f1:.3f}. Check harmful flips and missed corrections."
            )
        else:
            verification = (trace.get("verifier") or {}).get("parsed") or {}
            synthesis = role_trace.get("parsed") or {}
            diagnosis = (
                f"Verifier answer {verification.get('final_answer')!r}; synthesizer answer "
                f"{synthesis.get('answer')!r}; gold {gold!r}; final F1={f1:.3f}. "
                "Check answer-source choice and minimal span slicing."
            )
        sample = {
            "question_id": record.get("question_id"),
            "question": record.get("question"),
            "role_output": role_trace.get("parsed", role_trace.get("raw", "")),
            "diagnosis": diagnosis,
        }
        ranked.append((priority, str(record.get("question_id", "")), sample))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [sample for _, _, sample in ranked[:maximum]]
