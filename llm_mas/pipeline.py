from __future__ import annotations

import json
import re
from typing import Any


WORD_RE = re.compile(r"[A-Za-z0-9]+")


def parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        value = json.loads(stripped)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        start = stripped.find("{")
        if start < 0:
            return {}
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(stripped)):
            character = stripped[index]
            if in_string:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    in_string = False
            elif character == '"':
                in_string = True
            elif character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(stripped[start : index + 1])
                        return value if isinstance(value, dict) else {}
                    except json.JSONDecodeError:
                        return {}
        return {}


def compact_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def render_context(context: list[list], indices: list[int] | None = None) -> str:
    chosen = range(len(context)) if indices is None else indices
    rendered = []
    for index in chosen:
        title, sentences = context[index]
        rendered.append(f"P{index} | {title}\n" + " ".join(sentences))
    return "\n\n".join(rendered)


def lexical_rank(question: str, context: list[list]) -> list[int]:
    question_terms = set(WORD_RE.findall(question.lower()))
    scored = []
    for index, (title, sentences) in enumerate(context):
        text_terms = set(WORD_RE.findall((title + " " + " ".join(sentences)).lower()))
        overlap = len(question_terms & text_terms)
        title_overlap = len(question_terms & set(WORD_RE.findall(title.lower())))
        scored.append((overlap + 2 * title_overlap, index))
    return [index for _, index in sorted(scored, reverse=True)]


def sanitize_indices(raw_indices: object, question: str, context: list[list]) -> list[int]:
    parsed: list[int] = []
    if isinstance(raw_indices, list):
        for value in raw_indices:
            match = re.search(r"\d+", str(value))
            if match:
                index = int(match.group())
                if 0 <= index < len(context) and index not in parsed:
                    parsed.append(index)
    for index in lexical_rank(question, context):
        if len(parsed) >= 4:
            break
        if index not in parsed:
            parsed.append(index)
    return parsed[:5]

