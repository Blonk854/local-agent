"""Robust tool-call handling for local models.

Local models are inconsistent about tool calling. Some emit proper OpenAI
``tool_calls``; others print the call as text inside the message content using
``<tool_call>...</tool_call>`` tags (Qwen/Hermes style) or a fenced JSON block;
and many produce slightly malformed JSON arguments.

This module normalizes all of that:
- ``repair_json`` best-effort fixes common JSON mistakes.
- ``extract_fallback_tool_calls`` recovers tool calls embedded in plain content.
- ``validate_arguments`` checks arguments against a tool's JSON schema and returns
  a human-readable error the model can use to correct itself.
"""

from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import Draft7Validator

from .client import ToolCall

_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_JSON_FENCE = re.compile(r"```(?:json|tool_code)?\s*(\{.*?\})\s*```", re.DOTALL)


def repair_json(text: str) -> dict[str, Any] | None:
    """Try hard to turn ``text`` into a JSON object.

    Handles the usual local-model slop: surrounding prose, single quotes,
    trailing commas, and unbalanced trailing braces.
    """
    if not text or not text.strip():
        return {}

    candidates: list[str] = [text]

    # Extract the first balanced {...} region if there's surrounding prose.
    brace = _first_balanced_object(text)
    if brace and brace not in candidates:
        candidates.append(brace)

    for candidate in candidates:
        for attempt in (candidate, _loose_fix(candidate)):
            try:
                value = json.loads(attempt)
                if isinstance(value, dict):
                    return value
            except (json.JSONDecodeError, TypeError):
                continue
    return None


def _loose_fix(text: str) -> str:
    fixed = text.strip()
    # Trailing commas before } or ]
    fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
    # Replace single-quoted strings/keys with double quotes (best effort).
    if "'" in fixed and '"' not in fixed:
        fixed = fixed.replace("'", '"')
    return fixed


def _first_balanced_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def extract_fallback_tool_calls(content: str, known_names: set[str]) -> list[ToolCall]:
    """Recover tool calls a model printed into its message content.

    Only returns calls whose ``name`` is a registered tool, to avoid mistaking
    ordinary JSON in the reply for a tool call.
    """
    if not content:
        return []

    found: list[ToolCall] = []
    seen: set[str] = set()

    for match in list(_TOOL_CALL_TAG.finditer(content)) + list(_JSON_FENCE.finditer(content)):
        obj = repair_json(match.group(1))
        call = _as_tool_call(obj, known_names)
        if call and call.arguments not in seen:
            found.append(call)
            seen.add(call.arguments + call.name)

    if not found:
        # Last resort: a bare JSON object naming a known tool.
        obj = repair_json(content)
        call = _as_tool_call(obj, known_names)
        if call:
            found.append(call)

    return found


def _as_tool_call(obj: dict[str, Any] | None, known_names: set[str]) -> ToolCall | None:
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("tool") or obj.get("function")
    if not isinstance(name, str) or name not in known_names:
        return None
    args = obj.get("arguments")
    if args is None:
        args = obj.get("parameters", {})
    if isinstance(args, dict):
        args_str = json.dumps(args)
    elif isinstance(args, str):
        args_str = args
    else:
        args_str = "{}"
    return ToolCall(id=f"fallback_{name}_{len(args_str)}", name=name, arguments=args_str)


def validate_arguments(schema: dict[str, Any], args: dict[str, Any]) -> str | None:
    """Validate ``args`` against a JSON schema.

    Returns ``None`` if valid, otherwise a concise error message suitable for
    feeding back to the model so it can retry.
    """
    validator = Draft7Validator(schema)
    errors = sorted(validator.iter_errors(args), key=lambda e: list(e.path))
    if not errors:
        return None
    parts = []
    for err in errors[:5]:
        location = "/".join(str(p) for p in err.path) or "(root)"
        parts.append(f"- {location}: {err.message}")
    return "Invalid arguments:\n" + "\n".join(parts)
