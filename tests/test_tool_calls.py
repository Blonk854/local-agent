"""Tests for robust tool-call parsing, fallback extraction, and validation."""

from __future__ import annotations

from local_agent.llm.tool_calls import (
    extract_fallback_tool_calls,
    repair_json,
    validate_arguments,
)


def test_repair_json_plain() -> None:
    assert repair_json('{"a": 1}') == {"a": 1}


def test_repair_json_trailing_comma() -> None:
    assert repair_json('{"a": 1, "b": 2,}') == {"a": 1, "b": 2}


def test_repair_json_with_surrounding_prose() -> None:
    text = 'Sure! Here you go: {"path": "x.txt"} hope that helps'
    assert repair_json(text) == {"path": "x.txt"}


def test_repair_json_single_quotes() -> None:
    assert repair_json("{'name': 'echo'}") == {"name": "echo"}


def test_extract_tool_call_tag() -> None:
    content = 'I will call it.\n<tool_call>\n{"name": "echo", "arguments": {"text": "hi"}}\n</tool_call>'
    calls = extract_fallback_tool_calls(content, {"echo"})
    assert len(calls) == 1
    assert calls[0].name == "echo"
    assert calls[0].parsed_arguments() == {"text": "hi"}


def test_extract_json_fence() -> None:
    content = '```json\n{"name": "echo", "arguments": {"text": "yo"}}\n```'
    calls = extract_fallback_tool_calls(content, {"echo"})
    assert len(calls) == 1
    assert calls[0].parsed_arguments() == {"text": "yo"}


def test_extract_ignores_unknown_tool() -> None:
    content = '<tool_call>{"name": "not_a_tool", "arguments": {}}</tool_call>'
    assert extract_fallback_tool_calls(content, {"echo"}) == []


def test_extract_ignores_plain_json_reply() -> None:
    # Ordinary JSON in a reply must not be mistaken for a tool call.
    content = '{"some": "data", "value": 42}'
    assert extract_fallback_tool_calls(content, {"echo"}) == []


def test_validate_arguments_ok() -> None:
    schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
    assert validate_arguments(schema, {"text": "hi"}) is None


def test_validate_arguments_missing_required() -> None:
    schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
    error = validate_arguments(schema, {})
    assert error is not None and "text" in error
