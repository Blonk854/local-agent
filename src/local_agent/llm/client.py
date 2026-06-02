"""LM Studio LLM client built on the OpenAI-compatible API.

LM Studio exposes ``/v1/chat/completions`` (and tool calling) that the OpenAI
SDK speaks natively, so we just point the SDK at the local server. This module
streams text deltas and accumulates any tool calls so the agent loop can act on
them in later milestones.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from openai import AsyncOpenAI, OpenAIError

from ..config import LLMConfig

# Async callback invoked with each text delta as it streams in.
DeltaCallback = Callable[[str], Awaitable[None]]


class LLMConnectionError(RuntimeError):
    """Raised when LM Studio can't be reached or returns an error."""


@dataclass
class ToolCall:
    """A single tool/function call requested by the model."""

    id: str
    name: str
    arguments: str  # raw JSON string as emitted by the model

    def parsed_arguments(self) -> dict[str, Any]:
        try:
            return json.loads(self.arguments or "{}")
        except json.JSONDecodeError:
            return {}


@dataclass
class LLMResult:
    """The outcome of one chat completion."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None


class LLMClient:
    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.request_timeout,
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_delta: DeltaCallback | None = None,
    ) -> LLMResult:
        """Run a streaming chat completion.

        Text deltas are forwarded to ``on_delta`` as they arrive. Tool calls are
        accumulated across chunks and returned in the result.
        """
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "stream": True,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        result = LLMResult()
        # Accumulate tool-call fragments by their streamed index.
        partial: dict[int, dict[str, str]] = {}

        try:
            stream = await self._client.chat.completions.create(**kwargs)
            async for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta

                if getattr(delta, "content", None):
                    result.content += delta.content
                    if on_delta is not None:
                        await on_delta(delta.content)

                for tc in getattr(delta, "tool_calls", None) or []:
                    slot = partial.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function and tc.function.name:
                        slot["name"] = tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["arguments"] += tc.function.arguments

                if choice.finish_reason:
                    result.finish_reason = choice.finish_reason
        except OpenAIError as exc:
            raise LLMConnectionError(str(exc)) from exc

        for idx in sorted(partial):
            slot = partial[idx]
            result.tool_calls.append(
                ToolCall(
                    id=slot["id"] or f"call_{idx}",
                    name=slot["name"],
                    arguments=slot["arguments"],
                )
            )
        return result
