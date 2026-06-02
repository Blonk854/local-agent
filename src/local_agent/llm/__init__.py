"""LLM access layer (LM Studio via the OpenAI-compatible API)."""

from .client import LLMClient, LLMResult, ToolCall

__all__ = ["LLMClient", "LLMResult", "ToolCall"]
