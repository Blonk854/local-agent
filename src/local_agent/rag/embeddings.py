"""Embeddings via LM Studio's OpenAI-compatible ``/v1/embeddings`` endpoint."""

from __future__ import annotations

from typing import Protocol

from openai import AsyncOpenAI

from ..config import LLMConfig


class EmbedderProtocol(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class Embedder:
    def __init__(self, config: LLMConfig) -> None:
        self.model = config.embedding_model
        self._client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.request_timeout,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self._client.embeddings.create(model=self.model, input=texts)
        # Preserve request order.
        ordered = sorted(resp.data, key=lambda d: d.index)
        return [list(d.embedding) for d in ordered]
