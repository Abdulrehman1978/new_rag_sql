"""AI Provider interfaces for embedding, reranking, and LLM generation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class EmbeddingProvider(Protocol):
    def embed(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
    ) -> list[tuple[float, ...]]: ...


class RerankerProvider(Protocol):
    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int,
        model: str | None = None,
    ) -> list[tuple[int, float]]: ...


class LLMProvider(Protocol):
    def generate(
        self,
        question: str,
        contexts: Sequence[str],
        *,
        model: str | None = None,
    ) -> str: ...
