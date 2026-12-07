"""Abstract storage backend interface and shared record models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ragsql.ast import ScalarValue
from ragsql.planner import SelectPlan


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    doc_id: str
    source: str
    content: str
    embedding: tuple[float, ...]
    metadata: dict[str, ScalarValue] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    doc_id: str
    source: str
    content: str
    metadata: dict[str, ScalarValue]
    score: float = 0.0


@dataclass(frozen=True)
class CollectionInfo:
    name: str
    chunk_count: int


class StorageBackend(Protocol):
    """Storage and retrieval interface implemented by concrete backends."""

    def upsert_chunks(self, collection: str, chunks: Sequence[ChunkRecord]) -> int: ...

    def show_collections(self) -> list[CollectionInfo]: ...

    def drop_collection(self, collection: str) -> bool: ...

    def query(
        self,
        plan: SelectPlan,
        query_embedding: Sequence[float] | None = None,
    ) -> list[SearchHit]: ...

    def explain_sql(self, plan: SelectPlan) -> str: ...

    def close(self) -> None: ...
