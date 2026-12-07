"""Storage backends for RAGSQL."""

from ragsql.backends.base import ChunkRecord, CollectionInfo, SearchHit, StorageBackend
from ragsql.backends.duckdb import DuckDBBackend

__all__ = [
    "ChunkRecord",
    "CollectionInfo",
    "DuckDBBackend",
    "SearchHit",
    "StorageBackend",
]
