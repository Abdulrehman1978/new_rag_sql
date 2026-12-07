"""RAGSQL: RAG-native SQL query language and optimizer engine."""

from ragsql.parser import ParseError, parse

__version__ = "0.1.0"

__all__ = ["ParseError", "__version__", "parse"]
