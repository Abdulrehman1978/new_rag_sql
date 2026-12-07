"""DuckDB storage backend supporting metadata filtering, vector, BM25, and hybrid search."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

import duckdb

from ragsql.ast import (
    BoolExpr,
    ColumnExpr,
    ComparisonPredicate,
    InPredicate,
    Predicate,
    ScalarValue,
    ScoreExpr,
)
from ragsql.backends.base import ChunkRecord, CollectionInfo, SearchHit
from ragsql.planner import SelectPlan

_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")
_HANGUL_RE = re.compile(r"[가-힣]")
_BUILTIN_COLUMNS = frozenset({"chunk_id", "doc_id", "source", "content"})
_REGISTRY_TABLE = "_ragsql_collections"


def _validate_ident(name: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid identifier: {name!r}")
    return name


def _table_name(collection: str) -> str:
    return f"col_{_validate_ident(collection)}"


def _tokenize(text: str) -> list[str]:
    """Tokenize text with Hangul character bigrams to handle Korean particles/inflections."""
    tokens: list[str] = []
    for word in _TOKEN_RE.findall(text.lower()):
        tokens.append(word)
        if len(word) >= 3 and _HANGUL_RE.search(word):
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


def _bm25_scores(
    query: str,
    documents: Sequence[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute BM25 relevance scores across candidate documents (Unicode/Korean aware)."""
    if not documents:
        return []
    query_terms = _tokenize(query)
    if not query_terms:
        return [0.0] * len(documents)

    tokenized_docs = [_tokenize(doc) for doc in documents]
    doc_count = len(tokenized_docs)
    avgdl = sum(len(d) for d in tokenized_docs) / doc_count if doc_count else 0.0
    if avgdl == 0.0:
        return [0.0] * doc_count

    df: Counter[str] = Counter()
    term_freqs: list[Counter[str]] = []
    for tokens in tokenized_docs:
        tf = Counter(tokens)
        term_freqs.append(tf)
        for term in tf:
            df[term] += 1

    scores: list[float] = []
    for tokens, tf in zip(tokenized_docs, term_freqs, strict=True):
        doc_len = len(tokens)
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            term_df = df[term]
            idf = math.log((doc_count - term_df + 0.5) / (term_df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * (doc_len / avgdl))
            score += idf * (freq * (k1 + 1.0)) / denom
        scores.append(score)
    return scores


def _normalize_scores(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi > lo:
        return [(v - lo) / (hi - lo) for v in values]
    return [1.0 if v > 0 else 0.0 for v in values]


def _column_sql_expr(column: str, sample_value: ScalarValue) -> str:
    col = _validate_ident(column)
    if col in _BUILTIN_COLUMNS:
        return f'"{col}"'
    json_path = f"$.{col}"
    if isinstance(sample_value, bool):
        return f"TRY_CAST(json_extract(metadata, '{json_path}') AS BOOLEAN)"
    if isinstance(sample_value, int | float):
        return f"TRY_CAST(json_extract(metadata, '{json_path}') AS DOUBLE)"
    return f"json_extract_string(metadata, '{json_path}')"


def _compile_predicate(pred: Predicate) -> tuple[str, list[Any]]:
    if isinstance(pred, ComparisonPredicate):
        lhs = _column_sql_expr(pred.column, pred.value)
        is_int = isinstance(pred.value, int) and not isinstance(pred.value, bool)
        param: Any = float(pred.value) if is_int else pred.value
        return f"({lhs} {pred.op} ?)", [param]

    if isinstance(pred, InPredicate):
        if not pred.values:
            return "(1 = 0)", []
        lhs = _column_sql_expr(pred.column, pred.values[0])
        placeholders = ", ".join("?" for _ in pred.values)
        params = [
            float(v) if isinstance(v, int) and not isinstance(v, bool) else v
            for v in pred.values
        ]
        return f"({lhs} IN ({placeholders}))", params

    if isinstance(pred, BoolExpr):
        parts: list[str] = []
        params = []
        for operand in pred.operands:
            sql_part, sub_params = _compile_predicate(operand)
            parts.append(sql_part)
            params.extend(sub_params)
        joined = f" {pred.op} ".join(parts)
        return f"({joined})", params

    raise ValueError(f"Unsupported filter predicate: {type(pred).__name__}")


def _matches_predicate_in_memory(pred: Predicate, hit: SearchHit) -> bool:
    """Evaluate a metadata predicate in Python for postfilter mode."""
    if isinstance(pred, ComparisonPredicate):
        actual = _resolve_field(hit, pred.column)
        if actual is None:
            return False
        return _compare(actual, pred.op, pred.value)

    if isinstance(pred, InPredicate):
        actual = _resolve_field(hit, pred.column)
        return actual in pred.values

    if isinstance(pred, BoolExpr):
        if pred.op == "AND":
            return all(_matches_predicate_in_memory(op, hit) for op in pred.operands)
        return any(_matches_predicate_in_memory(op, hit) for op in pred.operands)

    raise ValueError(f"Unsupported filter predicate: {type(pred).__name__}")


def _resolve_field(hit: SearchHit, name: str) -> Any:
    if name == "chunk_id":
        return hit.chunk_id
    if name == "doc_id":
        return hit.doc_id
    if name == "source":
        return hit.source
    if name == "content":
        return hit.content
    return hit.metadata.get(name)


def _compare(actual: Any, op: str, expected: ScalarValue) -> bool:
    try:
        if op == "=":
            return bool(actual == expected)
        if op == "!=":
            return bool(actual != expected)
        if op == "<":
            return bool(actual < expected)
        if op == "<=":
            return bool(actual <= expected)
        if op == ">":
            return bool(actual > expected)
        if op == ">=":
            return bool(actual >= expected)
    except TypeError:
        return False
    return False


class DuckDBBackend:
    """Local DuckDB-backed storage and retrieval engine."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = duckdb.connect(db_path)
        self._conn.execute(
            f'CREATE TABLE IF NOT EXISTS "{_REGISTRY_TABLE}" (name VARCHAR PRIMARY KEY)'
        )

    def _ensure_collection(self, collection: str) -> str:
        tbl = _table_name(collection)
        self._conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS "{tbl}" (
                chunk_id VARCHAR PRIMARY KEY,
                doc_id VARCHAR NOT NULL,
                source VARCHAR NOT NULL,
                content VARCHAR NOT NULL,
                embedding DOUBLE[] NOT NULL,
                metadata JSON NOT NULL
            )
            """
        )
        self._conn.execute(
            f'INSERT OR IGNORE INTO "{_REGISTRY_TABLE}" (name) VALUES (?)',
            [collection],
        )
        return tbl

    def _collection_exists(self, collection: str) -> bool:
        _validate_ident(collection)
        row = self._conn.execute(
            f'SELECT 1 FROM "{_REGISTRY_TABLE}" WHERE name = ?',
            [collection],
        ).fetchone()
        return row is not None

    def upsert_chunks(self, collection: str, chunks: Sequence[ChunkRecord]) -> int:
        tbl = self._ensure_collection(collection)
        if not chunks:
            return 0
        rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.source,
                c.content,
                [float(x) for x in c.embedding],
                json.dumps(c.metadata, ensure_ascii=False),
            )
            for c in chunks
        ]
        self._conn.executemany(
            f"""
            INSERT OR REPLACE INTO "{tbl}"
            (chunk_id, doc_id, source, content, embedding, metadata)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        return len(rows)

    def show_collections(self) -> list[CollectionInfo]:
        names = [
            row[0]
            for row in self._conn.execute(
                f'SELECT name FROM "{_REGISTRY_TABLE}" ORDER BY name'
            ).fetchall()
        ]
        infos: list[CollectionInfo] = []
        for name in names:
            tbl = _table_name(name)
            count_row = self._conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()
            count = int(count_row[0]) if count_row else 0
            infos.append(CollectionInfo(name=name, chunk_count=count))
        return infos

    def drop_collection(self, collection: str) -> bool:
        if not self._collection_exists(collection):
            return False
        tbl = _table_name(collection)
        self._conn.execute(f'DROP TABLE IF EXISTS "{tbl}"')
        self._conn.execute(
            f'DELETE FROM "{_REGISTRY_TABLE}" WHERE name = ?',
            [collection],
        )
        return True

    def explain_sql(self, plan: SelectPlan) -> str:
        tbl = _table_name(plan.collection)
        use_sql_where = plan.metadata_filter is not None and plan.filter_mode != "postfilter"
        where_sql = ""
        if use_sql_where and plan.metadata_filter is not None:
            clause, _ = _compile_predicate(plan.metadata_filter)
            where_sql = f" WHERE {clause}"

        if plan.search is not None and plan.search.kind in ("similar", "hybrid"):
            score_expr = "COALESCE(list_cosine_similarity(embedding, CAST(? AS DOUBLE[])), 0.0)"
            sql = (
                f"SELECT chunk_id, doc_id, source, content, metadata, "
                f"{score_expr} AS vec_score "
                f'FROM "{tbl}"{where_sql}'
            )
        else:
            sql = f'SELECT chunk_id, doc_id, source, content, metadata FROM "{tbl}"{where_sql}'

        if plan.search is None and plan.candidate_limit is not None:
            sql += f" LIMIT {plan.candidate_limit}"
        return sql

    def query(
        self,
        plan: SelectPlan,
        query_embedding: Sequence[float] | None = None,
    ) -> list[SearchHit]:
        if not self._collection_exists(plan.collection):
            raise KeyError(f"Collection '{plan.collection}' does not exist")

        tbl = _table_name(plan.collection)
        pushdown_filter = plan.metadata_filter is not None and plan.filter_mode != "postfilter"
        where_sql = ""
        where_params: list[Any] = []
        if pushdown_filter and plan.metadata_filter is not None:
            clause, where_params = _compile_predicate(plan.metadata_filter)
            where_sql = f" WHERE {clause}"

        search = plan.search
        if search is None:
            rows = self._conn.execute(
                f'SELECT chunk_id, doc_id, source, content, metadata FROM "{tbl}"{where_sql}',
                where_params,
            ).fetchall()
            hits = [self._row_to_hit(r, score=0.0) for r in rows]
        elif search.kind == "similar":
            if query_embedding is None:
                raise ValueError("query_embedding is required for SIMILAR TO search")
            vec_param = [float(x) for x in query_embedding]
            rows = self._conn.execute(
                f"""
                SELECT chunk_id, doc_id, source, content, metadata,
                       COALESCE(list_cosine_similarity(embedding, CAST(? AS DOUBLE[])), 0.0) AS s
                FROM "{tbl}"{where_sql}
                """,
                [vec_param, *where_params],
            ).fetchall()
            hits = [self._row_to_hit(r[:5], score=float(r[5])) for r in rows]
        elif search.kind == "keyword":
            rows = self._conn.execute(
                f'SELECT chunk_id, doc_id, source, content, metadata FROM "{tbl}"{where_sql}',
                where_params,
            ).fetchall()
            bm25 = _bm25_scores(search.query, [r[3] for r in rows])
            hits = [self._row_to_hit(r, score=s) for r, s in zip(rows, bm25, strict=True)]
        elif search.kind == "hybrid":
            if query_embedding is None:
                raise ValueError("query_embedding is required for HYBRID MATCH search")
            vec_param = [float(x) for x in query_embedding]
            rows = self._conn.execute(
                f"""
                SELECT chunk_id, doc_id, source, content, metadata,
                       COALESCE(list_cosine_similarity(embedding, CAST(? AS DOUBLE[])), 0.0) AS s
                FROM "{tbl}"{where_sql}
                """,
                [vec_param, *where_params],
            ).fetchall()
            vec_raw = [float(r[5]) for r in rows]
            bm25_raw = _bm25_scores(search.query, [r[3] for r in rows])
            vec_norm = _normalize_scores(vec_raw)
            bm25_norm = _normalize_scores(bm25_raw)
            vw = plan.vector_weight if plan.vector_weight is not None else 0.7
            bw = plan.bm25_weight if plan.bm25_weight is not None else 0.3
            total_w = vw + bw
            hits = [
                self._row_to_hit(r[:5], score=(vw * vn + bw * bn) / total_w)
                for r, vn, bn in zip(rows, vec_norm, bm25_norm, strict=True)
            ]
        else:
            raise ValueError(f"Unsupported search kind: {search.kind}")

        # Post-filter mode applies metadata filter after retrieval scoring
        if plan.metadata_filter is not None and plan.filter_mode == "postfilter":
            hits = [h for h in hits if _matches_predicate_in_memory(plan.metadata_filter, h)]

        hits = self._sort_hits(hits, plan)
        if plan.candidate_limit is not None:
            hits = hits[: plan.candidate_limit]
        return hits

    def _row_to_hit(self, row: tuple[Any, ...], score: float) -> SearchHit:
        raw_meta = row[4]
        metadata = json.loads(raw_meta) if isinstance(raw_meta, str) else dict(raw_meta or {})
        return SearchHit(
            chunk_id=str(row[0]),
            doc_id=str(row[1]),
            source=str(row[2]),
            content=str(row[3]),
            metadata=metadata,
            score=score,
        )

    def _sort_hits(self, hits: list[SearchHit], plan: SelectPlan) -> list[SearchHit]:
        if plan.order_by is not None:
            reverse = plan.order_by.direction == "DESC"
            expr = plan.order_by.expr
            if isinstance(expr, ScoreExpr):
                return sorted(hits, key=lambda h: h.score, reverse=reverse)
            if isinstance(expr, ColumnExpr):
                # Support ordering by SCORE() alias (e.g. SELECT SCORE() AS s ... ORDER BY s)
                score_aliases = {
                    p.alias for p in plan.projections if isinstance(p.expr, ScoreExpr) and p.alias
                }
                if expr.name in score_aliases:
                    return sorted(hits, key=lambda h: h.score, reverse=reverse)
                return sorted(
                    hits,
                    key=lambda h: (
                        _resolve_field(h, expr.name) is None,
                        _resolve_field(h, expr.name),
                    ),
                    reverse=reverse,
                )
        if plan.search is not None:
            return sorted(hits, key=lambda h: h.score, reverse=True)
        return hits

    def close(self) -> None:
        self._conn.close()
