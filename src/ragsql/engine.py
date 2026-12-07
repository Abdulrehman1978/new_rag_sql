"""Unified RAGSQL execution engine with semantic caching, adaptive reranking, and EXPLAIN."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

from ragsql.ast import ColumnExpr, ScoreExpr
from ragsql.backends import ChunkRecord, CollectionInfo, DuckDBBackend, SearchHit, StorageBackend
from ragsql.chunker import load_and_chunk
from ragsql.parser import parse
from ragsql.planner import (
    AskPlan,
    DropCollectionPlan,
    ExecutablePlan,
    ExplainPlan,
    IngestPlan,
    SelectPlan,
    ShowCollectionsPlan,
    build_plan,
)
from ragsql.providers import (
    EmbeddingProvider,
    LLMProvider,
    MockEmbeddingProvider,
    MockLLMProvider,
    MockRerankerProvider,
    RerankerProvider,
)

# --- Execution Results ---


@dataclass(frozen=True)
class IngestResult:
    collection: str
    files_loaded: int
    chunks_inserted: int
    embed_model: str


@dataclass(frozen=True)
class QueryResult:
    columns: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    cache_hit: bool = False
    rerank_skipped: bool = False


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    source: str
    score: float


@dataclass(frozen=True)
class AskResult:
    question: str
    answer: str
    model: str
    citations: tuple[Citation, ...] = ()
    cache_hit: bool = False


@dataclass(frozen=True)
class CollectionsResult:
    collections: tuple[CollectionInfo, ...]


@dataclass(frozen=True)
class DropResult:
    collection: str
    dropped: bool


@dataclass(frozen=True)
class ExplainStep:
    name: str
    detail: str
    duration_ms: float | None = None
    input_count: int | None = None
    output_count: int | None = None


ExecutableResult: TypeAlias = (
    IngestResult | QueryResult | AskResult | CollectionsResult | DropResult
)


@dataclass(frozen=True)
class ExplainResult:
    analyze: bool
    optimized: bool
    applied_rules: tuple[str, ...]
    backend_sql: str | None
    steps: tuple[ExplainStep, ...]
    total_ms: float | None = None
    result: ExecutableResult | None = None


ExecutionResult: TypeAlias = ExecutableResult | ExplainResult


# --- Semantic Cache ---


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class _CacheEntry:
    collection: str
    scope_key: str
    embedding: tuple[float, ...]
    value: Any


class _SemanticCache:
    """Simple in-memory cosine-similarity cache scoped by query signature."""

    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = threshold
        self._entries: list[_CacheEntry] = []

    def lookup(self, scope_key: str, embedding: Sequence[float]) -> Any | None:
        best_sim = -1.0
        best_val: Any | None = None
        for entry in self._entries:
            if entry.scope_key != scope_key:
                continue
            sim = _cosine_similarity(entry.embedding, embedding)
            if sim >= self.threshold and sim > best_sim:
                best_sim = sim
                best_val = entry.value
        return best_val

    def put(
        self,
        collection: str,
        scope_key: str,
        embedding: Sequence[float],
        value: Any,
    ) -> None:
        self._entries.append(
            _CacheEntry(
                collection=collection,
                scope_key=scope_key,
                embedding=tuple(embedding),
                value=value,
            )
        )

    def invalidate_collection(self, collection: str) -> None:
        self._entries = [e for e in self._entries if e.collection != collection]


# --- Engine ---


class Engine:
    """End-to-end RAGSQL query execution engine."""

    def __init__(
        self,
        *,
        backend: StorageBackend | None = None,
        embedder: EmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
        llm: LLMProvider | None = None,
        optimize: bool = True,
        semantic_cache_threshold: float = 0.95,
        base_dir: Path | None = None,
        allow_outside_root: bool = False,
    ) -> None:
        self.backend: StorageBackend = backend or DuckDBBackend()
        self.embedder: EmbeddingProvider = embedder or MockEmbeddingProvider()
        self.reranker: RerankerProvider = reranker or MockRerankerProvider()
        self.llm: LLMProvider = llm or MockLLMProvider()
        self.optimize = optimize
        self.base_dir = base_dir
        self.allow_outside_root = allow_outside_root
        self._cache = _SemanticCache(threshold=semantic_cache_threshold)

    def execute(self, sql: str, *, optimize: bool | None = None) -> ExecutionResult:
        """Parse, plan, optimize, and execute a RAGSQL statement."""
        use_opt = self.optimize if optimize is None else optimize
        stmt = parse(sql)
        plan = build_plan(stmt, optimize=use_opt)
        if isinstance(plan, ExplainPlan):
            return self._execute_explain(plan, optimized=use_opt)
        return self._execute_plan(plan, trace=None)

    def close(self) -> None:
        self.backend.close()

    # --- Internal Execution ---

    def _execute_plan(
        self,
        plan: ExecutablePlan,
        *,
        trace: list[ExplainStep] | None,
    ) -> ExecutableResult:
        if isinstance(plan, ShowCollectionsPlan):
            t0 = time.perf_counter()
            cols = tuple(self.backend.show_collections())
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="ShowCollections",
                        detail="List registered collections",
                        duration_ms=_elapsed_ms(t0),
                        output_count=len(cols),
                    )
                )
            return CollectionsResult(collections=cols)

        if isinstance(plan, DropCollectionPlan):
            t0 = time.perf_counter()
            dropped = self.backend.drop_collection(plan.collection)
            self._cache.invalidate_collection(plan.collection)
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="DropCollection",
                        detail=f"collection={plan.collection}",
                        duration_ms=_elapsed_ms(t0),
                    )
                )
            return DropResult(collection=plan.collection, dropped=dropped)

        if isinstance(plan, IngestPlan):
            return self._execute_ingest(plan, trace=trace)

        if isinstance(plan, SelectPlan):
            result, _ = self._execute_select(plan, trace=trace)
            return result

        if isinstance(plan, AskPlan):
            return self._execute_ask(plan, trace=trace)

        raise TypeError(f"Unsupported plan: {type(plan).__name__}")

    def _execute_ingest(
        self,
        plan: IngestPlan,
        *,
        trace: list[ExplainStep] | None,
    ) -> IngestResult:
        t0 = time.perf_counter()
        file_count, text_chunks = load_and_chunk(
            plan.source,
            size=plan.chunk_size,
            overlap=plan.chunk_overlap,
            base_dir=self.base_dir,
            allow_outside_root=self.allow_outside_root,
        )
        if trace is not None:
            trace.append(
                ExplainStep(
                    name="LoadAndChunk",
                    detail=f"source={plan.source!r}, size={plan.chunk_size}, "
                    f"overlap={plan.chunk_overlap}",
                    duration_ms=_elapsed_ms(t0),
                    input_count=file_count,
                    output_count=len(text_chunks),
                )
            )

        t1 = time.perf_counter()
        embed_model = plan.embed_model or "default"
        vectors = self.embedder.embed(
            [c.content for c in text_chunks],
            model=plan.embed_model,
        )
        if trace is not None:
            trace.append(
                ExplainStep(
                    name="EmbedChunks",
                    detail=f"model={embed_model}",
                    duration_ms=_elapsed_ms(t1),
                    input_count=len(text_chunks),
                    output_count=len(vectors),
                )
            )

        t2 = time.perf_counter()
        records = [
            ChunkRecord(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                source=chunk.source,
                content=chunk.content,
                embedding=vec,
                metadata=dict(plan.metadata),
            )
            for chunk, vec in zip(text_chunks, vectors, strict=True)
        ]
        inserted = self.backend.upsert_chunks(plan.collection, records)
        self._cache.invalidate_collection(plan.collection)
        if trace is not None:
            trace.append(
                ExplainStep(
                    name="UpsertChunks",
                    detail=f"collection={plan.collection}",
                    duration_ms=_elapsed_ms(t2),
                    input_count=len(records),
                    output_count=inserted,
                )
            )

        return IngestResult(
            collection=plan.collection,
            files_loaded=file_count,
            chunks_inserted=inserted,
            embed_model=embed_model,
        )

    def _execute_select(
        self,
        plan: SelectPlan,
        *,
        trace: list[ExplainStep] | None,
    ) -> tuple[QueryResult, list[SearchHit]]:
        query_embedding: tuple[float, ...] | None = None
        if plan.search is not None and (
            plan.search.kind in ("similar", "hybrid") or plan.use_semantic_cache
        ):
            t0 = time.perf_counter()
            query_embedding = self.embedder.embed([plan.search.query])[0]
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="EmbedQuery",
                        detail=f"kind={plan.search.kind}",
                        duration_ms=_elapsed_ms(t0),
                        input_count=1,
                        output_count=1,
                    )
                )

        scope_key = _select_cache_scope(plan)
        if plan.use_semantic_cache and query_embedding is not None:
            t_cache = time.perf_counter()
            cached = self._cache.lookup(scope_key, query_embedding)
            if cached is not None:
                cached_result, cached_hits = cached
                if trace is not None:
                    trace.append(
                        ExplainStep(
                            name="SemanticCacheLookup",
                            detail="HIT (skipped retrieval & rerank)",
                            duration_ms=_elapsed_ms(t_cache),
                            output_count=len(cached_hits),
                        )
                    )
                return (
                    QueryResult(
                        columns=cached_result.columns,
                        rows=cached_result.rows,
                        cache_hit=True,
                        rerank_skipped=cached_result.rerank_skipped,
                    ),
                    list(cached_hits),
                )
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="SemanticCacheLookup",
                        detail="MISS",
                        duration_ms=_elapsed_ms(t_cache),
                    )
                )

        t_ret = time.perf_counter()
        hits = self.backend.query(plan, query_embedding=query_embedding)
        if trace is not None:
            mode = plan.filter_mode or "none"
            search_kind = plan.search.kind if plan.search else "scan"
            trace.append(
                ExplainStep(
                    name="BackendRetrieval",
                    detail=f"collection={plan.collection}, search={search_kind}, "
                    f"filter_mode={mode}, limit={plan.candidate_limit}",
                    duration_ms=_elapsed_ms(t_ret),
                    output_count=len(hits),
                )
            )

        rerank_skipped = False
        if plan.rerank is not None and plan.search is not None:
            hits, rerank_skipped = self._apply_rerank(plan, hits, trace=trace)

        t_proj = time.perf_counter()
        columns, rows = _project_hits(plan, hits)
        if trace is not None:
            trace.append(
                ExplainStep(
                    name="Project",
                    detail=f"columns={list(columns)}",
                    duration_ms=_elapsed_ms(t_proj),
                    input_count=len(hits),
                    output_count=len(rows),
                )
            )

        result = QueryResult(
            columns=columns,
            rows=rows,
            cache_hit=False,
            rerank_skipped=rerank_skipped,
        )
        if plan.use_semantic_cache and query_embedding is not None:
            self._cache.put(plan.collection, scope_key, query_embedding, (result, list(hits)))
        return result, hits

    def _apply_rerank(
        self,
        plan: SelectPlan,
        hits: list[SearchHit],
        *,
        trace: list[ExplainStep] | None,
    ) -> tuple[list[SearchHit], bool]:
        assert plan.rerank is not None and plan.search is not None
        t0 = time.perf_counter()
        top_k = plan.rerank.top_k
        in_count = len(hits)

        if in_count <= 1:
            sliced = hits[:top_k]
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="Rerank",
                        detail="skipped (<= 1 candidate)",
                        duration_ms=_elapsed_ms(t0),
                        input_count=in_count,
                        output_count=len(sliced),
                    )
                )
            return sliced, True

        if plan.adaptive_rerank and plan.adaptive_rerank_margin is not None:
            margin = hits[0].score - hits[1].score
            if margin >= plan.adaptive_rerank_margin:
                sliced = hits[:top_k]
                if trace is not None:
                    trace.append(
                        ExplainStep(
                            name="AdaptiveRerank",
                            detail=f"skipped (top-1 margin {margin:.3f} >= "
                            f"{plan.adaptive_rerank_margin:.2f})",
                            duration_ms=_elapsed_ms(t0),
                            input_count=in_count,
                            output_count=len(sliced),
                        )
                    )
                return sliced, True

        ranked = self.reranker.rerank(
            plan.search.query,
            [h.content for h in hits],
            top_k=top_k,
            model=plan.rerank.model,
        )
        reranked_hits = [
            SearchHit(
                chunk_id=hits[idx].chunk_id,
                doc_id=hits[idx].doc_id,
                source=hits[idx].source,
                content=hits[idx].content,
                metadata=hits[idx].metadata,
                score=score,
            )
            for idx, score in ranked
        ]
        if trace is not None:
            model_name = plan.rerank.model or "default"
            trace.append(
                ExplainStep(
                    name="Rerank",
                    detail=f"model={model_name}, top_k={top_k}",
                    duration_ms=_elapsed_ms(t0),
                    input_count=in_count,
                    output_count=len(reranked_hits),
                )
            )
        return reranked_hits, False

    def _execute_ask(
        self,
        plan: AskPlan,
        *,
        trace: list[ExplainStep] | None,
    ) -> AskResult:
        model_name = plan.model or "default"
        ask_embedding: tuple[float, ...] | None = None
        ask_scope = _ask_cache_scope(plan)

        if plan.use_semantic_cache:
            t_emb = time.perf_counter()
            ask_embedding = self.embedder.embed([plan.question])[0]
            cached: AskResult | None = self._cache.lookup(ask_scope, ask_embedding)
            if cached is not None:
                if trace is not None:
                    trace.append(
                        ExplainStep(
                            name="AskSemanticCacheLookup",
                            detail="HIT (skipped context retrieval & LLM)",
                            duration_ms=_elapsed_ms(t_emb),
                        )
                    )
                return AskResult(
                    question=plan.question,
                    answer=cached.answer,
                    model=cached.model,
                    citations=cached.citations,
                    cache_hit=True,
                )
            if trace is not None:
                trace.append(
                    ExplainStep(
                        name="AskSemanticCacheLookup",
                        detail="MISS",
                        duration_ms=_elapsed_ms(t_emb),
                    )
                )

        _, context_hits = self._execute_select(plan.context, trace=trace)

        t_llm = time.perf_counter()
        answer = self.llm.generate(
            plan.question,
            [h.content for h in context_hits],
            model=plan.model,
        )
        if trace is not None:
            trace.append(
                ExplainStep(
                    name="LLMGenerate",
                    detail=f"model={model_name}, citations={plan.with_citations}",
                    duration_ms=_elapsed_ms(t_llm),
                    input_count=len(context_hits),
                    output_count=1,
                )
            )

        citations = (
            tuple(
                Citation(chunk_id=h.chunk_id, source=h.source, score=h.score)
                for h in context_hits
            )
            if plan.with_citations
            else ()
        )
        result = AskResult(
            question=plan.question,
            answer=answer,
            model=model_name,
            citations=citations,
            cache_hit=False,
        )
        if plan.use_semantic_cache and ask_embedding is not None:
            self._cache.put(plan.context.collection, ask_scope, ask_embedding, result)
        return result

    def _execute_explain(self, plan: ExplainPlan, *, optimized: bool) -> ExplainResult:
        inner = plan.plan
        applied_rules: tuple[str, ...] = ()
        backend_sql: str | None = None

        if isinstance(inner, SelectPlan):
            applied_rules = inner.applied_rules
            backend_sql = self.backend.explain_sql(inner)
        elif isinstance(inner, AskPlan):
            applied_rules = inner.applied_rules
            backend_sql = self.backend.explain_sql(inner.context)

        if not plan.analyze:
            planned_steps = _describe_planned_steps(inner)
            return ExplainResult(
                analyze=False,
                optimized=optimized,
                applied_rules=applied_rules,
                backend_sql=backend_sql,
                steps=tuple(planned_steps),
            )

        trace: list[ExplainStep] = []
        t_start = time.perf_counter()
        exec_result = self._execute_plan(inner, trace=trace)
        total_ms = _elapsed_ms(t_start)
        return ExplainResult(
            analyze=True,
            optimized=optimized,
            applied_rules=applied_rules,
            backend_sql=backend_sql,
            steps=tuple(trace),
            total_ms=total_ms,
            result=exec_result,
        )


# --- Helpers ---


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 3)


def _select_cache_scope(plan: SelectPlan) -> str:
    return repr(
        (
            "select",
            plan.collection,
            plan.metadata_filter,
            plan.search.kind if plan.search else None,
            plan.vector_weight,
            plan.bm25_weight,
            plan.candidate_limit,
            plan.rerank,
            plan.order_by,
            plan.projections,
        )
    )


def _ask_cache_scope(plan: AskPlan) -> str:
    return repr(
        (
            "ask",
            _select_cache_scope(plan.context),
            plan.model,
            plan.with_citations,
        )
    )


def _project_hits(
    plan: SelectPlan,
    hits: Sequence[SearchHit],
) -> tuple[tuple[str, ...], tuple[dict[str, Any], ...]]:
    if len(plan.projections) == 1 and plan.projections[0].expr == "*":
        cols = ("chunk_id", "doc_id", "source", "content", "score", "metadata")
        rows = tuple(
            {
                "chunk_id": h.chunk_id,
                "doc_id": h.doc_id,
                "source": h.source,
                "content": h.content,
                "score": h.score,
                "metadata": dict(h.metadata),
            }
            for h in hits
        )
        return cols, rows

    col_names: list[str] = []
    for proj in plan.projections:
        if isinstance(proj.expr, ScoreExpr):
            col_names.append(proj.alias or "score")
        elif isinstance(proj.expr, ColumnExpr):
            col_names.append(proj.alias or proj.expr.name)
        else:
            col_names.append("*")

    rows_list: list[dict[str, Any]] = []
    for h in hits:
        row: dict[str, Any] = {}
        for name, proj in zip(col_names, plan.projections, strict=True):
            if isinstance(proj.expr, ScoreExpr):
                row[name] = h.score
            elif isinstance(proj.expr, ColumnExpr):
                col = proj.expr.name
                if col == "chunk_id":
                    row[name] = h.chunk_id
                elif col == "doc_id":
                    row[name] = h.doc_id
                elif col == "source":
                    row[name] = h.source
                elif col == "content":
                    row[name] = h.content
                elif col == "metadata":
                    row[name] = dict(h.metadata)
                else:
                    row[name] = h.metadata.get(col)
        rows_list.append(row)
    return tuple(col_names), tuple(rows_list)


def _describe_planned_steps(plan: ExecutablePlan) -> list[ExplainStep]:
    if isinstance(plan, ShowCollectionsPlan):
        return [ExplainStep(name="ShowCollections", detail="List registered collections")]
    if isinstance(plan, DropCollectionPlan):
        return [ExplainStep(name="DropCollection", detail=f"collection={plan.collection}")]
    if isinstance(plan, IngestPlan):
        return [
            ExplainStep(
                name="LoadAndChunk",
                detail=f"source={plan.source!r}, size={plan.chunk_size}, "
                f"overlap={plan.chunk_overlap}",
            ),
            ExplainStep(name="EmbedChunks", detail=f"model={plan.embed_model or 'default'}"),
            ExplainStep(name="UpsertChunks", detail=f"collection={plan.collection}"),
        ]
    if isinstance(plan, SelectPlan):
        steps: list[ExplainStep] = []
        if plan.search is not None and (
            plan.search.kind in ("similar", "hybrid") or plan.use_semantic_cache
        ):
            steps.append(ExplainStep(name="EmbedQuery", detail=f"kind={plan.search.kind}"))
        if plan.use_semantic_cache:
            steps.append(ExplainStep(name="SemanticCacheLookup", detail="cosine >= threshold"))
        mode = plan.filter_mode or "none"
        search_kind = plan.search.kind if plan.search else "scan"
        steps.append(
            ExplainStep(
                name="BackendRetrieval",
                detail=f"collection={plan.collection}, search={search_kind}, "
                f"filter_mode={mode}, limit={plan.candidate_limit}",
            )
        )
        if plan.rerank is not None:
            name = "AdaptiveRerank" if plan.adaptive_rerank else "Rerank"
            steps.append(
                ExplainStep(
                    name=name,
                    detail=f"model={plan.rerank.model or 'default'}, top_k={plan.rerank.top_k}",
                )
            )
        steps.append(ExplainStep(name="Project", detail="Format output columns"))
        return steps
    if isinstance(plan, AskPlan):
        steps = []
        if plan.use_semantic_cache:
            steps.append(ExplainStep(name="AskSemanticCacheLookup", detail="cosine >= threshold"))
        steps.extend(_describe_planned_steps(plan.context))
        steps.append(
            ExplainStep(
                name="LLMGenerate",
                detail=f"model={plan.model or 'default'}, citations={plan.with_citations}",
            )
        )
        return steps
    return []
