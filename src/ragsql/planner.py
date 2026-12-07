"""Semantic validation and rule-based RAG query optimizer for RAGSQL v0.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypeAlias

from ragsql.ast import (
    AskStatement,
    BoolExpr,
    DropCollectionStatement,
    ExplainStatement,
    IngestStatement,
    OrderBy,
    Predicate,
    Projection,
    RagPredicate,
    RerankClause,
    ScalarValue,
    SelectStatement,
    ShowCollectionsStatement,
    Statement,
)

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_VECTOR_WEIGHT = 0.7
DEFAULT_BM25_WEIGHT = 0.3
ADAPTIVE_RERANK_MARGIN = 0.15


class PlanError(ValueError):
    """Raised when a parsed RAGSQL statement is semantically invalid."""


# --- Plans ---


@dataclass(frozen=True)
class IngestPlan:
    source: str
    collection: str
    chunk_size: int
    chunk_overlap: int
    embed_model: str | None = None
    metadata: dict[str, ScalarValue] = field(default_factory=dict)


@dataclass(frozen=True)
class SelectPlan:
    collection: str
    projections: tuple[Projection, ...]
    metadata_filter: Predicate | None = None
    search: RagPredicate | None = None
    vector_weight: float | None = None  # hybrid search only
    bm25_weight: float | None = None  # hybrid search only
    filter_mode: Literal["prefilter", "postfilter"] | None = None  # filter + search only
    candidate_limit: int | None = None  # first-stage candidates; None = unbounded
    rerank: RerankClause | None = None
    adaptive_rerank: bool = False
    adaptive_rerank_margin: float | None = None
    order_by: OrderBy | None = None
    use_semantic_cache: bool = False
    applied_rules: tuple[str, ...] = ()


@dataclass(frozen=True)
class AskPlan:
    question: str
    context: SelectPlan
    model: str | None = None
    with_citations: bool = False
    use_semantic_cache: bool = False
    applied_rules: tuple[str, ...] = ()  # ASK-level rules plus the context plan's rules


@dataclass(frozen=True)
class ShowCollectionsPlan:
    pass


@dataclass(frozen=True)
class DropCollectionPlan:
    collection: str


ExecutablePlan: TypeAlias = (
    IngestPlan | SelectPlan | AskPlan | ShowCollectionsPlan | DropCollectionPlan
)


@dataclass(frozen=True)
class ExplainPlan:
    plan: ExecutablePlan
    analyze: bool = False


Plan: TypeAlias = ExecutablePlan | ExplainPlan


# --- Planning ---


def build_plan(stmt: Statement, *, optimize: bool = True) -> Plan:
    """Validate a statement and build its (optionally optimized) execution plan."""
    match stmt:
        case ExplainStatement():
            inner = build_plan(stmt.statement, optimize=optimize)
            assert not isinstance(inner, ExplainPlan)  # grammar forbids nested EXPLAIN
            return ExplainPlan(plan=inner, analyze=stmt.analyze)
        case IngestStatement():
            return _plan_ingest(stmt)
        case SelectStatement():
            return _plan_select(stmt, optimize)
        case AskStatement():
            return _plan_ask(stmt, optimize)
        case ShowCollectionsStatement():
            return ShowCollectionsPlan()
        case DropCollectionStatement():
            return DropCollectionPlan(collection=stmt.collection.lower())
    raise PlanError(f"Unsupported statement: {type(stmt).__name__}")


def _plan_ingest(stmt: IngestStatement) -> IngestPlan:
    opts = stmt.chunk_options
    unknown = set(opts) - {"size", "overlap"}
    if unknown:
        raise PlanError(f"Unknown CHUNK BY option(s): {', '.join(sorted(unknown))}")
    size = opts.get("size", DEFAULT_CHUNK_SIZE)
    overlap = opts.get("overlap", DEFAULT_CHUNK_OVERLAP)
    if type(size) is not int or type(overlap) is not int:  # excludes bool and float
        raise PlanError(f"CHUNK BY size/overlap must be integers, got {size!r}/{overlap!r}")
    if size <= 0:
        raise PlanError(f"CHUNK BY size must be > 0, got {size}")
    if not 0 <= overlap < size:
        raise PlanError(f"CHUNK BY overlap must satisfy 0 <= overlap < size, got {overlap}")
    return IngestPlan(
        source=stmt.source,
        collection=stmt.collection.lower(),
        chunk_size=size,
        chunk_overlap=overlap,
        embed_model=stmt.embed_model,
        metadata=dict(stmt.metadata),
    )


def _plan_select(stmt: SelectStatement, optimize: bool) -> SelectPlan:
    metadata_filter, search = _split_where(stmt.where)
    vector_weight, bm25_weight = _hybrid_weights(search)

    if stmt.limit is not None and stmt.limit <= 0:
        raise PlanError(f"LIMIT must be > 0, got {stmt.limit}")
    rerank = stmt.rerank
    if rerank is not None and search is None:
        raise PlanError(
            "RERANK requires a RAG search predicate "
            "(SIMILAR TO, KEYWORD MATCH, or HYBRID MATCH) in WHERE"
        )
    if rerank is not None and rerank.top_k <= 0:
        raise PlanError(f"RERANK TOP must be > 0, got {rerank.top_k}")
    if rerank is not None and stmt.limit is not None and stmt.limit < rerank.top_k:
        raise PlanError(
            f"LIMIT ({stmt.limit}) must be >= RERANK TOP ({rerank.top_k}): "
            "reranking cannot return more candidates than were retrieved"
        )

    rules: list[str] = []

    filter_mode: Literal["prefilter", "postfilter"] | None = None
    if metadata_filter is not None and search is not None:
        filter_mode = "prefilter" if optimize else "postfilter"
        if optimize:
            rules.append("metadata_prefilter_pushdown")

    use_semantic_cache = optimize and search is not None
    if use_semantic_cache:
        rules.append("semantic_cache_lookup")

    adaptive_rerank = optimize and rerank is not None
    if adaptive_rerank:
        rules.append("adaptive_rerank")

    candidate_limit = stmt.limit
    if candidate_limit is None and rerank is not None:
        if optimize:
            candidate_limit = max(rerank.top_k * 4, 20)
            rules.append("candidate_pruning")
        else:
            candidate_limit = max(rerank.top_k * 10, 100)

    return SelectPlan(
        # DuckDB table names are case-insensitive, so `Docs` and `docs` are one collection.
        collection=stmt.collection.lower(),
        projections=stmt.projections,
        metadata_filter=metadata_filter,
        search=search,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        filter_mode=filter_mode,
        candidate_limit=candidate_limit,
        rerank=rerank,
        adaptive_rerank=adaptive_rerank,
        adaptive_rerank_margin=ADAPTIVE_RERANK_MARGIN if adaptive_rerank else None,
        order_by=stmt.order_by,
        use_semantic_cache=use_semantic_cache,
        applied_rules=tuple(rules),
    )


def _plan_ask(stmt: AskStatement, optimize: bool) -> AskPlan:
    context = _plan_select(stmt.context, optimize)
    rules = context.applied_rules
    if optimize and "semantic_cache_lookup" not in rules:
        rules += ("semantic_cache_lookup",)
    return AskPlan(
        question=stmt.question,
        context=context,
        model=stmt.model,
        with_citations=stmt.with_citations,
        use_semantic_cache=optimize,
        applied_rules=rules,
    )


def _split_where(where: Predicate | None) -> tuple[Predicate | None, RagPredicate | None]:
    """Split WHERE into (metadata filter, RAG predicate), enforcing v0.1 constraints."""
    if where is None:
        return None, None
    if _count_rag(where) > 1:
        raise PlanError("At most one RAG search predicate is allowed per SELECT")

    conjuncts = _flatten_and(where)
    search: RagPredicate | None = None
    filters: list[Predicate] = []
    for pred in conjuncts:
        if isinstance(pred, RagPredicate):
            search = pred
        elif _count_rag(pred) > 0:
            raise PlanError(
                "A RAG search predicate must be AND-combined with metadata filters; "
                "OR-combining it is not supported"
            )
        else:
            filters.append(pred)

    if search is not None and search.column != "content":
        raise PlanError(
            f"RAG search predicates only support the 'content' column, got {search.column!r}"
        )

    if not filters:
        return None, search
    if len(filters) == 1:
        return filters[0], search
    return BoolExpr(op="AND", operands=tuple(filters)), search


def _flatten_and(pred: Predicate) -> list[Predicate]:
    if isinstance(pred, BoolExpr) and pred.op == "AND":
        return [p for operand in pred.operands for p in _flatten_and(operand)]
    return [pred]


def _count_rag(pred: Predicate) -> int:
    if isinstance(pred, RagPredicate):
        return 1
    if isinstance(pred, BoolExpr):
        return sum(_count_rag(p) for p in pred.operands)
    return 0


def _hybrid_weights(search: RagPredicate | None) -> tuple[float | None, float | None]:
    if search is None or search.kind != "hybrid":
        return None, None
    opts = search.options
    unknown = set(opts) - {"vector_weight", "bm25_weight"}
    if unknown:
        raise PlanError(f"Unknown HYBRID MATCH option(s): {', '.join(sorted(unknown))}")
    defaults = {"vector_weight": DEFAULT_VECTOR_WEIGHT, "bm25_weight": DEFAULT_BM25_WEIGHT}
    weights = []
    for name, default in defaults.items():
        value = opts.get(name, default)
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise PlanError(f"HYBRID MATCH {name} must be numeric, got {value!r}")
        if value < 0:
            raise PlanError(f"HYBRID MATCH {name} must be >= 0, got {value}")
        weights.append(float(value))
    if sum(weights) <= 0:
        raise PlanError("HYBRID MATCH weights must sum to > 0")
    return weights[0], weights[1]
