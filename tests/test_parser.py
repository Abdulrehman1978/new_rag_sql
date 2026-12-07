import pytest

from ragsql import ParseError, parse
from ragsql.ast import (
    AskStatement,
    BoolExpr,
    ColumnExpr,
    ComparisonPredicate,
    DropCollectionStatement,
    ExplainStatement,
    IngestStatement,
    InPredicate,
    OrderBy,
    Projection,
    RagPredicate,
    RerankClause,
    ScoreExpr,
    SelectStatement,
    ShowCollectionsStatement,
)


def test_parse_show_and_drop_collections() -> None:
    assert parse("SHOW COLLECTIONS;") == ShowCollectionsStatement()
    assert parse("show collections") == ShowCollectionsStatement()
    assert parse("DROP COLLECTION company_docs;") == DropCollectionStatement(
        collection="company_docs"
    )


def test_parse_ingest_minimal() -> None:
    stmt = parse("INGEST FROM './docs/*.md' INTO kb;")
    assert stmt == IngestStatement(source="./docs/*.md", collection="kb")


def test_parse_ingest_full_scenario_1() -> None:
    sql = """
    INGEST FROM './sample_docs/*.md'
    INTO company_docs
    CHUNK BY (size = 400, overlap = 50)
    EMBED USING 'mock-embed-v1'
    WITH METADATA (category = '사내규정', year = 2026, active = true);
    """
    stmt = parse(sql)
    assert stmt == IngestStatement(
        source="./sample_docs/*.md",
        collection="company_docs",
        chunk_options={"size": 400, "overlap": 50},
        embed_model="mock-embed-v1",
        metadata={"category": "사내규정", "year": 2026, "active": True},
    )


def test_parse_select_star_and_limit() -> None:
    stmt = parse("SELECT * FROM docs LIMIT 10;")
    assert stmt == SelectStatement(
        projections=(Projection(expr="*"),),
        collection="docs",
        limit=10,
    )


def test_parse_select_metadata_and_vector_scenario_2() -> None:
    sql = """
    SELECT chunk_id, content, source, SCORE() AS score
    FROM company_docs
    WHERE category = '사내규정'
      AND year >= 2025
      AND content SIMILAR TO '연차 이월 규정'
    LIMIT 5;
    """
    stmt = parse(sql)
    assert stmt == SelectStatement(
        projections=(
            Projection(expr=ColumnExpr("chunk_id")),
            Projection(expr=ColumnExpr("content")),
            Projection(expr=ColumnExpr("source")),
            Projection(expr=ScoreExpr(), alias="score"),
        ),
        collection="company_docs",
        where=BoolExpr(
            op="AND",
            operands=(
                ComparisonPredicate(column="category", op="=", value="사내규정"),
                ComparisonPredicate(column="year", op=">=", value=2025),
                RagPredicate(column="content", kind="similar", query="연차 이월 규정"),
            ),
        ),
        limit=5,
    )


def test_parse_select_keyword_match() -> None:
    sql = "SELECT content FROM docs WHERE content KEYWORD MATCH 'BM25 검색' LIMIT 3"
    stmt = parse(sql)
    assert isinstance(stmt, SelectStatement)
    assert stmt.where == RagPredicate(column="content", kind="keyword", query="BM25 검색")
    assert stmt.limit == 3


def test_parse_select_hybrid_and_rerank_scenario_3() -> None:
    sql = """
    SELECT chunk_id, content, source, SCORE() AS score
    FROM company_docs
    WHERE category = '사내규정'
      AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
    LIMIT 20
    RERANK BY 'mock-reranker-v1' TOP 5;
    """
    stmt = parse(sql)
    assert isinstance(stmt, SelectStatement)
    assert stmt.where == BoolExpr(
        op="AND",
        operands=(
            ComparisonPredicate(column="category", op="=", value="사내규정"),
            RagPredicate(
                column="content",
                kind="hybrid",
                query="연차 이월 최대 일수",
                options={"vector_weight": 0.6, "bm25_weight": 0.4},
            ),
        ),
    )
    assert stmt.limit == 20
    assert stmt.rerank == RerankClause(top_k=5, model="mock-reranker-v1")


def test_parse_select_rerank_without_model() -> None:
    sql = "SELECT content FROM docs WHERE content HYBRID MATCH '질문' RERANK TOP 3"
    stmt = parse(sql)
    assert isinstance(stmt, SelectStatement)
    assert stmt.rerank == RerankClause(top_k=3, model=None)


def test_parse_select_order_by_score_alias_and_func() -> None:
    stmt_alias = parse("SELECT content, SCORE() AS score FROM docs ORDER BY score DESC LIMIT 5")
    assert isinstance(stmt_alias, SelectStatement)
    assert stmt_alias.order_by == OrderBy(expr=ColumnExpr("score"), direction="DESC")

    stmt_func = parse("SELECT content FROM docs ORDER BY SCORE() ASC")
    assert isinstance(stmt_func, SelectStatement)
    assert stmt_func.order_by == OrderBy(expr=ScoreExpr(), direction="ASC")


def test_parse_complex_boolean_and_in_predicate() -> None:
    sql = """
    SELECT chunk_id
    FROM docs
    WHERE (category = 'hr' OR category = 'legal')
      AND lang IN ('ko', 'en')
      AND version != 1
      AND archived = false;
    """
    stmt = parse(sql)
    assert isinstance(stmt, SelectStatement)
    assert stmt.where == BoolExpr(
        op="AND",
        operands=(
            BoolExpr(
                op="OR",
                operands=(
                    ComparisonPredicate(column="category", op="=", value="hr"),
                    ComparisonPredicate(column="category", op="=", value="legal"),
                ),
            ),
            InPredicate(column="lang", values=("ko", "en")),
            ComparisonPredicate(column="version", op="!=", value=1),
            ComparisonPredicate(column="archived", op="=", value=False),
        ),
    )


def test_parse_ask_scenario_4() -> None:
    sql = """
    ASK '우리 회사 연차 이월은 최대 며칠까지 가능해?'
    WITH CONTEXT (
        SELECT chunk_id, content, source
        FROM company_docs
        WHERE category = '사내규정'
          AND content HYBRID MATCH '연차 이월 최대 일수'
        LIMIT 20
        RERANK TOP 5
    )
    USING MODEL 'gpt-4o-mini'
    WITH CITATIONS;
    """
    stmt = parse(sql)
    assert isinstance(stmt, AskStatement)
    assert stmt.question == "우리 회사 연차 이월은 최대 며칠까지 가능해?"
    assert stmt.model == "gpt-4o-mini"
    assert stmt.with_citations is True
    assert stmt.context.collection == "company_docs"
    assert stmt.context.limit == 20
    assert stmt.context.rerank == RerankClause(top_k=5, model=None)


def test_parse_ask_minimal() -> None:
    sql = "ASK '요약해줘' WITH CONTEXT (SELECT content FROM docs LIMIT 3)"
    stmt = parse(sql)
    assert isinstance(stmt, AskStatement)
    assert stmt.model is None
    assert stmt.with_citations is False


def test_parse_explain_and_explain_analyze_scenario_5() -> None:
    stmt_plain = parse("EXPLAIN SELECT * FROM docs LIMIT 5;")
    assert isinstance(stmt_plain, ExplainStatement)
    assert stmt_plain.analyze is False
    assert isinstance(stmt_plain.statement, SelectStatement)

    sql = """
    EXPLAIN ANALYZE
    SELECT chunk_id, content, SCORE() AS score
    FROM company_docs
    WHERE content HYBRID MATCH '연차 이월'
    LIMIT 10
    RERANK TOP 3;
    """
    stmt_analyze = parse(sql)
    assert isinstance(stmt_analyze, ExplainStatement)
    assert stmt_analyze.analyze is True
    assert isinstance(stmt_analyze.statement, SelectStatement)
    assert stmt_analyze.statement.rerank == RerankClause(top_k=3)


def test_parse_case_insensitivity_comments_and_escaped_quotes() -> None:
    sql = """
    -- case-insensitive keywords and SQL quote escaping
    select content
    from docs
    where title = 'It''s a RAG guide'
      and content similar to 'guide'
    limit 2;
    """
    stmt = parse(sql)
    assert isinstance(stmt, SelectStatement)
    assert stmt.where == BoolExpr(
        op="AND",
        operands=(
            ComparisonPredicate(column="title", op="=", value="It's a RAG guide"),
            RagPredicate(column="content", kind="similar", query="guide"),
        ),
    )


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   ",
        "SELECT FROM docs",
        "SELECT * docs",
        "SELECT UNKNOWN() FROM docs",
        "SELECT * FROM docs RERANK BY 'm'",
        "EXPLAIN EXPLAIN SELECT * FROM docs",
        "INGEST FROM './docs/*.md'",
        "ASK 'hi'",
        "SELECT * FROM docs WHERE title = 'unclosed",
    ],
)
def test_parse_invalid_queries_raise_parse_error_with_location(bad_sql: str) -> None:
    with pytest.raises(ParseError) as exc_info:
        parse(bad_sql)
    err = exc_info.value
    assert err.line is not None and err.line >= 1
    assert err.column is not None and err.column >= 1
