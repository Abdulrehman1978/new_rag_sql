from pathlib import Path

from ragsql import (
    AskResult,
    CollectionsResult,
    DropResult,
    Engine,
    ExplainResult,
    IngestResult,
    QueryResult,
)


def _create_sample_docs(root: Path) -> Path:
    docs = root / "sample_docs"
    docs.mkdir()
    (docs / "hr_leave.md").write_text(
        "우리 회사 연차 이월은 최대 5일까지 가능합니다. "
        "미사용 연차는 다음 해 3월까지 사용해야 합니다.",
        encoding="utf-8",
    )
    (docs / "remote_work.md").write_text(
        "재택근무는 주 2회까지 자유롭게 신청할 수 있습니다. 팀장 승인 후 적용됩니다.",
        encoding="utf-8",
    )
    (docs / "expense.md").write_text(
        "식대 및 교통비 경비 청구는 매월 말일까지 영수증을 첨부해 제출합니다.",
        encoding="utf-8",
    )
    return root


def test_e2e_scenarios_1_to_5(tmp_path: Path) -> None:
    _create_sample_docs(tmp_path)
    engine = Engine(base_dir=tmp_path)

    # Scenario 1: INGEST
    ingest_res = engine.execute(
        """
        INGEST FROM 'sample_docs/*.md'
        INTO company_docs
        CHUNK BY (size = 400, overlap = 50)
        EMBED USING 'mock-embed-v1'
        WITH METADATA (category = '사내규정', year = 2026);
        """
    )
    assert isinstance(ingest_res, IngestResult)
    assert ingest_res.collection == "company_docs"
    assert ingest_res.files_loaded == 3
    assert ingest_res.chunks_inserted == 3

    # SHOW COLLECTIONS
    show_res = engine.execute("SHOW COLLECTIONS;")
    assert isinstance(show_res, CollectionsResult)
    assert len(show_res.collections) == 1
    assert show_res.collections[0].name == "company_docs"
    assert show_res.collections[0].chunk_count == 3

    # Scenario 2: Metadata filter + Vector search
    vec_res = engine.execute(
        """
        SELECT chunk_id, content, source, SCORE() AS score
        FROM company_docs
        WHERE category = '사내규정'
          AND year >= 2025
          AND content SIMILAR TO '연차 이월 규정'
        LIMIT 2;
        """
    )
    assert isinstance(vec_res, QueryResult)
    assert vec_res.columns == ("chunk_id", "content", "source", "score")
    assert len(vec_res.rows) == 2
    assert "연차 이월" in vec_res.rows[0]["content"]
    assert vec_res.rows[0]["source"] == "sample_docs/hr_leave.md"

    # Scenario 3: Hybrid search + Rerank
    hyb_res = engine.execute(
        """
        SELECT chunk_id, content, source, SCORE() AS score
        FROM company_docs
        WHERE category = '사내규정'
          AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
        LIMIT 3
        RERANK BY 'mock-reranker-v1' TOP 2;
        """
    )
    assert isinstance(hyb_res, QueryResult)
    assert len(hyb_res.rows) == 2
    assert "최대 5일" in hyb_res.rows[0]["content"]

    # Scenario 4: ASK WITH CITATIONS
    ask_res = engine.execute(
        """
        ASK '우리 회사 연차 이월은 최대 며칠까지 가능해?'
        WITH CONTEXT (
            SELECT chunk_id, content, source
            FROM company_docs
            WHERE category = '사내규정'
              AND content HYBRID MATCH '연차 이월 최대 일수'
            LIMIT 3
            RERANK TOP 2
        )
        USING MODEL 'mock-llm-v1'
        WITH CITATIONS;
        """
    )
    assert isinstance(ask_res, AskResult)
    assert "최대 5일" in ask_res.answer
    assert ask_res.model == "mock-llm-v1"
    assert len(ask_res.citations) == 2
    assert ask_res.citations[0].source == "sample_docs/hr_leave.md"

    # Scenario 5: EXPLAIN & EXPLAIN ANALYZE
    explain_only = engine.execute(
        """
        EXPLAIN
        SELECT chunk_id, content, SCORE() AS score
        FROM company_docs
        WHERE content HYBRID MATCH '연차 이월'
        LIMIT 3
        RERANK TOP 2;
        """
    )
    assert isinstance(explain_only, ExplainResult)
    assert explain_only.analyze is False
    assert explain_only.result is None
    assert explain_only.backend_sql is not None
    assert "adaptive_rerank" in explain_only.applied_rules

    explain_analyze = engine.execute(
        """
        EXPLAIN ANALYZE
        SELECT chunk_id, content, SCORE() AS score
        FROM company_docs
        WHERE content HYBRID MATCH '재택근무 신청'
        LIMIT 3
        RERANK TOP 2;
        """
    )
    assert isinstance(explain_analyze, ExplainResult)
    assert explain_analyze.analyze is True
    assert explain_analyze.total_ms is not None and explain_analyze.total_ms >= 0.0
    assert isinstance(explain_analyze.result, QueryResult)
    assert all(step.duration_ms is not None for step in explain_analyze.steps)

    # DROP COLLECTION
    drop_res = engine.execute("DROP COLLECTION company_docs;")
    assert isinstance(drop_res, DropResult)
    assert drop_res.dropped is True
    engine.close()


def test_semantic_cache_hit_and_invalidation(tmp_path: Path) -> None:
    _create_sample_docs(tmp_path)
    engine = Engine(base_dir=tmp_path, optimize=True)
    engine.execute("INGEST FROM 'sample_docs/*.md' INTO docs;")

    sql = "SELECT chunk_id, content FROM docs WHERE content SIMILAR TO '연차 이월 최대' LIMIT 2;"
    first = engine.execute(sql)
    second = engine.execute(sql)
    assert isinstance(first, QueryResult) and first.cache_hit is False
    assert isinstance(second, QueryResult) and second.cache_hit is True
    assert second.rows == first.rows

    # Re-ingest invalidates cache
    engine.execute("INGEST FROM 'sample_docs/*.md' INTO docs;")
    third = engine.execute(sql)
    assert isinstance(third, QueryResult) and third.cache_hit is False
    engine.close()


def test_adaptive_rerank_skips_when_optimized_and_runs_when_unoptimized(tmp_path: Path) -> None:
    _create_sample_docs(tmp_path)
    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM 'sample_docs/*.md' INTO docs;")

    sql = (
        "SELECT chunk_id, content, SCORE() AS score FROM docs "
        "WHERE content HYBRID MATCH '연차 이월 최대 5일' LIMIT 3 RERANK TOP 2;"
    )
    opt_res = engine.execute(sql, optimize=True)
    unopt_res = engine.execute(sql, optimize=False)
    assert isinstance(opt_res, QueryResult)
    assert isinstance(unopt_res, QueryResult)
    # High top-1 margin triggers adaptive rerank skip when optimized
    assert opt_res.rerank_skipped is True
    assert unopt_res.rerank_skipped is False
    engine.close()
