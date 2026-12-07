import pytest

from ragsql import build_plan, parse
from ragsql.backends import ChunkRecord, CollectionInfo, DuckDBBackend
from ragsql.planner import SelectPlan


def _sample_chunks() -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk_id="c1",
            doc_id="d1",
            source="hr_policy.md",
            content="우리 회사 연차 이월은 최대 5일까지 가능합니다.",
            embedding=(1.0, 0.0, 0.0),
            metadata={"category": "사내규정", "year": 2026, "active": True},
        ),
        ChunkRecord(
            chunk_id="c2",
            doc_id="d1",
            source="hr_policy.md",
            content="재택근무는 주 2회까지 신청할 수 있습니다.",
            embedding=(0.1, 0.9, 0.0),
            metadata={"category": "사내규정", "year": 2024, "active": True},
        ),
        ChunkRecord(
            chunk_id="c3",
            doc_id="d2",
            source="eng_guide.md",
            content="연차 이월 시스템 API 스펙과 배포 가이드입니다.",
            embedding=(0.95, 0.05, 0.0),
            metadata={"category": "개발가이드", "year": 2026, "active": True},
        ),
        ChunkRecord(
            chunk_id="c4",
            doc_id="d3",
            source="old_policy.md",
            content="과거 연차 이월 규정은 최대 3일이었습니다.",
            embedding=(0.8, 0.2, 0.0),
            metadata={"category": "사내규정", "year": 2023, "active": False},
        ),
    ]


def _select_plan(sql: str, optimize: bool = True) -> SelectPlan:
    p = build_plan(parse(sql), optimize=optimize)
    assert isinstance(p, SelectPlan)
    return p


def test_collection_lifecycle() -> None:
    backend = DuckDBBackend()
    assert backend.show_collections() == []

    inserted = backend.upsert_chunks("company_docs", _sample_chunks())
    assert inserted == 4
    assert backend.show_collections() == [CollectionInfo(name="company_docs", chunk_count=4)]

    # Upsert same chunk_id replaces without duplicating
    backend.upsert_chunks("company_docs", [_sample_chunks()[0]])
    assert backend.show_collections() == [CollectionInfo(name="company_docs", chunk_count=4)]

    assert backend.drop_collection("company_docs") is True
    assert backend.drop_collection("company_docs") is False
    assert backend.show_collections() == []
    backend.close()


def test_metadata_filter_and_vector_search() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("company_docs", _sample_chunks())

    sql = """
    SELECT chunk_id, content, SCORE() AS score
    FROM company_docs
    WHERE category = '사내규정'
      AND year >= 2024
      AND content SIMILAR TO '연차 이월'
    LIMIT 2;
    """
    hits = backend.query(_select_plan(sql, optimize=True), query_embedding=(1.0, 0.0, 0.0))
    assert [h.chunk_id for h in hits] == ["c1", "c2"]
    assert hits[0].score > hits[1].score
    backend.close()


def test_prefilter_and_postfilter_return_same_filtered_chunks() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("company_docs", _sample_chunks())

    sql = """
    SELECT chunk_id, content
    FROM company_docs
    WHERE category = '사내규정'
      AND active = true
      AND content SIMILAR TO '연차 이월'
    LIMIT 5;
    """
    pre = backend.query(_select_plan(sql, optimize=True), query_embedding=(1.0, 0.0, 0.0))
    post = backend.query(_select_plan(sql, optimize=False), query_embedding=(1.0, 0.0, 0.0))
    assert [h.chunk_id for h in pre] == ["c1", "c2"]
    assert [h.chunk_id for h in post] == ["c1", "c2"]

    assert "WHERE" in backend.explain_sql(_select_plan(sql, optimize=True))
    assert "WHERE" not in backend.explain_sql(_select_plan(sql, optimize=False))
    backend.close()


def test_keyword_bm25_search_korean() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("company_docs", _sample_chunks())

    sql = (
        "SELECT chunk_id, content FROM company_docs "
        "WHERE content KEYWORD MATCH '재택근무 신청' LIMIT 2"
    )
    hits = backend.query(_select_plan(sql))
    assert hits[0].chunk_id == "c2"
    assert hits[0].score > 0.0
    backend.close()


def test_hybrid_search_combines_vector_and_bm25() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("company_docs", _sample_chunks())

    sql = """
    SELECT chunk_id, content
    FROM company_docs
    WHERE content HYBRID MATCH '재택근무' (vector_weight = 0.2, bm25_weight = 0.8)
    LIMIT 3;
    """
    # Query embedding leans toward c1, but BM25 weight (0.8) strongly favors c2
    hits = backend.query(_select_plan(sql), query_embedding=(1.0, 0.0, 0.0))
    assert hits[0].chunk_id == "c2"
    backend.close()


def test_in_predicate_and_order_by_alias() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("company_docs", _sample_chunks())

    sql = """
    SELECT chunk_id, SCORE() AS rel
    FROM company_docs
    WHERE category IN ('사내규정', '개발가이드')
      AND content SIMILAR TO '연차'
    ORDER BY rel ASC
    LIMIT 4;
    """
    hits = backend.query(_select_plan(sql), query_embedding=(1.0, 0.0, 0.0))
    assert len(hits) == 4
    assert hits[0].score <= hits[-1].score
    backend.close()


def test_query_nonexistent_collection_raises() -> None:
    backend = DuckDBBackend()
    with pytest.raises(KeyError, match="does not exist"):
        backend.query(_select_plan("SELECT * FROM missing_col"))
    backend.close()
