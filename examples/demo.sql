-- RAGSQL v0.1 End-to-End Demo Script

INGEST FROM 'examples/sample_docs/*.md'
INTO company_docs
CHUNK BY (size = 300, overlap = 40)
WITH METADATA (category = '사내규정', year = 2026);

SHOW COLLECTIONS;

EXPLAIN ANALYZE
SELECT chunk_id, source, content, SCORE() AS score
FROM company_docs
WHERE category = '사내규정'
  AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
LIMIT 10
RERANK TOP 2;

ASK '우리 회사 연차 이월은 최대 며칠까지 가능해?'
WITH CONTEXT (
    SELECT chunk_id, content, source
    FROM company_docs
    WHERE category = '사내규정'
      AND content HYBRID MATCH '연차 이월 최대 일수'
    LIMIT 10
    RERANK TOP 2
)
USING MODEL 'mock-llm-v1'
WITH CITATIONS;
