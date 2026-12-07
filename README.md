# RAGSQL

> **RAG-native SQL query language & rule-based query optimizer engine** — run local hybrid retrieval (Vector + BM25), adaptive reranking, LLM generation with citations, and `EXPLAIN ANALYZE` profiling without managing a separate database server.

---

## Why RAGSQL?

Relational databases are fast because developers declare *what* they want in SQL while a **Query Optimizer** decides *how* to execute it efficiently. In contrast, most RAG pipelines are written as imperative glue code with no query planner, no automatic optimization, and poor observability.

**RAGSQL** brings declarative SQL + a rule-based query optimizer to local RAG:

- **Declarative RAG Pipeline**: `INGEST`, `SELECT` (`SIMILAR TO`, `KEYWORD MATCH`, `HYBRID MATCH`, `RERANK`), `ASK ... WITH CITATIONS`, and `EXPLAIN ANALYZE` in one cohesive syntax.
- **Rule-Based Query Optimizer (`optimize=True/False`)**:
  1. **Metadata Pre-Filter Pushdown**: Pushes metadata predicates into DuckDB before vector/BM25 scoring (`prefilter` vs `postfilter`).
  2. **Semantic Cache Lookup**: Reuses cached results for identical or semantically equivalent queries (cosine >= threshold), with automatic collection invalidation on `INGEST` / `DROP`.
  3. **Adaptive Reranking**: Skips expensive cross-encoder reranking when top-1 candidate margin already exceeds confidence threshold.
  4. **Candidate Pruning**: Automatically chooses optimal first-stage candidate fetch size (`max(top_k * 4, 20)`) when `LIMIT` is omitted.
- **Zero Server Overhead**: Runs locally on embedded **DuckDB** (in-memory or file-backed) with deterministic offline Mock providers out of the box, plus zero-dependency OpenAI/Ollama-compatible HTTP providers.

---

## Architecture

```
[RAGSQL Query]
      │
      ▼
1. Parser (Lark LALR(1) EBNF → Immutable AST)
      │
      ▼
2. Planner & Rule-Based Optimizer (optimize=True / False)
   ├── Metadata Pre-Filter Pushdown
   ├── Semantic Cache Lookup
   ├── Candidate Pruning
   └── Adaptive Reranking
      │
      ├──► StorageBackend (DuckDB: Metadata Filter + Cosine Vector + Korean/EN BM25 + Hybrid)
      └──► AI Providers (Mock offline / OpenAI / Ollama `/v1` via env vars)
      │
      ▼
3. Structured Result (QueryResult / AskResult + Citations / EXPLAIN ANALYZE report)
```

---

## Quickstart (1 Minute)

```bash
git clone https://github.com/jinwoo1125/new_rag_sql.git
cd new_rag_sql
uv sync --extra dev

# Run the end-to-end sample demo (works completely offline without API keys)
uv run ragsql -f examples/demo.sql

# Or start the interactive shell
uv run ragsql
```

### Python API

```python
from ragsql import Engine

engine = Engine()  # DuckDB (:memory:) + offline deterministic Mock providers

engine.execute("""
    INGEST FROM 'examples/sample_docs/*.md'
    INTO company_docs
    CHUNK BY (size = 300, overlap = 40)
    WITH METADATA (category = '사내규정', year = 2026);
""")

result = engine.execute("""
    ASK '우리 회사 연차 이월은 최대 며칠까지 가능해?'
    WITH CONTEXT (
        SELECT chunk_id, content, source
        FROM company_docs
        WHERE category = '사내규정'
          AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
        LIMIT 10
        RERANK TOP 2
    )
    WITH CITATIONS;
""")
print(result.answer)
print(result.citations)
```

### Connecting OpenAI or Local Ollama

API keys are **never hardcoded** — pass them only via environment variables (`OPENAI_API_KEY`) or connect to a local Ollama endpoint:

```python
from ragsql import Engine
from ragsql.providers import OpenAICompatEmbeddingProvider, OpenAICompatLLMProvider

# OpenAI (reads OPENAI_API_KEY from environment)
engine = Engine(
    embedder=OpenAICompatEmbeddingProvider(default_model="text-embedding-3-small"),
    llm=OpenAICompatLLMProvider(default_model="gpt-4o-mini"),
)

# Local Ollama (no API key required)
local_engine = Engine(
    embedder=OpenAICompatEmbeddingProvider(
        base_url="http://localhost:11434/v1",
        default_model="nomic-embed-text",
    ),
    llm=OpenAICompatLLMProvider(
        base_url="http://localhost:11434/v1",
        default_model="llama3.2",
    ),
)
```

---

## `EXPLAIN ANALYZE` Example

```sql
EXPLAIN ANALYZE
SELECT chunk_id, source, content, SCORE() AS score
FROM company_docs
WHERE category = '사내규정'
  AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
LIMIT 10
RERANK TOP 2;
```

```text
=== EXPLAIN ANALYZE (optimizer=ON) ===
Applied Rules: metadata_prefilter_pushdown, semantic_cache_lookup, adaptive_rerank
Backend SQL:   SELECT chunk_id, doc_id, source, content, metadata,
                      COALESCE(list_cosine_similarity(embedding, CAST(? AS DOUBLE[])), 0.0) AS vec_score
               FROM "col_company_docs"
               WHERE (json_extract_string(metadata, '$.category') = ?)
Steps:
  1. EmbedQuery: kind=hybrid [rows: 1->1 | 0.038 ms]
  2. SemanticCacheLookup: MISS [0.001 ms]
  3. BackendRetrieval: collection=company_docs, search=hybrid, filter_mode=prefilter, limit=10 [rows: -->4 | 0.989 ms]
  4. AdaptiveRerank: skipped (top-1 margin 0.834 >= 0.15) [rows: 4->2 | 0.003 ms]
  5. Project: columns=['chunk_id', 'source', 'content', 'score'] [rows: 2->2 | 0.008 ms]
Total Time: 1.076 ms
```

---

## Benchmark Results

Reproduce locally with:

```bash
uv run python benchmarks/run_eval.py
```

Measured on a 200-chunk synthetic Korean corpus across 5 categories (10 evaluation queries, DuckDB in-memory, offline Mock providers):

### 1. Retrieval Strategy Comparison (Top-3, `optimizer=OFF`)

| Strategy | Recall@3 | MRR | Avg Latency |
| :--- | :---: | :---: | :---: |
| Vector Only (`SIMILAR TO`) | 1.00 | 1.00 | 1.77 ms |
| BM25 Only (`KEYWORD MATCH`) | 1.00 | 1.00 | 2.54 ms |
| Hybrid (0.6 Vec + 0.4 BM25) | 1.00 | 1.00 | 3.03 ms |
| Hybrid + Rerank (`TOP 3`) | 1.00 | 1.00 | 3.16 ms |

### 2. Query Optimizer OFF vs ON (Metadata Filter + Hybrid + Rerank, 2 passes = 20 queries)

| Mode | Recall@3 | MRR | Avg Latency | p95 Latency | Cache Hits | Adaptive Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optimizer OFF** | 1.00 | 1.00 | 3.25 ms | 3.33 ms | 0 | 0 |
| **Optimizer ON** | 1.00 | 1.00 | **0.84 ms** | **1.60 ms** | 10 | 20 |

> **Result**: **3.85x faster** average latency with **0% accuracy loss** (even larger gains when using remote/GPU cross-encoders and LLM APIs).

---

## Development & Testing

```bash
uv run pytest
uv run ruff check .
```

See [docs/spec.md](docs/spec.md) for the full RAGSQL v0.1 grammar and EBNF specification.

## License

MIT License — see [LICENSE](LICENSE).
