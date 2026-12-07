# RAGSQL

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **A RAG-native SQL query language and rule-based query optimizer engine** — run local hybrid retrieval (Vector + BM25), adaptive reranking, LLM answer generation with citations, and `EXPLAIN ANALYZE` profiling without managing a separate database server.

---

## What is RAGSQL?

Relational databases are fast and easy to reason about because developers declare *what* they want in SQL while a **Query Optimizer** decides *how* to execute it efficiently. In contrast, most RAG (Retrieval-Augmented Generation) pipelines are written as imperative glue code with no query planner, no automatic optimization, and poor observability.

**RAGSQL** brings declarative SQL and a rule-based query optimizer to local RAG workflows:

- **One Declarative Language for RAG**: Express document ingestion (`INGEST`), hybrid retrieval (`SIMILAR TO`, `KEYWORD MATCH`, `HYBRID MATCH`), reranking (`RERANK TOP K`), LLM generation (`ASK ... WITH CITATIONS`), and profiling (`EXPLAIN ANALYZE`) in clean SQL syntax.
- **Built-in Rule-Based Query Optimizer (`optimize=True/False`)**:
  1. **Metadata Pre-Filter Pushdown** — pushes metadata filters into DuckDB *before* vector/BM25 scoring (`prefilter` vs `postfilter`).
  2. **Semantic Cache Lookup** — serves repeated or semantically equivalent queries directly from cache (cosine similarity >= threshold), with automatic invalidation on `INGEST` / `DROP`.
  3. **Adaptive Reranking** — skips expensive cross-encoder reranking when the top-1 candidate margin already exceeds the confidence threshold.
  4. **Candidate Pruning** — automatically selects an optimal first-stage candidate fetch limit (`max(top_k * 4, 20)`) when `LIMIT` is omitted.
- **Zero Server Setup**: Runs embedded on **DuckDB** (`:memory:` or a single local `.duckdb` file), with deterministic offline Mock providers for instant testing and zero-dependency OpenAI/Ollama-compatible HTTP providers for real models.
- **Multilingual Tokenization**: Built-in Unicode + Hangul bigram BM25 and feature hashing work cleanly across both English and Korean corpora.

---

## Architecture

```text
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
      ├──► StorageBackend (DuckDB: Metadata Filter + Cosine Vector + BM25 + Hybrid)
      └──► AI Providers (Offline Mock / OpenAI / Local Ollama via `/v1`)
      │
      ▼
3. Structured Result (QueryResult / AskResult + Citations / EXPLAIN ANALYZE Report)
```

---

## Quickstart (1 Minute)

```bash
git clone https://github.com/jinwoo1125/new_rag_sql.git
cd new_rag_sql
uv sync --extra dev

# Run the end-to-end demo (works completely offline without API keys)
uv run ragsql -f examples/demo.sql

# Launch the interactive SQL shell
uv run ragsql
```

### Python API

```python
from ragsql import Engine

engine = Engine()  # Embedded DuckDB (:memory:) + offline deterministic Mock providers

engine.execute("""
    INGEST FROM 'docs/*.md'
    INTO knowledge_base
    CHUNK BY (size = 300, overlap = 40)
    WITH METADATA (category = 'policy', year = 2026);
""")

result = engine.execute("""
    ASK 'How many unused vacation days can be carried over?'
    WITH CONTEXT (
        SELECT chunk_id, content, source
        FROM knowledge_base
        WHERE category = 'policy'
          AND content HYBRID MATCH 'vacation carryover limit' (vector_weight = 0.6, bm25_weight = 0.4)
        LIMIT 10
        RERANK TOP 2
    )
    WITH CITATIONS;
""")

print(result.answer)
print(result.citations)
```

### Connecting OpenAI or Local Ollama

API keys are **never hardcoded** — pass them via environment variables (`OPENAI_API_KEY`) or connect to a local Ollama server:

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

## MCP Server (Claude Code, Antigravity, Claude Desktop)

RAGSQL ships with a local **stdio MCP server** (`ragsql mcp`) that exposes a single `execute(sql)` tool with embedded syntax documentation so AI agents can ingest, query, and profile RAG collections out of the box (no open network ports).

Install with the optional `mcp` extra:

```bash
uv sync --extra mcp
# or: pip install 'ragsql[mcp]'
```

### Claude Code

```bash
claude mcp add ragsql -- uv --directory /path/to/new_rag_sql run ragsql mcp --db ./ragsql.duckdb
```

### Antigravity (`~/.gemini/config/mcp_config.json`) & Claude Desktop

```json
{
  "mcpServers": {
    "ragsql": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/new_rag_sql",
        "run",
        "ragsql",
        "mcp",
        "--db",
        "/path/to/ragsql.duckdb",
        "--provider",
        "ollama"
      ]
    }
  }
}
```

Supported CLI & MCP flags:
- `--db <path>`: Persist collections to a local `.duckdb` file (default `:memory:`).
- `--provider mock|openai|ollama`: Choose offline deterministic mock (default), OpenAI (`OPENAI_API_KEY` env var), or local Ollama (`http://localhost:11434/v1`).
- `--embed-model <name>` / `--llm-model <name>`: Override default embedding or LLM model names.

---

## `EXPLAIN ANALYZE` Example

```sql
EXPLAIN ANALYZE
SELECT chunk_id, source, content, SCORE() AS score
FROM company_docs
WHERE category = 'policy'
  AND content HYBRID MATCH 'vacation carryover' (vector_weight = 0.6, bm25_weight = 0.4)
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
  1. EmbedQuery: kind=hybrid [rows: 1->1 | 0.036 ms]
  2. SemanticCacheLookup: MISS [0.001 ms]
  3. BackendRetrieval: collection=company_docs, search=hybrid, filter_mode=prefilter, limit=10 [rows: -->4 | 0.998 ms]
  4. AdaptiveRerank: skipped (top-1 margin 0.834 >= 0.15) [rows: 4->2 | 0.004 ms]
  5. Project: columns=['chunk_id', 'source', 'content', 'score'] [rows: 2->2 | 0.008 ms]
Total Time: 1.085 ms
```

---

## Benchmark Results

Reproduce locally with:

```bash
uv run python benchmarks/run_eval.py
```

Measured on a 200-chunk synthetic corpus across 5 categories (10 evaluation queries, embedded DuckDB, offline Mock providers):

### 1. Retrieval Strategy Comparison (Top-3, `optimizer=OFF`)

| Strategy | Recall@3 | MRR | Avg Latency |
| :--- | :---: | :---: | :---: |
| Vector Only (`SIMILAR TO`) | 1.00 | 1.00 | 1.45 ms |
| BM25 Only (`KEYWORD MATCH`) | 1.00 | 1.00 | 2.46 ms |
| Hybrid (0.6 Vec + 0.4 BM25) | 1.00 | 1.00 | 3.05 ms |
| Hybrid + Rerank (`TOP 3`) | 1.00 | 1.00 | 3.15 ms |

### 2. Query Optimizer OFF vs ON (Metadata Filter + Hybrid + Rerank, 2 passes = 20 queries)

| Mode | Recall@3 | MRR | Avg Latency | p95 Latency | Cache Hits | Adaptive Rerank Skips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optimizer OFF** | 1.00 | 1.00 | 3.26 ms | 3.37 ms | 0 | 0 |
| **Optimizer ON** | 1.00 | 1.00 | **0.82 ms** | **1.45 ms** | 10 | 20 |

> **Result**: **~3.9x faster** average latency with **0% accuracy loss** (even larger savings when paired with remote/GPU cross-encoders and LLM APIs).

---

## Contributing & Issues

Contributions, bug reports, and feature ideas are very welcome!

1. **Open an Issue**: Found a bug, grammar edge case, or want to propose a new optimizer rule or backend (e.g., `pgvector`, Qdrant, PDF loader, MCP server)? Feel free to open a GitHub Issue.
2. **Submit a Pull Request**:
   - Fork the repository and create a feature branch.
   - Keep changes focused and add unit tests for new behavior.
   - Make sure all checks pass before opening a PR:
     ```bash
     uv run pytest
     uv run ruff check .
     ```
   - Never commit API keys, `.env` files, or local database files.

See [docs/spec.md](docs/spec.md) for the full RAGSQL v0.1 language specification and EBNF grammar.

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
You are free to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the software with attribution.
