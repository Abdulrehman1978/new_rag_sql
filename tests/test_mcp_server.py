import asyncio
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402

from ragsql import Engine  # noqa: E402
from ragsql.cli import _build_providers  # noqa: E402
from ragsql.mcp_server import build_server  # noqa: E402
from ragsql.providers import OpenAICompatEmbeddingProvider, OpenAICompatLLMProvider  # noqa: E402


def _write_docs(root: Path) -> None:
    docs = root / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text("연차 이월은 최대 5일까지 가능합니다.", encoding="utf-8")
    (docs / "remote.md").write_text("재택근무는 주 2회까지 신청할 수 있습니다.", encoding="utf-8")


def _call(server, sql: str):  # type: ignore[no-untyped-def]
    async def run():  # type: ignore[no-untyped-def]
        async with Client(server) as client:
            return await client.call_tool("execute", {"sql": sql})

    return asyncio.run(run())


def _text(result) -> str:  # type: ignore[no-untyped-def]
    return "\n".join(block.text for block in result.content)


def test_lists_single_execute_tool_with_syntax_guide() -> None:
    server = build_server(Engine())

    async def run():  # type: ignore[no-untyped-def]
        async with Client(server) as client:
            return await client.list_tools()

    tools = asyncio.run(run()).tools
    assert [t.name for t in tools] == ["execute"]
    assert "HYBRID MATCH" in (tools[0].description or "")
    assert tools[0].input_schema["required"] == ["sql"]


def test_execute_ingest_select_and_ask(tmp_path: Path) -> None:
    _write_docs(tmp_path)
    server = build_server(Engine(base_dir=tmp_path))

    ingest = _call(server, "INGEST FROM 'docs/*.md' INTO kb")
    assert not ingest.is_error
    assert "Ingested 2 chunk(s)" in _text(ingest)

    select = _call(
        server,
        "SELECT source, SCORE() AS score FROM kb WHERE content HYBRID MATCH '재택근무' LIMIT 1",
    )
    assert not select.is_error
    assert "docs/remote.md" in _text(select)

    ask = _call(
        server,
        "ASK '연차 이월 며칠?' WITH CONTEXT "
        "(SELECT content, source FROM kb WHERE content HYBRID MATCH '연차 이월' LIMIT 1) "
        "WITH CITATIONS",
    )
    assert not ask.is_error
    assert "Citations:" in _text(ask)
    assert "docs/leave.md" in _text(ask)


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELEC * FROM kb", "Syntax error"),
        ("SELECT * FROM kb LIMIT 5 RERANK TOP 3", "RERANK requires"),
        ("SELECT * FROM missing_collection", "does not exist"),
    ],
)
def test_errors_are_readable_by_agent(sql: str, expected: str) -> None:
    result = _call(build_server(Engine()), sql)
    assert result.is_error
    assert expected in _text(result)


def test_stdio_subprocess_mcp_end_to_end(tmp_path: Path) -> None:
    _write_docs(tmp_path)
    db_file = tmp_path / "agent_kb.duckdb"
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "ragsql.cli", "mcp", "--db", str(db_file)],
        cwd=str(tmp_path),
    )

    async def run() -> tuple[str, str]:
        async with Client(params) as client:
            r1 = await client.call_tool("execute", {"sql": "INGEST FROM 'docs/*.md' INTO kb"})
            r2 = await client.call_tool(
                "execute",
                {
                    "sql": (
                        "SELECT source, SCORE() AS s FROM kb "
                        "WHERE content HYBRID MATCH '연차 이월' LIMIT 1"
                    )
                },
            )
            return _text(r1), _text(r2)

    ingest_out, select_out = asyncio.run(run())
    assert "Ingested 2 chunk(s)" in ingest_out
    assert "docs/leave.md" in select_out
    assert db_file.exists()


def test_cli_provider_builder_options() -> None:
    assert _build_providers("mock", None, None) == {}

    ollama_kw = _build_providers("ollama", "bge-m3", "qwen2.5")
    assert isinstance(ollama_kw["embedder"], OpenAICompatEmbeddingProvider)
    assert isinstance(ollama_kw["llm"], OpenAICompatLLMProvider)
    assert ollama_kw["embedder"].base_url == "http://localhost:11434/v1"
    assert ollama_kw["embedder"].default_model == "bge-m3"
    assert ollama_kw["llm"].default_model == "qwen2.5"


def test_mcp_returns_full_chunk_content_untruncated(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    long_text = "연차 이월 규정 " + " ".join(f"word{i}" for i in range(60)) + " END_MARKER"
    assert len(long_text) > 200
    (docs / "long.md").write_text(long_text, encoding="utf-8")
    server = build_server(Engine(base_dir=tmp_path))

    _call(server, "INGEST FROM 'docs/*.md' INTO kb")
    result = _call(server, "SELECT content FROM kb WHERE content KEYWORD MATCH '연차' LIMIT 1")
    assert not result.is_error
    assert long_text in _text(result)

    explain = _call(
        server,
        "EXPLAIN ANALYZE SELECT content FROM kb WHERE content KEYWORD MATCH '연차' LIMIT 1",
    )
    assert long_text in _text(explain)


def test_mcp_ingest_outside_root_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "root").mkdir()
    (tmp_path / "secret.md").write_text("secret", encoding="utf-8")
    server = build_server(Engine(base_dir=tmp_path / "root"))
    for sql in ("INGEST FROM '../secret.md' INTO kb", "INGEST FROM '/etc/hosts' INTO kb"):
        result = _call(server, sql)
        assert result.is_error
        assert "outside the allowed root" in _text(result)


def test_execute_description_no_longer_advertises_absolute_paths() -> None:
    from ragsql.mcp_server import EXECUTE_DESCRIPTION

    assert "absolute paths also work" not in EXECUTE_DESCRIPTION
    assert "must stay inside" in EXECUTE_DESCRIPTION
