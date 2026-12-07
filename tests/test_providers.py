import math
from pathlib import Path
from typing import Any

import pytest

from ragsql.chunker import chunk_text, load_and_chunk
from ragsql.providers import (
    MockEmbeddingProvider,
    MockLLMProvider,
    MockRerankerProvider,
    OpenAICompatEmbeddingProvider,
    OpenAICompatLLMProvider,
)


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_chunk_text_basic_and_overlap() -> None:
    text = "첫 번째 문장입니다. 두 번째 문장입니다. 세 번째 문장입니다."
    chunks = chunk_text(text, size=18, overlap=5)
    assert len(chunks) >= 2
    assert all(len(c) <= 18 for c in chunks)
    assert chunk_text("   ", size=100, overlap=10) == []


def test_chunk_text_validation() -> None:
    with pytest.raises(ValueError, match="size"):
        chunk_text("abc", size=0, overlap=0)
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("abc", size=10, overlap=10)


def test_load_and_chunk_uses_relative_source(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("연차 이월은 최대 5일입니다.", encoding="utf-8")
    (docs / "b.md").write_text("재택근무는 주 2회 가능합니다.", encoding="utf-8")

    file_count, chunks = load_and_chunk("docs/*.md", size=100, overlap=10, base_dir=tmp_path)
    assert file_count == 2
    assert len(chunks) == 2
    assert [c.source for c in chunks] == ["docs/a.md", "docs/b.md"]
    assert all(not Path(c.source).is_absolute() for c in chunks)

    with pytest.raises(FileNotFoundError):
        load_and_chunk("docs/*.txt", base_dir=tmp_path)


def test_mock_embedding_provider_deterministic_and_semantic() -> None:
    embedder = MockEmbeddingProvider(dim=64)
    v1, v2, v3 = embedder.embed(
        [
            "연차 이월 규정 최대 일수",
            "연차 이월은 최대 5일까지 가능합니다.",
            "점심 메뉴 추천 파스타",
        ]
    )
    assert v1 == embedder.embed(["연차 이월 규정 최대 일수"])[0]
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-6)
    assert _cosine(v1, v2) > _cosine(v1, v3)


def test_mock_reranker_and_llm() -> None:
    reranker = MockRerankerProvider()
    docs = [
        "재택근무는 주 2회 가능합니다.",
        "우리 회사 연차 이월은 최대 5일까지 가능합니다.",
        "회의실 예약 방법 안내입니다.",
    ]
    ranked = reranker.rerank("연차 이월 최대", docs, top_k=2)
    assert len(ranked) == 2
    assert ranked[0][0] == 1
    assert ranked[0][1] > ranked[1][1]

    llm = MockLLMProvider()
    answer = llm.generate("연차 이월 며칠?", [docs[1]])
    assert "최대 5일" in answer
    assert "찾지 못했습니다" in llm.generate("없는 질문", [])


def test_openai_compat_providers_require_key_for_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    embedder = OpenAICompatEmbeddingProvider()
    llm = OpenAICompatLLMProvider()
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        embedder.embed(["hello"])
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        llm.generate("hello", ["ctx"])


def test_openai_compat_providers_with_mocked_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    def fake_post_json(
        url: str,
        payload: dict[str, Any],
        *,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        _ = (api_key, timeout)
        captured.append((url, payload))
        if url.endswith("/embeddings"):
            return {"data": [{"index": 0, "embedding": [0.5, 0.5]}]}
        return {"choices": [{"message": {"content": "최대 5일입니다."}}]}

    monkeypatch.setattr("ragsql.providers.openai_compat._post_json", fake_post_json)

    embedder = OpenAICompatEmbeddingProvider(base_url="http://localhost:11434/v1")
    vecs = embedder.embed(["연차"], model="nomic-embed-text")
    assert vecs == [(0.5, 0.5)]

    llm = OpenAICompatLLMProvider(base_url="http://localhost:11434/v1")
    ans = llm.generate("연차 며칠?", ["연차 이월 최대 5일"], model="llama3.2")
    assert ans == "최대 5일입니다."
    assert captured[0][0] == "http://localhost:11434/v1/embeddings"
    assert captured[1][0] == "http://localhost:11434/v1/chat/completions"
