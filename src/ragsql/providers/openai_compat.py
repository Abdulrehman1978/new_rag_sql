"""Zero-dependency OpenAI-compatible HTTP providers (supports OpenAI, Ollama /v1, vLLM, etc.)."""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Sequence
from typing import Any


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _ensure_auth(base_url: str, api_key: str | None) -> None:
    is_local = "localhost" in base_url or "127.0.0.1" in base_url
    if not api_key and not is_local:
        raise RuntimeError("API key is required (set OPENAI_API_KEY environment variable).")


class OpenAICompatEmbeddingProvider:
    """Embedding provider for OpenAI-compatible `/embeddings` endpoints."""

    def __init__(
        self,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        default_model: str = "text-embedding-3-small",
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.default_model = default_model
        self.timeout = timeout

    def embed(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
    ) -> list[tuple[float, ...]]:
        if not texts:
            return []
        _ensure_auth(self.base_url, self._api_key)
        body = {"model": model or self.default_model, "input": list(texts)}
        resp = _post_json(
            f"{self.base_url}/embeddings",
            body,
            api_key=self._api_key,
            timeout=self.timeout,
        )
        items = sorted(resp["data"], key=lambda item: item["index"])
        return [tuple(float(v) for v in item["embedding"]) for item in items]


class OpenAICompatLLMProvider:
    """Chat completion provider for OpenAI-compatible `/chat/completions` endpoints."""

    def __init__(
        self,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        default_model: str = "gpt-4o-mini",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.default_model = default_model
        self.timeout = timeout

    def generate(
        self,
        question: str,
        contexts: Sequence[str],
        *,
        model: str | None = None,
    ) -> str:
        _ensure_auth(self.base_url, self._api_key)
        context_block = "\n\n".join(f"[{i + 1}] {ctx}" for i, ctx in enumerate(contexts))
        body = {
            "model": model or self.default_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Answer the user question concisely using only the provided context. "
                        "If the context does not contain the answer, say so."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {question}",
                },
            ],
            "temperature": 0.0,
        }
        resp = _post_json(
            f"{self.base_url}/chat/completions",
            body,
            api_key=self._api_key,
            timeout=self.timeout,
        )
        return str(resp["choices"][0]["message"]["content"]).strip()
