"""Read-only client for the mevzuat-rag API: ``GET /search`` and ``GET /articles/{doc_id}/{article}``."""

from __future__ import annotations

import asyncio
from typing import Any, Protocol
from urllib.parse import quote

import httpx


class RagError(Exception):
    """mevzuat-rag could not be reached or returned an unexpected response."""


class ArticleNotFound(RagError):
    pass


class RagClient(Protocol):
    async def search(self, query: str, k: int) -> list[dict[str, Any]]: ...

    async def get_article(self, doc_id: str, article: str) -> dict[str, Any]: ...


class HttpRagClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        # The first search after mevzuat-rag starts loads the embedding model (~20 s), hence the timeout.
        self._http = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout, transport=transport)

    async def search(self, query: str, k: int) -> list[dict[str, Any]]:
        data = await self._get("/search", params={"q": query, "k": k, "mode": "hybrid"})
        hits = data.get("hits")
        if not isinstance(hits, list):
            raise RagError("unexpected /search response: no 'hits' list")
        return hits

    async def get_article(self, doc_id: str, article: str) -> dict[str, Any]:
        path = f"/articles/{quote(doc_id, safe='')}/{quote(article, safe='')}"
        data = await self._get(path)
        if not isinstance(data.get("paragraphs"), list):
            raise RagError(f"unexpected {path} response: no 'paragraphs' list")
        return data

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            response = await self._http.get(path, params=params)
        except httpx.HTTPError as exc:
            raise RagError(f"mevzuat-rag unreachable ({type(exc).__name__}: {exc})") from exc
        if response.status_code == 404:
            raise ArticleNotFound(_detail(response) or f"{path} not found")
        if response.status_code >= 400:
            raise RagError(f"mevzuat-rag returned {response.status_code} for {path}: {_detail(response)}")
        return response.json()

    async def aclose(self) -> None:
        await self._http.aclose()


def _detail(response: httpx.Response) -> str:
    try:
        return str(response.json().get("detail", ""))
    except ValueError:
        return response.text[:200]


class CachedRag:
    """Per-run cache in front of any RagClient. Reads are idempotent, so a cached article is as good as a
    fresh one; concurrent requests for the same article share one fetch."""

    def __init__(self, inner: RagClient) -> None:
        self.inner = inner
        self._articles: dict[tuple[str, str], asyncio.Future[dict[str, Any]]] = {}

    async def search(self, query: str, k: int) -> list[dict[str, Any]]:
        return await self.inner.search(query, k)

    async def get_article(self, doc_id: str, article: str) -> dict[str, Any]:
        key = (doc_id, article)
        future = self._articles.get(key)
        if future is None:
            future = asyncio.ensure_future(self.inner.get_article(doc_id, article))
            self._articles[key] = future
        try:
            return await asyncio.shield(future)
        except Exception:
            # Do not cache failures (a 404 is cheap to repeat; a timeout may succeed next time).
            if self._articles.get(key) is future:
                del self._articles[key]
            raise
