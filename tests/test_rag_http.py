"""The HTTP client for mevzuat-rag, against httpx.MockTransport (no server needed)."""

import asyncio
import json

import httpx
import pytest

from mevzuat_agent.fakes import load_fixture_articles
from mevzuat_agent.rag import ArticleNotFound, CachedRag, HttpRagClient, RagError

ARTICLES = {a["key"]: a for a in load_fixture_articles()}


def handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/search":
        q = request.url.params
        hit = {
            "chunk_id": "6331:10:1-2",
            "citation": "6331 sayılı Kanun md. 10/1-2",
            "heading": "h",
            "text": "t",
        }
        return httpx.Response(200, json={"query": q["q"], "mode": q["mode"], "k": q["k"], "hits": [hit]})
    if request.url.path.startswith("/articles/"):
        _, _, doc_id, article = request.url.path.split("/")
        key = f"{doc_id}:{article}"
        if key in ARTICLES:
            return httpx.Response(200, json=ARTICLES[key])
        return httpx.Response(404, json={"detail": f"No article {article} in {doc_id}."})
    if request.url.path == "/boom":
        return httpx.Response(500, text="internal")
    return httpx.Response(404)


def client(transport=None):
    return HttpRagClient("http://rag.test/", transport=transport or httpx.MockTransport(handler))


def test_search_sends_hybrid_mode_and_k():
    seen = []

    def spy(request):
        seen.append(request)
        return handler(request)

    hits = asyncio.run(client(httpx.MockTransport(spy)).search("risk değerlendirmesi yenileme", 4))
    assert hits[0]["chunk_id"] == "6331:10:1-2"
    params = seen[0].url.params
    assert (params["q"], params["k"], params["mode"]) == ("risk değerlendirmesi yenileme", "4", "hybrid")
    assert seen[0].method == "GET" and seen[0].url.host == "rag.test"


def test_get_article_returns_paragraphs():
    data = asyncio.run(client().get_article("16925", "12"))
    assert data["citation"] == "16925 sayılı Yönetmelik md. 12/1-2"
    assert [p["number"] for p in data["paragraphs"]] == [1, 2]


def test_article_keys_with_dashes_are_kept_in_the_path():
    seen = []

    def spy(request):
        seen.append(request.url.path)
        return handler(request)

    asyncio.run(client(httpx.MockTransport(spy)).get_article("6331", "gecici-4"))
    assert seen == ["/articles/6331/gecici-4"]


def test_missing_article_raises_not_found():
    with pytest.raises(ArticleNotFound, match="No article 999"):
        asyncio.run(client().get_article("6331", "999"))


def test_server_and_network_errors_become_rag_errors():
    async def boom():
        return await client()._get("/boom")

    with pytest.raises(RagError, match="500"):
        asyncio.run(boom())

    def down(request):
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(RagError, match="unreachable"):
        asyncio.run(client(httpx.MockTransport(down)).search("x y", 3))


def test_unexpected_payload_is_an_error():
    transport = httpx.MockTransport(lambda r: httpx.Response(200, content=json.dumps({"results": []})))
    with pytest.raises(RagError, match="hits"):
        asyncio.run(client(transport).search("risk", 3))


def test_cached_rag_fetches_each_article_once():
    calls = []

    def spy(request):
        calls.append(request.url.path)
        return handler(request)

    async def scenario():
        rag = CachedRag(client(httpx.MockTransport(spy)))
        await asyncio.gather(*(rag.get_article("6331", "10") for _ in range(5)))
        with pytest.raises(ArticleNotFound):
            await rag.get_article("6331", "999")
        with pytest.raises(ArticleNotFound):
            await rag.get_article("6331", "999")  # failures are not cached

    asyncio.run(scenario())
    assert calls.count("/articles/6331/10") == 1 and calls.count("/articles/6331/999") == 2
