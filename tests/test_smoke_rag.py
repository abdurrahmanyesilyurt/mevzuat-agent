"""Optional: the real mevzuat-rag API. Skipped unless MEVZUAT_RAG_URL is set (e.g. http://127.0.0.1:8077)."""

import asyncio
import os

import pytest

from mevzuat_agent.fakes import load_fixture_articles
from mevzuat_agent.rag import ArticleNotFound, HttpRagClient
from mevzuat_agent.verifier import CitationVerifier

URL = os.environ.get("MEVZUAT_RAG_URL")
pytestmark = [pytest.mark.smoke, pytest.mark.skipif(not URL, reason="MEVZUAT_RAG_URL is not set")]


def test_real_api_search_articles_and_verifier():
    async def scenario():
        rag = HttpRagClient(URL, timeout=120)
        try:
            hits = await rag.search("risk değerlendirmesi kaç yılda bir yenilenir", 5)
            article = await rag.get_article("16925", "12")
            with pytest.raises(ArticleNotFound):
                await rag.get_article("6331", "999")
            quote = "tehlikeli ve az tehlikeli işyerlerinde sırasıyla en geç iki, dört ve altı yılda"
            verdict = await CitationVerifier(rag).verify(
                [{"doc_id": "16925", "article": "12", "paragraph": 1, "quote": quote}]
            )
            return hits, article, verdict
        finally:
            await rag.aclose()

    hits, article, verdict = asyncio.run(scenario())
    assert any(h["chunk_id"].startswith("16925:12:") for h in hits)
    assert article["key"] == "16925:12" and article["paragraphs"][0]["number"] == 1
    assert verdict.ok, verdict.errors


def test_fixtures_still_match_the_real_api():
    async def fetch(keys):
        rag = HttpRagClient(URL, timeout=120)
        try:
            return [await rag.get_article(*k.split(":")) for k in keys]
        finally:
            await rag.aclose()

    fixtures = load_fixture_articles()
    live = asyncio.run(fetch([a["key"] for a in fixtures]))
    for fixture, real in zip(fixtures, live, strict=True):
        assert fixture["paragraphs"] == real["paragraphs"], fixture["key"]
