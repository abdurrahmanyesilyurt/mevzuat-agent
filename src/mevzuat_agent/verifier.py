"""Deterministic citation verifier: the guardrail in front of ``record_finding``.

A finding is accepted only if every citation points at an article that exists, a paragraph (fıkra) that
exists in it, and a quote that appears in that paragraph. No LLM is involved: the check is a string match
after Unicode, whitespace and Turkish-aware case normalisation, so it is cheap, repeatable and cannot be
talked out of its decision by the text it checks.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from .rag import ArticleNotFound, RagClient

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "«": '"', "»": '"', " ": " "})
_ELLIPSIS = re.compile(r"\.\.\.|…|\[\.\.\.\]")


def turkish_lower(text: str) -> str:
    """``str.lower`` turns "I" into "i" and "İ" into "i̇" (two code points); Turkish needs "ı" and "i"."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = turkish_lower(text).translate(_QUOTES)
    return " ".join(text.split())


def normalize_article(article: str) -> str:
    """Accept "10", "Madde 10", "ek-2", "Ek Madde 2", "geçici 4" and return the mevzuat-rag key."""
    key = normalize(str(article))
    key = key.replace("geçici", "gecici").replace("madde", "").replace("md.", "")
    key = "-".join(key.replace("-", " ").split())
    return key


def marker(doc_id: str, article: str, paragraph: int) -> str:
    """Citation marker used in the report, e.g. "[6331 md. 10/1]" or "[6331 geçici md. 4/1]"."""
    if article.startswith("gecici-"):
        return f"[{doc_id} geçici md. {article[7:]}/{paragraph}]"
    if article.startswith("ek-"):
        return f"[{doc_id} ek md. {article[3:]}/{paragraph}]"
    return f"[{doc_id} md. {article}/{paragraph}]"


@dataclass
class Verification:
    ok: bool
    errors: list[str] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)  # normalised, with marker and citation

    def message(self) -> str:
        lines = ["Bulgu kaydedilmedi; atıf doğrulaması başarısız:"]
        lines += [f"- {e}" for e in self.errors]
        lines.append(
            "Atfı get_article çıktısındaki fıkra numarası ve kelimesi kelimesine alıntıyla düzeltip "
            "record_finding'i yeniden çağır."
        )
        return "\n".join(lines)


class CitationVerifier:
    def __init__(self, rag: RagClient, *, min_quote_chars: int = 20, max_shown_chars: int = 700) -> None:
        self.rag = rag
        self.min_quote_chars = min_quote_chars
        self.max_shown_chars = max_shown_chars

    async def verify(self, citations: list[dict[str, Any]]) -> Verification:
        result = Verification(ok=True)
        if not citations:
            result.errors.append("En az bir atıf gerekli.")
        for i, citation in enumerate(citations, 1):
            checked = await self._check(i, citation, result.errors)
            if checked:
                result.citations.append(checked)
        result.ok = not result.errors
        return result

    async def _check(self, i: int, c: dict[str, Any], errors: list[str]) -> dict[str, Any] | None:
        doc_id = str(c.get("doc_id", "")).strip()
        article = normalize_article(str(c.get("article", "")))
        paragraph = c.get("paragraph")
        quote = str(c.get("quote", ""))
        where = f"Atıf {i} ({doc_id} md. {article}/{paragraph})"
        try:
            data = await self.rag.get_article(doc_id, article)
        except ArticleNotFound:
            errors.append(f"{where}: {doc_id} sayılı metinde '{article}' maddesi yok.")
            return None
        paragraphs = {int(p["number"]): p["text"] for p in data["paragraphs"]}
        if paragraph not in paragraphs:
            numbers = ", ".join(str(n) for n in sorted(paragraphs))
            errors.append(f"{where}: bu maddede {paragraph}. fıkra yok; mevcut fıkralar: {numbers}.")
            return None
        wanted = normalize(quote)
        if len(wanted) < self.min_quote_chars:
            errors.append(f"{where}: alıntı en az {self.min_quote_chars} karakter olmalı.")
            return None
        if wanted not in normalize(paragraphs[paragraph]):
            if _ELLIPSIS.search(quote):  # the law text itself sometimes contains "(…)", so only now
                errors.append(f"{where}: alıntı kesintisiz olmalı, '...' ile kısaltılamaz.")
                return None
            elsewhere = [n for n, text in sorted(paragraphs.items()) if wanted in normalize(text)]
            hint = (
                f" Bu alıntı aynı maddenin {', '.join(map(str, elsewhere))}. fıkrasında geçiyor."
                if elsewhere
                else f" {paragraph}. fıkranın metni: «{_clip(paragraphs[paragraph], self.max_shown_chars)}»"
            )
            errors.append(f"{where}: alıntı bu fıkrada geçmiyor.{hint}")
            return None
        return {
            "doc_id": doc_id,
            "article": article,
            "paragraph": paragraph,
            "quote": quote.strip(),
            "marker": marker(doc_id, article, paragraph),
            "citation": f"{data.get('law', doc_id)} – {data.get('title') or ''}".strip(" –"),
        }


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + " …"
