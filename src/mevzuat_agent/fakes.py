"""Scripted stand-ins for Claude and mevzuat-rag, used by the tests and by ``mevzuat-agent demo``.

``ScriptedClaude`` has the ``client.beta.messages.create(**request)`` shape of ``anthropic.AsyncAnthropic``.
It routes each request to a per-role queue (``plan``, ``report`` or the work item id such as ``T01``) and
returns the next scripted response, built from the SDK's own content block types so they serialise exactly
like real ones. Token usage is derived from request size; it is not a measurement of anything.
``FakeRag`` serves articles copied verbatim from mevzuat-rag (``data/fixture_articles.json``).
"""

from __future__ import annotations

import asyncio
import copy
import itertools
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from importlib import resources
from types import SimpleNamespace
from typing import Any

from anthropic.types.beta import BetaTextBlock, BetaThinkingBlock, BetaToolUseBlock

from .rag import ArticleNotFound
from .verifier import normalize


class SimulatedCrash(BaseException):  # behaves like a kill, not like an error
    """Raised by a fake to emulate the process dying mid-run (not caught by the agent's error handling)."""


_ids = itertools.count(1)


def text(value: str) -> BetaTextBlock:
    return BetaTextBlock(type="text", text=value)


def thinking(signature: str | None = None) -> BetaThinkingBlock:
    """An empty thinking block (display "omitted") with an opaque signature, as Opus/Sonnet 5.5 return."""
    return BetaThinkingBlock(type="thinking", thinking="", signature=signature or f"sig-{next(_ids):05d}")


def tool_use(name: str, tool_input: dict[str, Any], tool_id: str | None = None) -> BetaToolUseBlock:
    return BetaToolUseBlock(
        type="tool_use", id=tool_id or f"toolu_{next(_ids):05d}", name=name, input=tool_input
    )


@dataclass
class FakeResponse:
    content: list[Any]
    stop_reason: str
    model: str = ""
    id: str = field(default_factory=lambda: f"msg_{next(_ids):05d}")
    usage: Any = None
    stop_details: Any = None


def reply(
    *blocks: Any, stop_reason: str | None = None, output_tokens: int | None = None, **kw: Any
) -> FakeResponse:
    if stop_reason is None:
        stop_reason = (
            "tool_use" if any(getattr(b, "type", None) == "tool_use" for b in blocks) else "end_turn"
        )
    response = FakeResponse(list(blocks), stop_reason, **kw)
    if output_tokens is not None:
        response.usage = SimpleNamespace(input_tokens=None, output_tokens=output_tokens)
    return response


def refusal(category: str = "cyber", explanation: str = "declined by a safety classifier") -> FakeResponse:
    return FakeResponse(
        [],
        "refusal",
        stop_details=SimpleNamespace(type="refusal", category=category, explanation=explanation),
    )


Step = FakeResponse | BaseException | Callable[[dict[str, Any]], "FakeResponse | BaseException"]


def route_of(request: dict[str, Any]) -> str:
    names = {t["name"] for t in request.get("tools", [])}
    if "submit_plan" in names:
        return "plan"
    if "submit_report" in names:
        return "report"
    first = request["messages"][0]["content"]
    body = (
        first if isinstance(first, str) else " ".join(b.get("text", "") for b in first if isinstance(b, dict))
    )
    match = re.search(r'<work_item id="([^"]+)"', body)
    return match.group(1) if match else "worker"


@dataclass
class Recorded:
    route: str
    request: dict[str, Any]
    messages_json: str  # the messages exactly as sent, for byte-level comparisons


class ScriptedClaude:
    def __init__(self, scripts: dict[str, list[Step]] | None = None, *, delay: float = 0.0) -> None:
        self.scripts: dict[str, list[Step]] = {k: list(v) for k, v in (scripts or {}).items()}
        self.delay = delay
        self.requests: list[Recorded] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def add(self, route: str, *steps: Step) -> None:
        self.scripts.setdefault(route, []).extend(steps)

    def remaining(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.scripts.items() if v}

    def requests_for(self, route: str) -> list[Recorded]:
        return [r for r in self.requests if r.route == route]

    async def create(self, **request: Any) -> FakeResponse:
        route = route_of(request)
        messages_json = json.dumps(request["messages"], ensure_ascii=False)
        self.requests.append(Recorded(route, copy.deepcopy(request), messages_json))
        queue = self.scripts.get(route)
        if not queue:
            raise AssertionError(f"ScriptedClaude: no scripted response left for {route!r}")
        step = queue.pop(0)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            if callable(step) and not isinstance(step, (FakeResponse, BaseException)):
                step = step(request)
            if isinstance(step, BaseException):
                raise step
            return _finalise(copy.deepcopy(step), request, messages_json)
        finally:
            self.in_flight -= 1


def _finalise(response: FakeResponse, request: dict[str, Any], messages_json: str) -> FakeResponse:
    response.model = response.model or request["model"]
    usage = response.usage or SimpleNamespace(input_tokens=None, output_tokens=None)
    prompt_chars = (
        len(messages_json) + len(request.get("system", "")) + len(json.dumps(request.get("tools", [])))
    )
    output_chars = sum(
        len(json.dumps(b.model_dump(mode="json"), ensure_ascii=False)) for b in response.content
    )
    response.usage = SimpleNamespace(
        input_tokens=usage.input_tokens if usage.input_tokens is not None else prompt_chars // 4,
        output_tokens=usage.output_tokens if usage.output_tokens is not None else 40 + output_chars // 4,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    return response


def load_fixture_articles() -> list[dict[str, Any]]:
    data = resources.files("mevzuat_agent").joinpath("data/fixture_articles.json").read_text(encoding="utf-8")
    return json.loads(data)["articles"]


class FakeRag:
    """In-memory mevzuat-rag: ``get_article`` serves the fixtures, ``search`` ranks their paragraphs by how
    many query word stems they contain. ``before`` is an optional async hook called before every request."""

    def __init__(
        self,
        articles: list[dict[str, Any]] | None = None,
        *,
        delay: float = 0.0,
        before: Callable[[str, tuple[Any, ...]], Awaitable[None]] | None = None,
    ) -> None:
        self.articles = {(a["doc_id"], a["article"]): a for a in (articles or load_fixture_articles())}
        self.delay = delay
        self.before = before
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def _enter(self, name: str, args: tuple[Any, ...]) -> None:
        self.calls.append((name, args))
        if self.before:
            await self.before(name, args)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(self.delay)

    async def search(self, query: str, k: int) -> list[dict[str, Any]]:
        await self._enter("search", (query, k))
        try:
            stems = {w[:5] for w in re.findall(r"\w+", normalize(query)) if len(w) >= 3}
            scored = []
            for (doc_id, article), a in self.articles.items():
                title = normalize(a.get("title") or "")
                for p in a["paragraphs"]:
                    body = normalize(p["text"]) + " " + title
                    score = sum(1 for s in stems if s in body)
                    if score:
                        scored.append((score, doc_id, article, p, a))
            scored.sort(key=lambda s: (-s[0], s[1], s[2], s[3]["number"]))
            return [
                {
                    "chunk_id": f"{doc_id}:{article}:{p['number']}",
                    "citation": a["citation"].rsplit("/", 1)[0] + f"/{p['number']}",
                    "heading": a["heading"],
                    "text": p["text"],
                    "score": float(score),
                    "url": a.get("url", ""),
                }
                for score, doc_id, article, p, a in scored[:k]
            ]
        finally:
            self.in_flight -= 1

    async def get_article(self, doc_id: str, article: str) -> dict[str, Any]:
        await self._enter("get_article", (doc_id, article))
        try:
            if (doc_id, article) not in self.articles:
                raise ArticleNotFound(f"No article {article} in {doc_id}.")
            return copy.deepcopy(self.articles[(doc_id, article)])
        finally:
            self.in_flight -= 1


# --- the demo scenario --------------------------------------------------------------------------------

RISK_RENEWAL_REAL = (
    "tehlike sınıfına göre çok tehlikeli, tehlikeli ve az tehlikeli işyerlerinde sırasıyla en geç "
    "iki, dört ve altı yılda bir yenilenir"
)
RISK_RENEWAL_FABRICATED = "çok tehlikeli işyerlerinde risk değerlendirmesi en geç iki yılda bir yenilenir"


def _finding(
    obligation: str, status: str, reasoning: str, action: str, *cites: tuple[str, str, int, str]
) -> dict:
    return {
        "obligation": obligation,
        "applies": True,
        "reasoning": reasoning,
        "status": status,
        "action": action,
        "citations": [{"doc_id": d, "article": a, "paragraph": p, "quote": q} for d, a, p, q in cites],
    }


def demo_scripts() -> tuple[dict[str, list[Step]], dict[str, list[Step]]]:
    """Lead and worker scripts for the metal workshop profile (profiles/metal-atolyesi.json)."""
    plan = reply(
        thinking(),
        text("Profili okudum; üç iş kalemiyle başlıyorum."),
        tool_use(
            "submit_plan",
            {
                "items": [
                    {
                        "title": "Risk değerlendirmesi ve yenileme süresi",
                        "focus": "Çok tehlikeli sınıf; son risk değerlendirmesi Mart 2023. "
                        "Yapma yükümlülüğü ve "
                        "yenileme süresi.",
                    },
                    {
                        "title": "Çalışan temsilcisi",
                        "focus": "60 çalışan; temsilci seçilmemiş. Kaç temsilci gerekir?",
                    },
                    {
                        "title": "KVKK aydınlatma ve VERBİS",
                        "focus": "Özlük, bordro ve sağlık raporları işleniyor; aydınlatma metni ve VERBİS "
                        "kaydı yok.",
                    },
                ]
            },
        ),
    )
    t01 = [
        reply(
            thinking(),
            tool_use(
                "search_mevzuat", {"query": "risk değerlendirmesi yenileme süresi çok tehlikeli", "k": 5}
            ),
            tool_use("get_article", {"doc_id": "6331", "article": "10"}),
            tool_use("get_article", {"doc_id": "16925", "article": "12"}),
        ),
        reply(
            thinking(),
            tool_use(
                "record_finding",
                _finding(
                    "Risk değerlendirmesinin yenilenmesi",
                    "eksik",
                    "Çok tehlikeli sınıfta; son değerlendirme Mart 2023, yenileme süresi aşılmış.",
                    "Risk değerlendirmesini yenile ve ekipte çalışan temsilcisine yer ver.",
                    ("16925", "12", 1, RISK_RENEWAL_FABRICATED),
                ),
            ),
        ),
        reply(
            thinking(),
            text("Alıntıyı fıkradan aynen kopyalayarak düzeltiyorum."),
            tool_use(
                "record_finding",
                _finding(
                    "Risk değerlendirmesinin yenilenmesi",
                    "eksik",
                    "Çok tehlikeli sınıfta; son değerlendirme Mart 2023, yenileme süresi aşılmış.",
                    "Risk değerlendirmesini yenile ve ekipte çalışan temsilcisine yer ver.",
                    ("16925", "12", 1, RISK_RENEWAL_REAL),
                ),
            ),
            tool_use(
                "record_finding",
                _finding(
                    "Risk değerlendirmesi yapma yükümlülüğü",
                    "uygun",
                    "Mart 2023'te risk değerlendirmesi yapılmış.",
                    "—",
                    (
                        "6331",
                        "10",
                        1,
                        "İşveren, iş sağlığı ve güvenliği yönünden risk değerlendirmesi yapmak veya "
                        "yaptırmakla yükümlüdür",
                    ),
                ),
            ),
        ),
        reply(
            tool_use(
                "finish",
                {"summary": "Risk değerlendirmesi var; çok tehlikeli sınıf için yenileme süresi geçmiş."},
            )
        ),
    ]
    t02 = [
        reply(thinking(), tool_use("get_article", {"doc_id": "6331", "article": "20"})),
        reply(
            tool_use(
                "record_finding",
                _finding(
                    "Çalışan temsilcisi görevlendirme",
                    "eksik",
                    "60 çalışan var (51-100 aralığı); temsilci seçilmemiş.",
                    "Seçimle iki çalışan temsilcisi görevlendir; seçimle belirlenemezse atama yap.",
                    ("6331", "20", 1, "Ellibir ile yüz arasında çalışanı bulunan işyerlerinde iki"),
                ),
            )
        ),
        reply(tool_use("finish", {"summary": "60 çalışan için iki çalışan temsilcisi gerekli; hiç yok."})),
    ]
    t03 = [
        reply(
            thinking(),
            tool_use("get_article", {"doc_id": "6698", "article": "10"}),
            tool_use("get_article", {"doc_id": "6698", "article": "16"}),
        ),
        reply(
            tool_use(
                "record_finding",
                _finding(
                    "Çalışanlara aydınlatma",
                    "eksik",
                    "Özlük, bordro ve sağlık verisi işleniyor; aydınlatma metni yok.",
                    "Çalışan aydınlatma metni hazırla ve işe girişte ver.",
                    (
                        "6698",
                        "10",
                        1,
                        "Kişisel verilerin elde edilmesi sırasında veri sorumlusu veya yetkilendirdiği "
                        "kişi, ilgili kişilere",
                    ),
                ),
            ),
            tool_use(
                "record_finding",
                _finding(
                    "Veri Sorumluları Siciline (VERBİS) kayıt",
                    "belirsiz",
                    "Kayıt yok; Kurulun istisna kriterlerine girip girmediği profilden anlaşılmıyor.",
                    "Kurulun güncel istisna kriterlerini kontrol et; kapsamdaysa kayıt yaptır.",
                    (
                        "6698",
                        "16",
                        2,
                        "veri işlemeye başlamadan önce Veri Sorumluları Siciline kaydolmak zorundadır",
                    ),
                ),
            ),
            tool_use(
                "finish",
                {"summary": "Aydınlatma metni eksik; VERBİS yükümlülüğü istisna kriterlerine bağlı."},
            ),
        ),
    ]
    lead = {"plan": [plan], "report": [scripted_report]}
    workers = {"T01": t01, "T02": t02, "T03": t03}
    return lead, workers


LABELS = {"eksik": "Eksik", "belirsiz": "Belirsiz", "uygun": "Uygun"}


def scripted_report(request: dict[str, Any]) -> FakeResponse:
    """A stand-in for the lead's report: reads the verified findings from the request and lays them out."""
    first = request["messages"][0]["content"]
    findings = json.loads(first.split("<verified_findings>\n", 1)[1].split("\n</verified_findings>", 1)[0])
    order = {"eksik": 0, "belirsiz": 1, "uygun": 2}
    lines = [
        "# Uyum denetimi raporu",
        "",
        "Bu rapor betikli test verisiyle üretildi; canlı bir model çıktısı değildir.",
    ]
    sections: dict[str, list[dict[str, Any]]] = {}
    for f in findings:
        sections.setdefault(f["atıflar"][0]["metin"].split(" – ")[0], []).append(f)
    for law, items in sections.items():
        lines += ["", f"## {law}", ""]
        for f in sorted(items, key=lambda f: order[f["durum"]]):
            marks = " ".join(c["işaret"] for c in f["atıflar"])
            action = "" if f["durum"] == "uygun" else f" Yapılacak: {f['yapılacak']}"
            lines.append(f"- **{LABELS[f['durum']]}: {f['yükümlülük']}** {marks}. {f['gerekçe']}{action}")
    return reply(thinking(), tool_use("submit_report", {"markdown": "\n".join(lines)}))
