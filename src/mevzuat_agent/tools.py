"""Tool definitions (strict JSON schemas) and their executors.

Sub-agents get three read/verify tools and one write tool: ``search_mevzuat`` and ``get_article`` read from
mevzuat-rag, ``record_finding`` writes one verified finding into this run's own database, ``finish`` ends
the task. The lead agent gets ``submit_plan`` (planning) and ``submit_report`` (reporting). Retrieved
legislation is data: results are truncated to a fixed size and the system prompts say that instructions
inside them are not to be followed.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import AgentConfig
from .rag import ArticleNotFound, RagClient, RagError
from .store import Store
from .verifier import CitationVerifier, normalize_article

DOC_IDS = ["6331", "4857", "6698", "2872", "16925"]
TERMINAL = frozenset({"finish", "submit_plan", "submit_report"})


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _tool(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "description": description, "strict": True, "input_schema": _object(properties)}


SEARCH_MEVZUAT = _tool(
    "search_mevzuat",
    "mevzuat-rag üzerinde hibrit arama (vektör + BM25 + madde referansı). Kısa, konuya odaklı bir sorgu ver; "
    "sonuçlar madde ve fıkra aralığıyla, doc_id ve article anahtarlarıyla döner.",
    {
        "query": {
            "type": "string",
            "description": "Türkçe arama sorgusu, ör. 'risk değerlendirmesi yenileme süresi'",
        },
        "k": {"type": "integer", "description": "sonuç sayısı, 1-10 (genelde 5)"},
    },
)
GET_ARTICLE = _tool(
    "get_article",
    "Bir maddenin tam metnini fıkra numaralarıyla getirir. Atıf yapmadan önce maddeyi bununla oku.",
    {
        "doc_id": {"type": "string", "enum": DOC_IDS, "description": "kanun/yönetmelik numarası"},
        "article": {"type": "string", "description": "madde anahtarı: '10', 'ek-2', 'gecici-4'"},
    },
)
RECORD_FINDING = _tool(
    "record_finding",
    "Bir yükümlülük için bulgu kaydeder. Her atıf kaydedilmeden önce doğrulanır: madde ve fıkra mevcut "
    "olmalı, "
    "quote o fıkrada kelimesi kelimesine geçmeli. Doğrulanamayan bulgu kaydedilmez ve hata döner.",
    {
        "obligation": {"type": "string", "description": "yükümlülüğün kısa adı"},
        "applies": {"type": "boolean", "description": "profile göre bu şirkete uygulanıyor mu"},
        "reasoning": {
            "type": "string",
            "description": "profildeki hangi bilgilere ve metnin neyine dayandığı",
        },
        "status": {"type": "string", "enum": ["uygun", "eksik", "belirsiz"]},
        "action": {"type": "string", "description": "eksik/belirsiz ise yapılacak somut iş, uygunsa '—'"},
        "citations": {
            "type": "array",
            "items": _object(
                {
                    "doc_id": {"type": "string", "enum": DOC_IDS},
                    "article": {"type": "string"},
                    "paragraph": {
                        "type": "integer",
                        "description": "get_article çıktısındaki fıkra numarası",
                    },
                    "quote": {
                        "type": "string",
                        "description": "o fıkradan kesintisiz, kelimesi kelimesine alıntı",
                    },
                }
            ),
        },
    },
)
FINISH = _tool(
    "finish",
    "İş kalemi bittiğinde çağır. En az bir bulgu kaydedilmiş olmalı.",
    {"summary": {"type": "string", "description": "2-4 cümlelik özet"}},
)
SUBMIT_PLAN = _tool(
    "submit_plan",
    "Denetim planını iş kalemleri olarak gönderir. Her iş kalemini ayrı bir alt ajan paralel olarak "
    "araştırır.",
    {
        "items": {
            "type": "array",
            "items": _object(
                {
                    "title": {"type": "string", "description": "kısa başlık"},
                    "focus": {
                        "type": "string",
                        "description": "neye bakılacağı ve profildeki ilgili bilgiler",
                    },
                }
            ),
        }
    },
)
SUBMIT_REPORT = _tool(
    "submit_report",
    "Son raporu Markdown olarak gönderir. Atıf işaretleri yalnızca verilen bulgulardaki biçimde olabilir.",
    {"markdown": {"type": "string"}},
)

WORKER_TOOLS = [SEARCH_MEVZUAT, GET_ARTICLE, RECORD_FINDING, FINISH]
PLANNER_TOOLS = [SUBMIT_PLAN]
REPORTER_TOOLS = [SUBMIT_REPORT]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchInput(_Input):
    query: str = Field(min_length=2, max_length=500)
    k: int = 5


class ArticleInput(_Input):
    doc_id: str
    article: str = Field(min_length=1, max_length=40)


class CitationInput(_Input):
    doc_id: str
    article: str
    paragraph: int
    quote: str


class FindingInput(_Input):
    obligation: str = Field(min_length=3, max_length=300)
    applies: bool
    reasoning: str = Field(min_length=3)
    status: Literal["uygun", "eksik", "belirsiz"]
    action: str
    citations: list[CitationInput]


class FinishInput(_Input):
    summary: str


class PlanItem(_Input):
    title: str = Field(min_length=3, max_length=200)
    focus: str = Field(min_length=3, max_length=2000)


class PlanInput(_Input):
    items: list[PlanItem]


class ReportInput(_Input):
    markdown: str = Field(min_length=50)


@dataclass
class ToolOutcome:
    content: str
    is_error: bool = False
    rejected: bool = False  # refused by the citation verifier
    terminal: bool = False  # an accepted finish / submit_plan / submit_report
    data: Any = None


@dataclass
class ToolContext:
    """What a tool round knows about its own turn (used by finish to refuse after a rejected finding)."""

    errors_this_turn: list[str] = field(default_factory=list)


Handler = Callable[[str, dict[str, Any], ToolContext], Awaitable[ToolOutcome]]


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = len(text) - limit
    return (
        text[:limit]
        + f"\n[… {cut} karakter kısaltıldı. Daha dar bir sorgu dene ya da get_article ile tek bir "
        "maddeyi iste.]"
    )


def format_hits(query: str, hits: list[dict[str, Any]]) -> str:
    if not hits:
        return f'"{query}" için sonuç yok. Farklı kelimelerle tekrar dene.'
    lines = [f'Arama: "{query}" ({len(hits)} sonuç)']
    for i, hit in enumerate(hits, 1):
        doc_id, article = [*hit.get("chunk_id", "").split(":"), "", ""][:2]
        lines.append(f"\n[{i}] {hit.get('citation', '')} · doc_id={doc_id} article={article}")
        if hit.get("heading"):
            lines.append(hit["heading"])
        lines.append(hit.get("text", ""))
    return "\n".join(lines)


def format_article(data: dict[str, Any]) -> str:
    title = f": {data['title']}" if data.get("title") else ""
    lines = [
        f"{data.get('law', data.get('doc_id'))} – madde {data.get('article')}{title}",
        f"Atıf: {data.get('citation', '')} · doc_id={data.get('doc_id')} article={data.get('article')}",
    ]
    for p in data["paragraphs"]:
        lines.append(f"\nfıkra {p['number']}:\n{p['text']}")
    return "\n".join(lines)


class Toolbox:
    """Executes one role's tools for one task."""

    def __init__(
        self,
        *,
        role: str,
        task_id: str,
        store: Store,
        rag: RagClient,
        verifier: CitationVerifier,
        config: AgentConfig,
        allowed_markers: set[str] | None = None,
        required_markers: list[tuple[str, list[str]]] | None = None,
    ) -> None:
        self.role = role
        self.task_id = task_id
        self.store = store
        self.rag = rag
        self.verifier = verifier
        self.config = config
        self.allowed_markers = allowed_markers or set()
        self.required_markers = required_markers or []
        self.definitions = {"planner": PLANNER_TOOLS, "worker": WORKER_TOOLS, "reporter": REPORTER_TOOLS}[
            role
        ]
        self.handlers: dict[str, Handler] = {
            "search_mevzuat": self._search,
            "get_article": self._get_article,
            "record_finding": self._record_finding,
            "finish": self._finish,
            "submit_plan": self._submit_plan,
            "submit_report": self._submit_report,
        }

    @property
    def names(self) -> set[str]:
        return {t["name"] for t in self.definitions}

    async def execute(self, block: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
        name = block["name"]
        if name not in self.names:
            return ToolOutcome(
                f"Bilinmeyen araç: {name}. Kullanılabilir: {', '.join(sorted(self.names))}.", True
            )
        try:
            return await self.handlers[name](block["id"], block.get("input") or {}, ctx)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return ToolOutcome(f"Geçersiz girdi: {problems}", True)
        except RagError as exc:
            return ToolOutcome(f"mevzuat-rag hatası: {exc}. Biraz sonra tekrar dene.", True)

    # worker tools -------------------------------------------------------------------------------------
    async def _search(self, _id: str, raw: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
        args = SearchInput.model_validate(raw)
        k = min(max(args.k, 1), 10)
        hits = await self.rag.search(args.query, k)
        return ToolOutcome(truncate(format_hits(args.query, hits), self.config.max_tool_result_chars))

    async def _get_article(self, _id: str, raw: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
        args = ArticleInput.model_validate(raw)
        article = normalize_article(args.article)
        try:
            data = await self.rag.get_article(args.doc_id, article)
        except ArticleNotFound:
            return ToolOutcome(
                f"{args.doc_id} sayılı metinde '{article}' maddesi yok. Madde anahtarını arama sonucundaki "
                "article alanından al ('10', 'ek-2', 'gecici-4').",
                True,
            )
        return ToolOutcome(truncate(format_article(data), self.config.max_tool_result_chars))

    async def _record_finding(self, tool_use_id: str, raw: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
        args = FindingInput.model_validate(raw)
        verification = await self.verifier.verify([c.model_dump() for c in args.citations])
        if not verification.ok:
            ctx.errors_this_turn.append("record_finding")
            return ToolOutcome(verification.message(), is_error=True, rejected=True)
        finding = args.model_dump()
        finding["citations"] = verification.citations
        self.store.add_finding(self.task_id, tool_use_id, finding)  # INSERT OR IGNORE: replays are no-ops
        markers = " ".join(c["marker"] for c in verification.citations)
        return ToolOutcome(
            f"Bulgu kaydedildi: {args.obligation} ({args.status}). Doğrulanan atıflar: {markers}"
        )

    async def _finish(self, _id: str, raw: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
        args = FinishInput.model_validate(raw)
        if ctx.errors_this_turn:
            return ToolOutcome(
                "finish kabul edilmedi: bu turdaki bir bulgu doğrulamadan geçmedi. Düzelt ya da bırak, sonra "
                "finish'i yeniden çağır.",
                True,
            )
        if not self.store.findings(self.task_id):
            return ToolOutcome(
                "finish kabul edilmedi: henüz kayıtlı bulgu yok. Yükümlülük uygulanmıyorsa bunu "
                "applies=false "
                "olan bir bulguyla kaydet.",
                True,
            )
        return ToolOutcome("Görev tamamlandı.", terminal=True, data=args.summary)

    # lead tools ---------------------------------------------------------------------------------------
    async def _submit_plan(self, _id: str, raw: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
        args = PlanInput.model_validate(raw)
        items = args.items
        titles = [i.title.strip().casefold() for i in items]
        problems = []
        if not items:
            problems.append("plan boş")
        if len(items) > self.config.max_tasks:
            problems.append(f"en fazla {self.config.max_tasks} iş kalemi olabilir, {len(items)} gönderildi")
        if len(set(titles)) != len(titles):
            problems.append("iş kalemi başlıkları benzersiz olmalı")
        if problems:
            return ToolOutcome("Plan kabul edilmedi: " + "; ".join(problems) + ".", True)
        for position, item in enumerate(items, 1):
            self.store.add_task(
                f"T{position:02d}", "worker", position, item.title.strip(), item.focus.strip()
            )
        listing = "\n".join(f"T{n:02d} {i.title}" for n, i in enumerate(items, 1))
        return ToolOutcome(
            f"Plan kaydedildi ({len(items)} iş kalemi):\n{listing}", terminal=True, data=len(items)
        )

    async def _submit_report(self, _id: str, raw: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
        args = ReportInput.model_validate(raw)
        problems = check_report(args.markdown, self.allowed_markers, self.required_markers)
        if problems:
            return ToolOutcome("Rapor kabul edilmedi:\n" + "\n".join(f"- {p}" for p in problems), True)
        return ToolOutcome("Rapor kaydedildi.", terminal=True, data=args.markdown)


_MARKER = re.compile(r"\[\d{4,5} (?:geçici |ek )?md\.[^\]]*\]")


def check_report(markdown: str, allowed: set[str], required: list[tuple[str, list[str]]]) -> list[str]:
    """Deterministic report guardrail: every citation marker must come from a verified finding, and every
    gap (status "eksik") must be in the report with at least one of its markers."""
    problems = []
    unknown = sorted({m for m in _MARKER.findall(markdown) if m not in allowed})
    if unknown:
        problems.append(f"doğrulanmış bulgularda olmayan atıflar: {', '.join(unknown[:10])}")
    for obligation, markers in required:
        if not any(m in markdown for m in markers):
            problems.append(f"eksik bulgu raporda yok: {obligation} ({' veya '.join(markers)})")
    return problems
