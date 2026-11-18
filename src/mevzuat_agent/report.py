"""Report assembly. The lead agent writes the body; code adds what must not depend on a model: the
partial-run banner, the task status table and the appendix of verified quotes. When the lead cannot write
the report (budget, refusal, failure), a deterministic body is rendered from the verified findings."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .profile import CompanyProfile
from .store import Store

LAWS = {
    "6331": "6331 sayılı İş Sağlığı ve Güvenliği Kanunu",
    "16925": "İş Sağlığı ve Güvenliği Risk Değerlendirmesi Yönetmeliği",
    "4857": "4857 sayılı İş Kanunu",
    "6698": "6698 sayılı Kişisel Verilerin Korunması Kanunu",
    "2872": "2872 sayılı Çevre Kanunu",
}
STATUS_ORDER = ("eksik", "belirsiz", "uygun")
STATUS_LABEL = {"eksik": "Eksikler", "belirsiz": "Belirsizler", "uygun": "Uygun olanlar"}
TASK_STATUS = {
    "done": "tamamlandı",
    "max_turns": "tur sınırı",
    "no_progress": "ilerleme yok",
    "budget": "bütçe bitti",
    "refused": "reddedildi",
    "failed": "hata",
    "pending": "başlamadı",
    "running": "yarıda kaldı",
}


def _markers(finding: dict[str, Any]) -> str:
    return " ".join(dict.fromkeys(c["marker"] for c in finding["citations"]))


def render_findings(profile: CompanyProfile, findings: list[dict[str, Any]]) -> str:
    """Deterministic report body: grouped by law, gaps first, every line with its verified markers."""
    counts = {s: sum(1 for f in findings if f["applies"] and f["status"] == s) for s in STATUS_ORDER}
    not_applicable = sum(1 for f in findings if not f["applies"])
    lines = [
        f"# Uyum denetimi: {profile.name}",
        "",
        f"{profile.sector} · {profile.hazard_class.value} · {profile.employees} çalışan · "
        f"{len(profile.shifts)} vardiya",
        "",
        f"**Özet:** {counts['eksik']} eksik, {counts['belirsiz']} belirsiz, {counts['uygun']} uygun "
        "yükümlülük; "
        f"{not_applicable} yükümlülük bu şirkete uygulanmıyor.",
    ]
    by_law: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in findings:
        by_law[f["citations"][0]["doc_id"]].append(f)

    def gaps(doc: str) -> tuple[int, int]:
        items = by_law[doc]
        return (
            -sum(f["applies"] and f["status"] == "eksik" for f in items),
            list(LAWS).index(doc) if doc in LAWS else 99,
        )

    for doc in sorted(by_law, key=gaps):
        items = by_law[doc]
        lines += ["", f"## {LAWS.get(doc, doc)}"]
        for status in STATUS_ORDER:
            group = [f for f in items if f["applies"] and f["status"] == status]
            if not group:
                continue
            lines += ["", f"### {STATUS_LABEL[status]}"]
            for f in group:
                action = (
                    f" **Yapılacak:** {f['action']}" if status != "uygun" and f["action"].strip("—- ") else ""
                )
                lines.append(f"- **{f['obligation']}** {_markers(f)} — {f['reasoning']}{action}")
        skipped = [f for f in items if not f["applies"]]
        if skipped:
            lines += ["", "### Uygulanmayan"]
            lines += [f"- {f['obligation']} {_markers(f)} — {f['reasoning']}" for f in skipped]
    return "\n".join(lines)


def compose(
    store: Store,
    profile: CompanyProfile,
    body: str,
    *,
    written_by: str,
    partial_reasons: list[str],
) -> str:
    findings = store.findings()
    stats = store.task_stats()
    parts = []
    if partial_reasons:
        parts.append(
            "> **Kısmi rapor.** Denetim tamamlanmadı: "
            + "; ".join(partial_reasons)
            + ". Aşağıdaki bulgular doğrulanmıştır; tamamlanmayan iş kalemlerindeki yükümlülükler "
            "raporda eksik olabilir."
        )
    parts.append(body.strip())

    rows = ["| İş kalemi | Durum | Bulgu | Tur | Maliyet |", "|---|---|---|---|---|"]
    for task in store.tasks("worker"):
        s = stats.get(task.task_id, {})
        status = TASK_STATUS.get(task.status, task.status)
        if task.status != "done" and task.reason:
            status += f" ({task.reason})"
        rows.append(
            f"| {task.task_id} {task.title} | {status} | {s.get('findings', 0)} | {s.get('turns', 0)} | "
            f"${s.get('cost_usd', 0.0):.4f} |"
        )
    spent, tokens = store.spend()
    rejected = sum(s.get("rejected", 0) for s in stats.values())
    parts.append(
        "## Görev durumu\n\n"
        + "\n".join(rows)
        + f"\n\nÇalıştırma `{store.run_id}`: {len(findings)} doğrulanmış bulgu, "
        f"{rejected} atıf reddi, {tokens:,} token, ${spent:.4f}. Rapor gövdesi: {written_by}."
    )

    quotes = {}
    for f in findings:
        for c in f["citations"]:
            quotes.setdefault(c["marker"], c)
    if quotes:
        appendix = ["## Ek: doğrulanmış alıntılar", ""]
        appendix += [f"- {m} {c['citation']}: «{c['quote']}»" for m, c in quotes.items()]
        parts.append("\n".join(appendix))
    parts.append(
        "_Bu rapor mevzuat metinlerinin otomatik bir okumasıdır, hukuki danışmanlık değildir. Atıflar "
        "mevzuat-rag "
        "dizinindeki metinlere karşı doğrulanmıştır; metinlerin güncelliği o dizinin tarihine bağlıdır._"
    )
    return "\n\n".join(parts) + "\n"
