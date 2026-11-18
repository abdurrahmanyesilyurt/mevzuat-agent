import asyncio

import pytest
from conftest import Q_RENEWAL_12_1, Q_RISK_10_1

from mevzuat_agent.fakes import FakeRag
from mevzuat_agent.verifier import CitationVerifier, marker, normalize, normalize_article, turkish_lower


def verify(*citations):
    return asyncio.run(CitationVerifier(FakeRag(), min_quote_chars=20).verify(list(citations)))


def cite(doc_id="6331", article="10", paragraph=1, quote=Q_RISK_10_1):
    return {"doc_id": doc_id, "article": article, "paragraph": paragraph, "quote": quote}


def test_turkish_lowercase():
    assert turkish_lower("İŞVEREN ISLAK") == "işveren ıslak"
    assert "İ".lower() != "i"  # why the helper exists: Python gives "i̇" (two code points)
    assert normalize("  İşveren,\n  iş   SAĞLIĞI ") == "işveren, iş sağlığı"


def test_accepts_verbatim_quote_with_case_and_whitespace_differences():
    shouted = "İŞVEREN, İŞ SAĞLIĞI VE   GÜVENLİĞİ\nYÖNÜNDEN RİSK DEĞERLENDİRMESİ YAPMAK"
    result = verify(cite(quote=shouted), cite("16925", "12", 1, Q_RENEWAL_12_1))
    assert result.ok, result.errors
    assert [c["marker"] for c in result.citations] == ["[6331 md. 10/1]", "[16925 md. 12/1]"]
    assert result.citations[0]["citation"].startswith("6331 sayılı İş Sağlığı ve Güvenliği Kanunu")


def test_rejects_fabricated_quote_and_shows_the_paragraph():
    result = verify(
        cite("16925", "12", 1, "çok tehlikeli işyerlerinde risk değerlendirmesi iki yılda bir yenilenir")
    )
    assert not result.ok
    assert "alıntı bu fıkrada geçmiyor" in result.errors[0]
    # the error shows the real paragraph text, so the agent can copy from it
    assert "sırasıyla en geç iki, dört ve altı yılda bir yenilenir" in result.errors[0]
    assert "record_finding" in result.message()


def test_points_to_the_paragraph_that_does_contain_the_quote():
    result = verify(cite(paragraph=2))
    assert not result.ok
    assert "1. fıkrasında geçiyor" in result.errors[0]


def test_rejects_missing_article_and_paragraph():
    assert "maddesi yok" in verify(cite(article="999")).errors[0]
    errors = verify(cite(paragraph=9)).errors
    assert "9. fıkra yok" in errors[0] and "1, 2, 3, 4" in errors[0]


def test_rejects_short_ellipsis_and_empty():
    assert "en az 20 karakter" in verify(cite(quote="İşveren")).errors[0]
    assert "kısaltılamaz" in verify(cite(quote="İşveren, iş sağlığı ... yükümlüdür")).errors[0]
    assert verify().errors == ["En az bir atıf gerekli."]


def test_every_citation_is_checked():
    result = verify(cite(), cite(paragraph=7))
    assert not result.ok and len(result.errors) == 1 and result.errors[0].startswith("Atıf 2")


@pytest.mark.parametrize(
    ("raw", "key"),
    [
        ("10", "10"),
        ("Madde 10", "10"),
        ("md. 10", "10"),
        ("ek-2", "ek-2"),
        ("Ek Madde 2", "ek-2"),
        ("geçici 4", "gecici-4"),
        ("Geçici Madde 4", "gecici-4"),
        ("gecici-4", "gecici-4"),
    ],
)
def test_article_keys(raw, key):
    assert normalize_article(raw) == key


def test_markers():
    assert marker("6331", "10", 1) == "[6331 md. 10/1]"
    assert marker("6331", "gecici-4", 2) == "[6331 geçici md. 4/2]"
    assert marker("4857", "ek-2", 1) == "[4857 ek md. 2/1]"
