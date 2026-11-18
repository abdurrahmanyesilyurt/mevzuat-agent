"""Refresh the offline article fixtures from a running mevzuat-rag API.

    python scripts/refresh_fixtures.py --rag-url http://127.0.0.1:8077 --raw-dir ../mevzuat-rag/data/raw

The fixtures are the exact JSON that mevzuat-rag's ``GET /articles/{doc_id}/{article}`` returns, so the fake
RAG client used by the tests and ``mevzuat-agent demo`` has the same shape as the real one. With ``--raw-dir``
every paragraph is also checked to appear verbatim (up to whitespace and footnote markers) in
mevzuat-rag's data/raw texts.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import httpx

FOOTNOTE = re.compile(r"\[\d+\]")

KEYS = [
    "6331:4", "6331:6", "6331:10", "6331:11", "6331:15", "6331:17", "6331:20", "6331:22", "6331:gecici-4",
    "16925:12",
    "4857:14", "4857:30", "4857:41", "4857:53", "4857:63", "4857:69",
    "6698:5", "6698:6", "6698:9", "6698:10", "6698:12", "6698:13", "6698:16",
    "2872:8", "2872:11",
]  # fmt: skip

OUT = Path(__file__).resolve().parents[1] / "src" / "mevzuat_agent" / "data" / "fixture_articles.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rag-url", default="http://127.0.0.1:8000")
    parser.add_argument("--raw-dir", type=Path, default=None)
    args = parser.parse_args()

    articles = []
    with httpx.Client(base_url=args.rag_url, timeout=60) as client:
        for key in KEYS:
            doc_id, article = key.split(":")
            response = client.get(f"/articles/{doc_id}/{article}")
            response.raise_for_status()
            articles.append(response.json())

    if args.raw_dir:
        # mevzuat-rag drops amendment footnote markers such as "[14]" when it indexes the texts
        raw = {
            p.name.split("-")[0]: " ".join(FOOTNOTE.sub("", p.read_text(encoding="utf-8")).split())
            for p in args.raw_dir.glob("*.txt")
        }
        missing = [
            f"{a['key']}/{p['number']}"
            for a in articles
            for p in a["paragraphs"]
            if " ".join(p["text"].split()) not in raw[a["doc_id"]]
        ]
        if missing:
            print("not verbatim in data/raw:", ", ".join(missing), file=sys.stderr)
            return 1
        print(
            f"all {sum(len(a['paragraphs']) for a in articles)} paragraphs found verbatim in {args.raw_dir}"
        )

    payload = {
        "source": "mevzuat-rag GET /articles/{doc_id}/{article}; texts from mevzuat.gov.tr (data/raw)",
        "articles": articles,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(articles)} articles to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
