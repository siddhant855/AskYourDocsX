"""Only the allowlisted documents enter the retrieval index."""

import json
from pathlib import Path

from core.chunking import Chunk
from core.config import ROOT, Config
from core.document_loader import read_data

BENCH = ROOT / "benchmarks"
FILES = (
    "Aurora-manual.md",
    "Beacon-guide.md",
    "Depot-register.csv",
    "Field-policy.md",
    "Kestrel-study.md",
    "Kit-register.csv",
    "Linden-rules.md",
    "Northwind-2023.md",
    "Northwind-2024.md",
)


def files(folder: Path = BENCH) -> list[tuple[str, bytes]]:
    return [(name, (folder / "documents" / name).read_bytes()) for name in FILES]


def locator(name: str, section: str, row: int | None, page: int | None) -> str:
    return f"{name}#{section or row or page}"


def passage(item: Chunk) -> str:
    b = item.source
    return locator(b.name, b.section, b.row, b.page)


def gold(q: dict) -> list[str]:
    return [locator(s["doc_id"], s["section"], s["row"], s["page"]) for s in q["sources"]]


def dataset(split: str, folder: Path = BENCH) -> list[dict]:
    records = json.loads((folder / "questions.json").read_text(encoding="utf8"))
    passages = {
        locator(name, b.section, b.row, b.page): b.text
        for name, data in files(folder)
        for b in read_data(name, data, Config())
    }
    seen = set()
    ids = set()
    for q in records:
        labels = gold(q)
        if (
            q["question"].casefold() in seen
            or q["id"] in ids
            or q["split"] not in {"dev", "test"}
            or q["answerable"] != bool(labels)
            or len(set(labels)) != len(labels)
            or sorted({s["doc_id"] for s in q["sources"]}) != q["document_ids"]
            or not q["expected_answer"]
            or not q["criteria"]
        ):
            raise ValueError(f"Invalid record {q['id']}")
        seen.add(q["question"].casefold())
        ids.add(q["id"])
        for key, source in zip(labels, q["sources"], strict=True):
            if passages.get(key) != source["passage"]:
                raise ValueError(f"Evidence mismatch {q['id']}")
    return [q for q in records if q["split"] == split]
