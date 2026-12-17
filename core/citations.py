import re
from dataclasses import dataclass

from .chunking import Chunk
from .context_builder import Context
from .sparse_retriever import terms

ABSTAIN = "I couldn't find enough evidence in these documents to answer that question."
PROVENANCE = re.compile(
    r"[\[\]<>]|\b(?:p\.|pages?|pp\.|rows?|sheets?)\s*[:#-]?\s*\d|\.(?:pdf|docx|txt|md|csv|xlsx|jpe?g|png)\b|\bS\d+\b",
    re.I,
)


def label(item: Chunk) -> str:
    b = item.source
    parts = [b.name]
    if b.page is not None:
        parts.append(f"p. {b.page}")
    if b.sheet:
        parts.append(b.sheet)
    if b.row is not None:
        parts.append(f"row {b.row}")
    if b.section:
        parts.append(b.section)
    return ", ".join(parts).replace("[", "(").replace("]", ")").replace("\n", " ")


@dataclass(frozen=True)
class Claim:
    text: str
    refs: tuple[str, ...]

    def render(self, ctx: Context) -> str:
        return self.text + " " + " ".join(f"[{r} · {label(ctx.sources[r])}]" for r in self.refs)


def supported(text: str, evidence: str) -> bool:
    numbers = r"[-+]?\d+(?:[,.]\d+)*%?"
    if not set(re.findall(numbers, text)) <= set(re.findall(numbers, evidence)):
        return False
    words = {w for w in terms(text) if len(w) > 2}
    return bool(words) and len(words.intersection(terms(evidence))) / len(words) >= 0.45


def validate_line(line: str, ctx: Context, verify: bool = False) -> Claim | None:
    match = re.fullmatch(r"(S\d+(?:,\s*S\d+)*)\s*\|\s*(.+)", line.strip())
    if not match:
        return None
    keys, text = match.groups()
    refs = tuple(dict.fromkeys(s.strip() for s in keys.split(",")))
    if not set(refs) <= ctx.sources.keys() or PROVENANCE.search(text):
        return None
    if verify and not supported(text, " ".join(ctx.sources[k].text for k in refs)):
        return None
    return Claim(text, refs)
