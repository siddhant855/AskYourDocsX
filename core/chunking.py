import re
from bisect import bisect_left
from dataclasses import dataclass

from .config import Config, Problem
from .document_loader import Block
from .embeddings import Encoder


@dataclass(frozen=True)
class Chunk:
    id: str
    source: Block
    text: str


def _cut(text: str, limit: int, minimum: int) -> int:
    for separator in ("\n\n", "\n", ". ", " "):
        pos = text.rfind(separator, minimum, limit)
        if pos != -1:
            return pos + len(separator)
    return limit


def _semantic(body: str, c: Config, encoder: Encoder) -> list[int]:
    ends = [m.end() for m in re.finditer(r"(?<=[.!?])\s+|\n+", body)]
    if not ends:
        return []
    if len(ends) > c.max_chunks * 3:
        raise Problem("Too many sentences. Try recursive splitting.")
    sentences = [body[a:b] for a, b in zip([0, *ends], [*ends, len(body)], strict=True)]
    # Bound the inputs even when one sentence contains an entire page.
    samples = []
    for sentence in sentences:
        sample = sentence[: c.size]
        while len(sample) > 1 and not encoder.fits(sample):
            sample = sample[: len(sample) // 2]
        samples.append(sample)
    vectors = encoder.encode(samples)
    return [end for i, end in enumerate(ends) if vectors[i] @ vectors[i + 1] < c.threshold]


def split_text(blocks: list[Block], c: Config, encoder: Encoder | None = None) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen = set()
    for i, b in enumerate(blocks):
        prefix = " · ".join(v for v in (b.section, b.sheet) if v)
        if prefix:
            prefix += "\n"
        if len(prefix) >= c.size or (encoder and not encoder.fits(prefix + "x")):
            raise Problem("Heading is too long for the chosen chunk size.")
        breaks = []
        if c.strategy == "semantic":
            if encoder is None:
                raise Problem("Semantic splitting requires an encoder.")
            breaks = _semantic(b.text, c, encoder)
        start = 0
        while start < len(b.text):
            available = c.size - len(prefix)
            end = min(start + available, len(b.text))
            if encoder and not encoder.fits(prefix + b.text[start:end]):
                low, high = start, end
                while low + 1 < high:
                    mid = (low + high) // 2
                    if encoder.fits(prefix + b.text[start:mid]):
                        low = mid
                    else:
                        high = mid
                end = low
                if end == start:
                    raise Problem("Heading leaves no room for passage tokens.")
            idx = bisect_left(breaks, start + max(c.minimum, c.overlap + 1))
            if idx < len(breaks) and breaks[idx] <= end:
                end = breaks[idx]
            elif c.strategy != "fixed" and end < len(b.text):
                end = start + _cut(b.text[start:end], end - start, max(c.minimum, c.overlap + 1))
            body = b.text[start:end].strip()
            key = (b.digest, b.page, b.row, b.section, b.sheet, body)
            if body and key not in seen:
                if encoder and not encoder.fits(prefix + body):
                    raise Problem("Passage exceeds model limits. Choose smaller chunks.")
                if len(chunks) >= c.max_chunks:
                    raise Problem("Chunk limit exceeded.")
                chunks.append(Chunk(f"{b.digest}:{i}:{start}", b, prefix + body))
                seen.add(key)
            if end == len(b.text):
                break
            start = end - min(
                c.overlap,
                (end - start) - 1
                if c.strategy == "fixed" and end - start == available
                else (end - start) // 2,
            )
    if not chunks:
        raise Problem("No chunks available.")
    return chunks
