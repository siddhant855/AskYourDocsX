"""One workspace per Streamlit session. Mutations commit only after successful indexing."""

from collections import deque
from dataclasses import dataclass
from time import monotonic, perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .rag_pipeline import Turn

import numpy as np

from .chunking import Chunk, split_text
from .config import Config, Problem
from .document_loader import Block, read_data, validate
from .embeddings import Encoder, Progress, Transformer
from .retriever import Retriever, Search


@dataclass
class Document:
    blocks: list[Block]
    chunks: list[Chunk]
    vectors: np.ndarray | None


def build_key(c: Config):
    return (c.embedding, c.device, c.strategy, c.size, c.overlap, c.minimum, c.maximum, c.threshold)


class Session:
    def __init__(self, c: Config, factory=Transformer):
        self.config = c
        self.factory = factory
        self.encoder: Encoder | None = None
        self.docs: dict[str, Document] = {}
        self.index: Retriever | None = None
        self.history: list[Turn] = []
        self.requests: deque[float] = deque()
        self.touched = monotonic()
        self.embed_ms = 0.0

    def expire(self, now: float | None = None) -> bool:
        now = monotonic() if now is None else now
        if now - self.touched < self.config.idle_minutes * 60:
            return False
        self.clear()
        self.touched = now
        return True

    def touch(self):
        if self.expire():
            raise Problem("Session expired. Add your documents again.")
        self.touched = monotonic()

    def request(self):
        self.touch()
        while self.requests and self.touched - self.requests[0] >= 60:
            self.requests.popleft()
        if len(self.requests) >= self.config.requests_per_minute:
            raise Problem("Session limit reached. Please wait a minute.")
        self.requests.append(self.touched)

    def clear(self):
        self.docs.clear()
        self.encoder = None
        self.index = None
        self.history.clear()
        self.embed_ms = 0.0

    def _commit(self, docs: dict[str, Document]):
        if not docs:
            self.clear()
            return
        chunks = [item for doc in docs.values() for item in doc.chunks]
        matrices = [doc.vectors for doc in docs.values() if doc.vectors is not None]
        index = Retriever(chunks, np.vstack(matrices) if matrices else None)
        self.index, self.docs = index, docs
        self.history.clear()

    def remove(self, key: str):
        self.touch()
        self._commit({k: v for k, v in self.docs.items() if k != key})

    def process_file(self, files: list[tuple[str, bytes]], progress: Progress | None = None) -> int:
        self.touch()
        c = self.config
        pending: dict[str, list[Block]] = {}
        for name, data in files:
            digest = validate(name, data, c).digest
            if digest in self.docs or digest in pending:
                continue
            if len(pending) + len(self.docs) >= c.max_docs:
                raise Problem("Document limit reached.")
            pending[digest] = read_data(name, data, c)
        if pending:
            self._build(pending, c, progress, False)
        return len(pending)

    def _build(
        self, pending: dict[str, list[Block]], c: Config, progress: Progress | None, rebuild: bool
    ):
        docs = {} if rebuild else self.docs.copy()
        if (
            sum(
                len(b.text)
                for group in [*(d.blocks for d in docs.values()), *pending.values()]
                for b in group
            )
            > c.max_chars
        ):
            raise Problem("Session text limit exceeded.")
        encoder = None if rebuild else self.encoder
        if encoder is None and (c.mode != "bm25" or c.strategy == "semantic"):
            encoder = self.factory(c)
        count = sum(len(doc.chunks) for doc in docs.values())
        elapsed = 0.0
        for i, (digest, blocks) in enumerate(pending.items()):
            chunks = split_text(blocks, c, encoder)
            count += len(chunks)
            if count > c.max_chunks:
                raise Problem("Session chunk limit exceeded.")
            vec = None
            if encoder is not None:

                def update(f: float, offset=i):
                    if progress:
                        progress((offset + f) / len(pending))

                t = perf_counter()
                vec = encoder.encode([chunk.text for chunk in chunks], update)
                elapsed += (perf_counter() - t) * 1000
            docs[digest] = Document(blocks, chunks, vec)
        self._commit(docs)
        self.encoder = encoder
        self.embed_ms = elapsed

    def configure(self, c: Config):
        self.touch()
        if build_key(c) != build_key(self.config) or (
            c.mode != "bm25" and self.encoder is None and self.docs
        ):
            if self.docs:
                self._build({k: d.blocks for k, d in self.docs.items()}, c, None, True)
            else:
                self.encoder = None
        self.config = c

    def search(self, q: str, c: Config | None = None) -> Search:
        self.touch()
        if self.index is None:
            raise Problem("Process at least one document first.")
        cfg = c or self.config
        if build_key(cfg) != build_key(self.config):
            raise Problem("Rebuild the index after changing models.")
        return self.index.search(q, cfg, self.encoder)
