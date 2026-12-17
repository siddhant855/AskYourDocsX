from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .chunking import Chunk
from .config import Config, Problem
from .embeddings import Encoder
from .fusion import Ranking, fuse
from .reranker import rerank
from .sparse_retriever import BM25
from .vector_store import VectorStore


@dataclass
class Search:
    hits: list[Chunk]
    rankings: dict[str, Ranking]
    retrieval_ms: float
    rerank_ms: float
    fallback: bool = False


class Retriever:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray | None):
        self.items = {item.id: item for item in chunks}
        self.sparse = BM25({i: item.text for i, item in self.items.items()})
        self.dense = VectorStore(vectors, list(self.items)) if vectors is not None else None

    def search(self, query: str, c: Config, encoder: Encoder | None, ranker=rerank) -> Search:
        start = perf_counter()
        rankings = {}
        if c.mode != "bm25":
            if self.dense is None or encoder is None:
                raise Problem("Dense index unavailable. Choose BM25 or rebuild.")
            ranking = rankings["dense"] = self.dense.search(encoder.query(query), c.dense_k)
        if c.mode != "dense":
            ranking = rankings["bm25"] = self.sparse.search(query, c.sparse_k)
        if c.mode in ("hybrid", "rerank"):
            ranking = rankings["fusion"] = fuse(
                [rankings["dense"], rankings["bm25"]], [c.dense_weight, c.sparse_weight], c.constant
            )
        retrieval = (perf_counter() - start) * 1000
        fallback = False
        elapsed = 0.0
        if c.mode == "rerank" and ranking:
            t = perf_counter()
            candidates = [self.items[i] for i, _ in ranking[: c.candidates]]
            try:
                ranking = rankings["rerank"] = ranker(query, candidates, c)
            except Problem:
                fallback = True
            elapsed = (perf_counter() - t) * 1000
        return Search(
            [self.items[i] for i, _ in ranking[: c.final_k]], rankings, retrieval, elapsed, fallback
        )
