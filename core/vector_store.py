import faiss
import numpy as np

from .config import Problem


def normalized(values: np.ndarray) -> np.ndarray:
    x = np.array(values, dtype=np.float32, order="C", copy=True)
    if (
        x.ndim != 2
        or not all(x.shape)
        or not np.isfinite(x).all()
        or (np.linalg.norm(x, axis=1) < 1e-10).any()
    ):
        raise Problem("Invalid or empty embeddings.")
    faiss.normalize_L2(x)
    return x


class VectorStore:
    """Exact cosine search. FAISS and metadata live entirely in session memory."""

    def __init__(self, vectors: np.ndarray, ids: list[str]):
        v = normalized(vectors)
        if len(v) != len(ids) or len(set(ids)) != len(ids):
            raise Problem("Index identifiers do not match vectors.")
        self.index = faiss.IndexFlatIP(v.shape[1])
        self.index.add(v)
        self.ids = ids

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        q = normalized(query)
        if q.shape != (1, self.index.d):
            raise Problem("Query and index dimensions differ.")
        scores, indices = self.index.search(q, min(k, len(self.ids)))
        return [
            (self.ids[i], float(s)) for s, i in zip(scores[0], indices[0], strict=True) if i >= 0
        ]
