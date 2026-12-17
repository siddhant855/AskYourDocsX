"""Only immutable model resources cross session boundaries."""

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any, Protocol

import numpy as np

from .config import BGE, CROSS, REVISIONS, Config, Problem

Progress = Callable[[float], None]


class Encoder(Protocol):
    def fits(self, text: str) -> bool: ...
    def encode(self, texts: list[str], progress: Progress | None = None) -> np.ndarray: ...
    def query(self, text: str) -> np.ndarray: ...


# Serialise inference on a small host. A timed-out native call holds the slot
# until it actually exits, so requests cannot fill an unbounded queue.
_worker = ThreadPoolExecutor(max_workers=1)
_slot = BoundedSemaphore(1)


def bounded(fn: Callable, seconds: int):
    if not _slot.acquire(timeout=seconds):
        raise Problem("Model is busy. Please retry.")
    task = _worker.submit(fn)
    task.add_done_callback(lambda _: _slot.release())
    try:
        return task.result(timeout=seconds)
    except TimeoutError:
        raise Problem("Model timed out. Try fewer candidates or a smaller file.") from None
    except Problem:
        raise
    except Exception:
        raise Problem("Model unavailable. Check the model cache, connection and device.") from None


@lru_cache(maxsize=2)
def resource(name: str, device: str) -> Any:
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    root = os.getenv("MODEL_DIR")
    path = str(Path(root) / name) if root else name
    target = "cuda" if device != "cpu" and torch.cuda.is_available() else "cpu"
    model = CrossEncoder if name == CROSS else SentenceTransformer
    return model(
        path,
        device=target,
        revision=None if root else REVISIONS[name],
        local_files_only=bool(root),
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )


class Transformer:
    def __init__(self, c: Config):
        self.cfg = c
        self.model = bounded(lambda: resource(c.embedding, c.device), max(180, c.timeout))
        self.dim = self.model.get_sentence_embedding_dimension()

    def fits(self, text: str) -> bool:
        return len(self.model.tokenizer.encode(text, verbose=False)) <= self.model.max_seq_length

    def encode(self, texts: list[str], progress: Progress | None = None) -> np.ndarray:
        batches = []
        for i in range(0, len(texts), self.cfg.batch):
            batch = texts[i : i + self.cfg.batch]

            def encode_batch(items=batch):
                return self.model.encode(
                    items, batch_size=len(items), normalize_embeddings=True, show_progress_bar=False
                )

            batch_vectors = bounded(encode_batch, self.cfg.timeout)
            if batch_vectors.shape != (len(batch), self.dim):
                raise Problem("Unexpected embedding dimensions.")
            batches.append(batch_vectors)
            if progress:
                progress((i + len(batch)) / len(texts))
        return np.vstack(batches)

    def query(self, text: str) -> np.ndarray:
        prefix = (
            "Represent this sentence for searching relevant passages: "
            if self.cfg.embedding == BGE
            else ""
        )
        if not self.fits(prefix + text):
            raise Problem("Question exceeds the model limit. Shorten it or clear history.")
        return self.encode([prefix + text])
