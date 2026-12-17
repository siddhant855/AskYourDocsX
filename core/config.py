"""Limits are checked before accepting work, including values from the UI."""

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

BGE = "BAAI/bge-small-en-v1.5"
MINI = "sentence-transformers/all-MiniLM-L6-v2"
CROSS = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISIONS = {
    BGE: "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    MINI: "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    CROSS: "233902d25c440f23af6f7d6e94d2946bac0bee0a",
}
ROOT = Path(__file__).resolve().parents[1]
MODES = ("dense", "bm25", "hybrid", "rerank")


class Problem(ValueError):
    """A safe, actionable message for the user."""


@dataclass(frozen=True)
class Config:
    preset: str = "standard"
    device: str = "auto"
    embedding: str = BGE
    batch: int = 16
    max_mb: int = 10
    max_pages: int = 100
    max_docs: int = 10
    max_chars: int = 600000
    max_chunks: int = 2000
    max_question: int = 1000
    history: int = 3
    idle_minutes: int = 30
    requests_per_minute: int = 12
    ocr: bool = False
    strategy: str = "recursive"
    size: int = 500
    overlap: int = 100
    minimum: int = 60
    maximum: int = 1200
    threshold: float = 0.58
    mode: str = "hybrid"
    dense_k: int = 20
    sparse_k: int = 20
    constant: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    candidates: int = 15
    final_k: int = 5
    groq_model: str = "openai/gpt-oss-20b"
    temperature: float = 0.0
    output_tokens: int = 768
    context_tokens: int = 6000
    window: int = 8192
    timeout: int = 40
    retries: int = 2
    verify: bool = False

    def __post_init__(self):
        if (
            self.embedding not in (MINI, BGE)
            or self.device not in ("auto", "cuda", "cpu")
            or self.mode not in MODES
            or self.preset not in ("standard", "lightweight", "advanced")
            or self.strategy not in ("recursive", "fixed", "semantic")
            or not self.groq_model.strip()
        ):
            raise Problem("Unknown model, preset, device or strategy.")
        if not (
            0 <= self.overlap < self.size
            and 1 <= self.minimum <= self.size <= self.maximum <= 4096
            and -1 <= self.threshold <= 1
            and 0 <= self.temperature <= 2
            and 0 <= self.history <= 20
            and 0 <= self.retries <= 4
            and 0 <= self.dense_weight <= 10
            and 0 <= self.sparse_weight <= 10
            and self.dense_weight + self.sparse_weight > 0
            and self.max_docs <= 50
            and self.batch <= 256
            and self.max_question <= 8192
            and self.window >= self.context_tokens + self.output_tokens
            and 1 <= self.final_k <= self.candidates <= 100
            and max(self.sparse_k, self.dense_k) <= 200
        ):
            raise Problem(
                "Invalid limits. Check overlap, weights, candidate counts and token budget."
            )
        if any(
            type(v) is int and v <= 0
            for k, v in vars(self).items()
            if k not in {"history", "overlap", "retries"}
        ):
            raise Problem("Resource limits must be positive.")

    @classmethod
    def load(cls, env=None):
        source = os.environ if env is None else env
        preset = source.get("PRESET", "standard")
        changes: dict[str, Any] = {}
        if preset == "lightweight":
            changes.update(embedding=MINI, device="cpu", batch=8, max_chunks=800, candidates=8)
        if preset == "advanced":
            changes.update(mode="rerank")
        for f in fields(cls):
            key = f.name.upper()
            if key not in source:
                continue
            value = source[key]
            if f.type is bool:
                if value.lower() not in ("true", "false"):
                    raise Problem(f"Use true or false for {key}.")
                changes[f.name] = value.lower() == "true"
            else:
                try:
                    changes[f.name] = type(getattr(cls, f.name))(value)
                except ValueError:
                    raise Problem(f"Check the value of {key}.") from None
        return cls(**changes)
