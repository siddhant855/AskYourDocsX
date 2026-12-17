import numpy as np

from .chunking import Chunk
from .config import CROSS, Config, Problem
from .embeddings import bounded, resource
from .fusion import Ranking


def rerank(question: str, chunks: list[Chunk], c: Config) -> Ranking:
    def predict():
        import torch

        model = resource(CROSS, c.device)
        pairs = [(question, item.text) for item in chunks]
        return model.predict(
            pairs, batch_size=c.batch, show_progress_bar=False, activation_fn=torch.nn.Identity()
        )

    scores = np.asarray(bounded(predict, c.timeout)).reshape(-1)
    if len(scores) != len(chunks) or not np.isfinite(scores).all():
        raise Problem("Invalid ranking scores.")
    return sorted(
        [(item.id, float(score)) for item, score in zip(chunks, scores, strict=True)],
        key=lambda x: -x[1],
    )
