from collections import defaultdict

Ranking = list[tuple[str, float]]


def fuse(rankings: list[Ranking], weights: list[float], constant: int = 60) -> Ranking:
    scores: dict[str, float] = defaultdict(float)
    for ranking, w in zip(rankings, weights, strict=True):
        if not w:
            continue
        ids = dict.fromkeys(key for key, _ in ranking)
        for rank, key in enumerate(ids, 1):
            scores[key] += w / (constant + rank)
    return sorted(scores.items(), key=lambda p: (-p[1], p[0]))
