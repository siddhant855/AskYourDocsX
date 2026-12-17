import math
import re
from collections import Counter, defaultdict


def terms(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:[.-][^\W_]+)*", text.casefold())


class BM25:
    """Posting lists, positive Robertson IDF and binary query term weights."""

    def __init__(self, texts: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        lengths = {}
        for key, text in texts.items():
            tokens = terms(text)
            lengths[key] = len(tokens)
            for token, tf in Counter(tokens).items():
                self.postings[token][key] = tf
        self.n = len(texts)
        average = (sum(lengths.values()) / self.n if self.n else 0) or 1
        self.norm = {key: k1 * (1 - b + b * n / average) for key, n in lengths.items()}
        self.k1 = k1

    def search(self, question: str, k: int) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        for token in dict.fromkeys(terms(question)):
            hits = self.postings.get(token, {})
            idf = math.log1p((self.n - len(hits) + 0.5) / (len(hits) + 0.5))
            for key, tf in hits.items():
                scores[key] += idf * tf * (self.k1 + 1) / (tf + self.norm[key])
        return sorted(scores.items(), key=lambda p: (-p[1], p[0]))[:k]
