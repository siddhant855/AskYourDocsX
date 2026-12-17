from math import log2

import numpy as np

from core.citations import supported
from core.rag_pipeline import Turn
from core.sparse_retriever import terms

from .dataset import gold, passage

RETRIEVAL = [
    "precision@1",
    "precision@3",
    "precision@5",
    "recall@1",
    "recall@3",
    "recall@5",
    "mrr",
    "ndcg@5",
    "hit@5",
]
GENERATION = [
    "faithfulness_proxy",
    "relevance_proxy",
    "correctness_f1",
    "context_precision",
    "context_recall",
    "citation_correctness",
    "citation_coverage",
    "unsupported_claim_rate_proxy",
    "correct_abstention",
]


def retrieval(ranked: list[str], relevant: list[str]) -> dict[str, float]:
    wanted = set(relevant)
    if not wanted:
        return {}
    items = list(dict.fromkeys(ranked))[:5]
    matched = [i for i, x in enumerate(items, 1) if x in wanted]
    scores = {}
    for k in (1, 3, 5):
        n = sum(i <= k for i in matched)
        scores[f"precision@{k}"] = n / k
        scores[f"recall@{k}"] = n / len(wanted)
    scores["mrr"] = 1 / matched[0] if matched else 0.0
    scores["hit@5"] = float(bool(matched))
    ideal = sum(1 / log2(i + 1) for i in range(1, min(5, len(wanted)) + 1))
    scores["ndcg@5"] = sum(1 / log2(i + 1) for i in matched) / ideal
    return scores


def bootstrap(a: list[float], b: list[float], seed: int = 42) -> tuple[float, float, float] | None:
    if len(a) != len(b):
        raise ValueError("Pair scores by question first.")
    if len(a) < 20:
        return None
    diff = np.array(a) - np.array(b)
    sample = np.random.default_rng(seed).choice(diff, size=(5000, len(a))).mean(axis=1)
    lo, hi = np.quantile(sample, [0.025, 0.975])
    return float(diff.mean()), float(lo), float(hi)


def f1(a: str, b: str) -> float:
    x, y = set(terms(a)), set(terms(b))
    return 2 * len(x & y) / max(len(x) + len(y), 1)


def generation(turn: Turn, q: dict) -> dict[str, float]:
    expected = set(gold(q))
    if not expected:
        return {
            "correct_abstention": float(
                (turn.abstained or not turn.context.sources) and not turn.rejected
            )
        }
    mapping = turn.context.sources
    context = {passage(v) for v in mapping.values()}
    scores = {
        "context_precision": len(expected & context) / max(1, len(context)),
        "context_recall": len(expected & context) / len(expected),
    }
    answer = " ".join(claim.text for claim in turn.claims)
    scores["correctness_f1"] = f1(answer, q["expected_answer"])
    scores["relevance_proxy"] = f1(answer, q["question"])
    refs = [passage(mapping[k]) for claim in turn.claims for k in claim.refs]
    scores["citation_coverage"] = len(expected.intersection(refs)) / len(expected)
    scores["citation_correctness"] = sum(r in expected for r in refs) / max(1, len(refs))
    if turn.claims:
        support = sum(
            supported(claim.text, " ".join(mapping[k].text for k in claim.refs))
            for claim in turn.claims
        ) / len(turn.claims)
        scores.update(faithfulness_proxy=support, unsupported_claim_rate_proxy=1 - support)
    return scores
