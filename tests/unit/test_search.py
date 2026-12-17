import math

import numpy as np
import pytest

from core.config import Config, Problem
from core.context_builder import build_context
from core.fusion import fuse
from core.query_processing import question
from core.sparse_retriever import BM25
from core.vector_store import VectorStore
from evaluation.metrics import bootstrap, retrieval


def test_vector_cosine():
    x = VectorStore(np.array([[10, 0], [1, 1]]), ["a", "b"])
    scores = x.search(np.array([[3, 4]]), 10)
    assert scores[0][0] == "b" and scores[1][1] == pytest.approx(0.6)
    with pytest.raises(Problem):
        x.search(np.ones((1, 3)), 2)


@pytest.mark.parametrize(
    "data,ids",
    [([[0, 0]], ["a"]), ([[1, np.nan]], ["a"]), ([[1, 2]], ["a", "b"]), ([[1], [2]], ["a", "a"])],
)
def test_invalid_embeddings(data, ids):
    with pytest.raises(Problem):
        VectorStore(np.array(data), ids)


def test_bm25():
    index = BM25({"a": "blue E-17", "b": "blue sky"})
    assert index.search("missing", 3) == []
    assert index.search("e-17 E-17", 3) == [("a", pytest.approx(math.log(2)))]


def test_fusion_missing_duplicates_and_weights():
    a = [("x", 0.9), ("x", 0.3), ("y", 0.2)]
    b = [("y", 15), ("z", 10)]
    result = fuse([a, b], [2, 1], 10)
    assert result[0] == ("y", pytest.approx(2 / 12 + 1 / 11))
    assert result[1:] == [("x", 2 / 11), ("z", 1 / 12)]
    assert [k for k, _ in fuse([a, b], [0, 1])] == ["y", "z"]


def test_budget_and_question(loaded):
    hits = loaded.search("red").hits
    assert not build_context("x", hits, Config(context_tokens=30)).sources
    ctx = build_context("x", hits * 2, Config())
    assert len(ctx.sources) == 2 and ctx.budget() <= 6000
    assert question("  abc \n x ", Config()) == "abc x"
    for q in ("  ", "x" * 1001):
        with pytest.raises(Problem):
            question(q, Config())


def test_rank_metrics():
    m = retrieval(["a", "b", "b", "c"], ["b", "c"])
    assert m["precision@3"] == 2 / 3 and m["recall@5"] == 1 and m["mrr"] == 0.5
    assert m["ndcg@5"] == pytest.approx((1 / math.log2(3) + 0.5) / (1 + 1 / math.log2(3)))
    assert retrieval([], ["a"])["mrr"] == 0 and retrieval(["x"], []) == {}
    assert bootstrap([1] * 20, [0] * 20) == (1.0, 1.0, 1.0)
    assert bootstrap([1], [0]) is None
