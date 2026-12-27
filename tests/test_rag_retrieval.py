import math

import numpy as np
import pytest

from llm_design_bench.tasks.rag_retrieval import (
    BM25Index,
    bm25_pool_cache,
    bm25_scores,
    build_pool,
    normalize,
    pool_stats,
    rank_passages,
    tokenize,
)
from llm_design_bench.tasks.rag_spec import DENSE_L_DIM_CHOICES, decode_unit_designs

DOCS = [["cat", "sat"], ["dog", "dog", "ran"], ["cat", "dog"], ["bird"]]
BASE = {
    "bm25_k1": 1.2,
    "bm25_b": 0.75,
    "w_bm25": 0.0,
    "w_sparse": 0.0,
    "w_dense_l": 0.0,
    "w_hyde": 0.0,
    "norm": "raw",
    "dense_l_dim": 128,
    "rerank_depth": 0,
    "rerank_alpha": 0.5,
    "ctx_k": 3,
}


def _reference_bm25(query, doc_id, k1, b):
    avgdl = sum(map(len, DOCS)) / len(DOCS)
    score = 0.0
    for term in query:  # a repeated query term counts again
        df = sum(term in doc for doc in DOCS)
        if df:
            tf = DOCS[doc_id].count(term)
            idf = math.log(1 + (len(DOCS) - df + 0.5) / (df + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(DOCS[doc_id]) / avgdl))
    return score


def test_tokenize_drops_stop_words_and_stems():
    pytest.importorskip("snowballstemmer")
    assert tokenize("The cats were running!") == ["cat", "were", "run"]


def test_index_top_k_returns_only_matching_documents_best_first():
    index = BM25Index(DOCS)
    assert index.top_k(["dog"], 1.2, 0.75, k=10).tolist() == [1, 2]
    assert index.top_k(["fish"], 1.2, 0.75, k=10).tolist() == []


def test_pool_cache_rescoring_matches_reference_bm25_for_any_k1_b():
    queries, pools = [["dog", "cat", "dog", "fish"], ["bird"]], [np.array([0, 1, 2]), np.array([3])]
    cache = bm25_pool_cache(BM25Index(DOCS), queries, pools)
    assert cache["passage_ids"].tolist() == [[0, 1, 2], [3, -1, -1]]
    for k1, b in [(0.3, 0.0), (1.2, 0.75), (2.0, 1.0)]:
        pooled = bm25_scores(
            cache["bm25_tf"], cache["bm25_doc_len"], cache["bm25_term_weight"], float(cache["bm25_avgdl"]), k1, b
        )
        for i, (query, pool) in enumerate(zip(queries, pools)):
            want = [_reference_bm25(query, doc, k1, b) for doc in pool]
            np.testing.assert_allclose(pooled[i, : len(pool)], want, rtol=1e-6)


def test_build_pool_unions_routes_and_falls_back_when_too_large():
    assert build_pool([[5, 1, 3], [3, 2]]).tolist() == [1, 2, 3, 5]
    disjoint = [range(i * 1000, i * 1000 + 100) for i in range(4)]  # 400 > 300 at top-100
    assert len(build_pool(disjoint)) == 200
    stats = pool_stats([np.array([1, 2, 3]), np.array([4])], [[1, 9], [4]])
    assert stats["gold_recall"] == pytest.approx(2 / 3)
    assert (stats["all_gold_rate"], stats["max_size"], stats["n_oversized"]) == (0.5, 3, 0)


def test_normalize_ignores_padding():
    scores, mask = np.array([[1.0, 3.0, 100.0]]), np.array([[True, True, False]])
    assert normalize(scores, mask, "raw").tolist() == [[1.0, 3.0, 0.0]]
    assert normalize(scores, mask, "minmax").tolist() == [[0.0, 1.0, 0.0]]
    np.testing.assert_allclose(normalize(scores, mask, "zscore"), [[-1.0, 1.0, 0.0]])
    np.testing.assert_allclose(normalize(scores, mask, "rrf"), [[1 / 62, 1 / 61, 0.0]])
    assert normalize(np.array([[2.0, 2.0]]), np.array([[True, True]]), "minmax").tolist() == [[0.0, 0.0]]


def _cache():
    zeros = np.zeros((1, 4))
    return {
        "passage_ids": np.array([[10, 11, 12, -1]]),
        "dense_s": np.array([[0.3, 0.2, 0.1, 9.0]]),  # padding holds a large value on purpose
        "sparse": np.array([[0.0, 0.0, 50.0, 0.0]]),
        "hyde": zeros,
        "rerank": np.array([[0.0, 1.0, 0.5, 9.0]]),
        **{f"dense_l_{dim}": zeros for dim in DENSE_L_DIM_CHOICES},
        "bm25_tf": np.zeros((1, 4, 1)),
        "bm25_term_weight": np.zeros((1, 1)),
        "bm25_doc_len": np.ones((1, 4)),
        "bm25_avgdl": np.array(1.0),
    }


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, [10, 11, 12, -1]),  # Dense-S alone; padding last
        ({"w_sparse": 0.01}, [12, 10, 11, -1]),
        ({"rerank_depth": 2, "rerank_alpha": 1.0}, [11, 10, 12, -1]),  # only the top 2 are reranked
        ({"rerank_depth": 100, "rerank_alpha": 1.0}, [11, 12, 10, -1]),
        ({"rerank_depth": 100, "rerank_alpha": 0.0}, [10, 11, 12, -1]),
    ],
)
def test_rank_passages(changes, expected):
    assert rank_passages(_cache(), {**BASE, **changes}).tolist() == [expected]


def test_rank_rescores_bm25_from_the_cache():
    cache = bm25_pool_cache(BM25Index(DOCS), [["dog"]], [np.array([0, 1, 2])])
    zeros = np.zeros((1, 3))
    cache.update({key: zeros for key in ("dense_s", "sparse", "hyde", "rerank")})
    cache.update({f"dense_l_{dim}": zeros for dim in DENSE_L_DIM_CHOICES})
    assert rank_passages(cache, {**BASE, "w_bm25": 1.0, "norm": "minmax"}).tolist() == [[1, 2, 0]]


def test_every_decoded_config_ranks_only_pool_passages():
    for config in decode_unit_designs(np.random.default_rng(0).random((200, 11))):
        ranked = rank_passages(_cache(), config)[0]
        assert sorted(ranked[:3]) == [10, 11, 12] and ranked[3] == -1
