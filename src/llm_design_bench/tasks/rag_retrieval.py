"""RAG retrieval on CPU: BM25 index, candidate pools, and in-pool fusion/rerank for one configuration.

A retrieval cache holds padded per-question arrays over each question's candidate pool:
``passage_ids`` (Q, P), -1 marks padding; ``dense_s``, ``sparse``, ``hyde``, ``rerank`` and
``dense_l_{128,256,512,1024}`` (Q, P) route scores; ``bm25_tf`` (Q, P, T), ``bm25_term_weight``
(Q, T), ``bm25_doc_len`` (Q, P) and the scalar ``bm25_avgdl``, so BM25 can be rescored for any (k1, b).
"""

from __future__ import annotations

import functools
import re
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

from .rag_spec import RETRIEVAL

# Lucene EnglishAnalyzer stop words; tokenization is lowercase + \w+ + stop words + Porter stem.
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their then there "
    "these they this to was will with".split()
)


@functools.cache
def _porter():
    import snowballstemmer  # build-time only: participants receive cached BM25 statistics

    return snowballstemmer.stemmer("porter")


@functools.cache
def _stem(word: str) -> str:
    return _porter().stemWord(word)


def tokenize(text: str) -> list[str]:
    return [_stem(word) for word in re.findall(r"\w+", text.lower()) if word not in STOPWORDS]


def bm25_scores(tf, doc_len, term_weight, avgdl: float, k1: float, b: float) -> np.ndarray:
    """BM25 with term_weight = query count x idf; tf (..., P, T), doc_len (..., P), term_weight (..., T)."""

    tf = np.asarray(tf, dtype=float)
    length_norm = k1 * (1.0 - b + b * np.asarray(doc_len, dtype=float) / avgdl)
    saturated = np.divide(tf * (k1 + 1.0), tf + length_norm[..., None], out=np.zeros(tf.shape), where=tf > 0)
    return np.einsum("...pt,...t->...p", saturated, np.asarray(term_weight, dtype=float))


class BM25Index:
    """Postings over a tokenized corpus; idf = log(1 + (N - df + 0.5) / (df + 0.5)) as in Lucene."""

    def __init__(self, docs: Sequence[Sequence[str]]):
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for doc_id, tokens in enumerate(docs):
            for term, count in Counter(tokens).items():
                ids, tfs = postings.setdefault(term, ([], []))
                ids.append(doc_id)
                tfs.append(count)
        self.postings = {t: (np.array(ids), np.array(tfs, dtype=float)) for t, (ids, tfs) in postings.items()}
        self.doc_len = np.array([len(tokens) for tokens in docs], dtype=float)
        self.avgdl = float(self.doc_len.mean())

    def query_terms(self, query: Sequence[str]) -> tuple[list[str], np.ndarray]:
        """Query terms present in the corpus, and their weights (query count x idf)."""

        counts = Counter(term for term in query if term in self.postings)
        terms = sorted(counts)
        df = np.array([len(self.postings[t][0]) for t in terms], dtype=float)
        idf = np.log1p((len(self.doc_len) - df + 0.5) / (df + 0.5))
        return terms, np.array([counts[t] for t in terms], dtype=float) * idf

    def tf_matrix(self, terms: Sequence[str], docs: np.ndarray) -> np.ndarray:
        """Term counts of shape (len(docs), len(terms)); ``docs`` must be sorted ascending."""

        out = np.zeros((len(docs), len(terms)))
        if len(docs) == 0:
            return out
        for j, term in enumerate(terms):
            ids, tfs = self.postings[term]
            pos = np.minimum(np.searchsorted(docs, ids), len(docs) - 1)
            hit = docs[pos] == ids
            out[pos[hit], j] = tfs[hit]
        return out

    def top_k(self, query: Sequence[str], k1: float, b: float, k: int) -> np.ndarray:
        """Ids of the k best documents sharing a term with the query; ties go to the lower id."""

        terms, weight = self.query_terms(query)
        if not terms:
            return np.array([], dtype=int)
        docs = np.unique(np.concatenate([self.postings[t][0] for t in terms]))
        scores = bm25_scores(self.tf_matrix(terms, docs), self.doc_len[docs], weight, self.avgdl, k1, b)
        return docs[np.argsort(-scores, kind="stable")[:k]]


def build_pool(route_rankings: Sequence[Sequence[int]]) -> np.ndarray:
    """Sorted union of every route's top-k; uses the fallback k when the pool is too large."""

    for k in (RETRIEVAL["pool_top_k_per_route"], RETRIEVAL["pool_top_k_fallback"]):
        pool = np.unique(np.concatenate([np.asarray(r, dtype=int)[:k] for r in route_rankings]))
        if len(pool) <= RETRIEVAL["pool_max_size"]:
            break
    return pool  # still oversized after the fallback: kept, and counted by pool_stats


def pool_stats(pools: Sequence[np.ndarray], gold: Sequence[Sequence[int]]) -> dict[str, float]:
    sizes = np.array([len(pool) for pool in pools])
    found = [np.isin(np.asarray(g, dtype=int), pool) for pool, g in zip(pools, gold)]
    return {
        "mean_size": float(sizes.mean()),
        "max_size": int(sizes.max()),
        "n_oversized": int((sizes > RETRIEVAL["pool_max_size"]).sum()),
        "gold_recall": float(np.concatenate(found).mean()),
        "all_gold_rate": float(np.mean([f.all() for f in found])),
    }


def bm25_pool_cache(index: BM25Index, queries: Sequence[Sequence[str]], pools: Sequence[np.ndarray]) -> dict:
    """``passage_ids`` and the BM25 entries of a retrieval cache, padded to the largest pool."""

    stats = [index.query_terms(query) for query in queries]
    n_q, n_pool, n_terms = len(pools), max(len(p) for p in pools), max(1, max(len(t) for t, _ in stats))
    cache = {
        "passage_ids": np.full((n_q, n_pool), -1),
        "bm25_tf": np.zeros((n_q, n_pool, n_terms), np.float32),
        "bm25_term_weight": np.zeros((n_q, n_terms), np.float32),
        "bm25_doc_len": np.zeros((n_q, n_pool), np.float32),
        "bm25_avgdl": np.array(index.avgdl),
    }
    for i, (pool, (terms, weight)) in enumerate(zip(pools, stats)):
        cache["passage_ids"][i, : len(pool)] = pool
        cache["bm25_tf"][i, : len(pool), : len(terms)] = index.tf_matrix(terms, pool)
        cache["bm25_term_weight"][i, : len(terms)] = weight
        cache["bm25_doc_len"][i, : len(pool)] = index.doc_len[pool]
    return cache


def _minmax(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    lo = np.where(mask, scores, np.inf).min(1, keepdims=True)
    span = np.where(mask, scores, -np.inf).max(1, keepdims=True) - lo
    return np.divide(scores - lo, span, out=np.zeros(scores.shape), where=mask & (span > 0))


def normalize(scores, mask: np.ndarray, how: str) -> np.ndarray:
    """Per-question normalization over the valid pool entries; padding becomes 0."""

    scores = np.asarray(scores, dtype=float)
    if how == "raw":
        return np.where(mask, scores, 0.0)
    if how == "minmax":
        return _minmax(scores, mask)
    if how == "zscore":
        n = np.maximum(mask.sum(1, keepdims=True), 1)
        mean = np.where(mask, scores, 0.0).sum(1, keepdims=True) / n
        std = np.sqrt((np.where(mask, scores - mean, 0.0) ** 2).sum(1, keepdims=True) / n)
        return np.divide(scores - mean, std, out=np.zeros(scores.shape), where=mask & (std > 0))
    if how == "rrf":
        order = np.argsort(np.where(mask, -scores, np.inf), axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.broadcast_to(np.arange(order.shape[1]), order.shape), axis=1)
        return np.where(mask, 1.0 / (RETRIEVAL["rrf_k"] + rank + 1), 0.0)
    raise ValueError(f"unknown normalization: {how}")


def rank_passages(cache: Mapping[str, np.ndarray], config: Mapping, depth: int = 10) -> np.ndarray:
    """Top-``depth`` passage ids per question for one decoded config (-1 where the pool is shorter)."""

    mask = cache["passage_ids"] >= 0
    how = config["norm"]
    fused = RETRIEVAL["dense_s_weight"] * normalize(cache["dense_s"], mask, how)
    if config["w_bm25"] > 0:
        bm25 = bm25_scores(
            cache["bm25_tf"],
            cache["bm25_doc_len"],
            cache["bm25_term_weight"],
            float(cache["bm25_avgdl"]),
            config["bm25_k1"],
            config["bm25_b"],
        )
        fused = fused + config["w_bm25"] * normalize(bm25, mask, how)
    for weight, key in (("w_sparse", "sparse"), ("w_dense_l", f"dense_l_{config['dense_l_dim']}"), ("w_hyde", "hyde")):
        if config[weight] > 0:  # an off route contributes nothing, even under raw scores
            fused = fused + config[weight] * normalize(cache[key], mask, how)

    order = np.argsort(np.where(mask, -fused, np.inf), axis=1, kind="stable")
    if config["rerank_depth"] > 0:
        top = order[:, : config["rerank_depth"]]
        valid = np.take_along_axis(mask, top, 1)
        alpha = config["rerank_alpha"]
        final = alpha * _minmax(np.take_along_axis(cache["rerank"], top, 1), valid) + (1 - alpha) * _minmax(
            np.take_along_axis(fused, top, 1), valid
        )
        within = np.argsort(np.where(valid, -final, np.inf), axis=1, kind="stable")
        order[:, : top.shape[1]] = np.take_along_axis(top, within, 1)
    return np.take_along_axis(cache["passage_ids"], order[:, :depth], 1)
