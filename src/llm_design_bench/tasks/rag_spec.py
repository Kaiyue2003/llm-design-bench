"""Frozen Phase 0 specification for the RAG configuration task.

Methods search the unit cube [0, 1]^11; ``decode_unit_designs`` maps each row to
the physical retrieval/generation configuration that the harness runs. Changing
any constant here defines a new task version.
"""

from __future__ import annotations

import numpy as np

SPEC_VERSION = "rag-v1"

# Hugging Face model revisions, checked 2026-12-15 (license tags from the Hub).
MODELS = {
    "generator": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),  # apache-2.0
    "dense_s": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),  # mit
    "dense_l": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),  # apache-2.0
    "sparse": (
        "opensearch-project/opensearch-neural-sparse-encoding-v2-distill",
        "269e6638b2c4f648996691f6d751495285d8f330",
    ),  # apache-2.0
    "reranker": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),  # apache-2.0
}
# Used only if the Phase 1 generator diagnostic fails; not part of rag-v1 otherwise.
FALLBACK_GENERATORS = {
    "smaller": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),  # apache-2.0
    "stronger": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),  # apache-2.0, thinking off
}
CROSS_CHECK_GENERATOR = ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71")  # apache-2.0

GENERATION = {
    "vllm_version": "0.34.0",  # released 2026-11-16; 0.35.0 was only a week old at freeze time
    "dtype": "bfloat16",
    "temperature": 0.0,
    "max_new_tokens": 32,
    "seed": 0,
    "passage_max_tokens": 300,  # counted with the generator tokenizer
    "answer_postprocess": "first line, stripped",
    "hyde_max_new_tokens": 128,
}
HYDE_PROMPT = "Write a short Wikipedia-style passage that answers the question.\nQuestion: {question}\nPassage:"
# Retrieval encoders run only when the cache is built; participants receive the cached scores.
ENCODING = {
    "passage_format": "{title}: {text}",  # input to BM25, all encoders and the reranker
    "max_length": 512,
    "dense_s_query_prefix": "Represent this sentence for searching relevant passages: ",
    "dense_l_query_prefix": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
}
SYSTEM_PROMPT = (
    "Answer the question using the passages below. Reply with a short answer "
    'phrase only. If it is a yes/no question, reply "yes" or "no".'
)
USER_PROMPT_TEMPLATE = "Passages:\n{passages}\n\nQuestion: {question}\nAnswer:"
PASSAGE_TEMPLATE = "[{rank}] {title}: {text}"

# Dataset sources. Licenses checked against the official pages on 2026-12-15:
# HotpotQA https://hotpotqa.github.io/ (CC BY-SA 4.0);
# MuSiQue https://github.com/StonyBrookNLP/musique README + LICENSE (CC BY 4.0).
DATASETS = {
    "hotpotqa": {
        "hf_dataset": "hotpotqa/hotpot_qa",
        "revision": "1908d6afbbead072334abe2965f91bd2709910ab",
        "config": "distractor",
        "split": "validation",  # 7,405 questions, 10 paragraphs each
        "license": "CC-BY-SA-4.0",
        "n_queries": 500,
        "stratify_by": "type",  # bridge / comparison
        "sample_seed": 0,
        "metric": "hotpotqa official answer F1 (EM also recorded)",
    },
    "musique": {
        # Mirror of the official MuSiQue-Ans release (official files are on Google Drive);
        # its answerable validation split has the official 2,417 questions, ~20 paragraphs each.
        "hf_dataset": "bdsaglam/musique",
        "revision": "22873a405dd809893b22ada0b499299fb612d2df",
        "config": "answerable",
        "split": "validation",
        "license": "CC-BY-4.0",
        "n_queries": 500,
        "stratify_by": "hops",  # 2 / 3 / 4, from the question id prefix
        "sample_seed": 0,
        "metric": "musique official answer F1 over aliases (EM also recorded)",
    },
}

RETRIEVAL = {
    "pool_top_k_per_route": 100,
    "pool_top_k_fallback": 50,  # used when a pool exceeds pool_max_size
    "pool_max_size": 300,
    "pool_bm25_k1_grid": (0.5, 0.9, 1.2, 1.8),
    "pool_bm25_b_grid": (0.25, 0.5, 0.75, 1.0),
    "rrf_k": 60,
    "dense_s_weight": 1.0,  # anchor weight
}

OFFLINE_DATA = {
    "sampler": "scrambled Sobol on [0, 1]^11, filtered to ctx_k >= 3 (offline_unit_designs)",
    "sobol_seed": 0,
    "stage_a_evaluations": 1000,
    "max_evaluations": 2000,
    "release_below_percentile": 50.0,
    "final_candidates_k": 128,
    # Normalization (Design-Bench): min / max F1 over all 2,000 evaluated designs; d_best is the best released F1.
    "y_min": 0.46114822761779284,
    "y_max": 0.6314231911878971,
    "d_best": 0.5729674969474969,
}

NORM_CHOICES = ("raw", "minmax", "zscore", "rrf")
DENSE_L_DIM_CHOICES = (128, 256, 512, 1024)
WEIGHT_NAMES = ("w_bm25", "w_sparse", "w_dense_l", "w_hyde")
VARIABLE_NAMES = (
    "bm25_k1",
    "bm25_b",
    *WEIGHT_NAMES,
    "norm",
    "dense_l_dim",
    "rerank_depth",
    "rerank_alpha",
    "ctx_k",
)
DIMENSION = len(VARIABLE_NAMES)
DESIGN_BOUNDS = np.tile([0.0, 1.0], (DIMENSION, 1))
WEIGHT_OFF_BELOW = 0.1


def decode_unit_designs(unit: np.ndarray) -> list[dict[str, float | int | str]]:
    """Map unit-cube designs of shape (n, 11) to physical configurations."""

    unit = np.asarray(unit, dtype=float)
    if unit.ndim != 2 or unit.shape[1] != DIMENSION:
        raise ValueError(f"designs must have shape (n, {DIMENSION})")
    if not np.all(np.isfinite(unit)) or np.any(unit < 0.0) or np.any(unit > 1.0):
        raise ValueError("designs must be finite and inside [0, 1]")

    def bin_index(column: np.ndarray, count: int) -> np.ndarray:
        # Equal-width bins; u = 1.0 falls in the last bin.
        return np.minimum(np.floor(column * count).astype(int), count - 1)

    weights = np.where(
        unit[:, 2:6] < WEIGHT_OFF_BELOW,
        0.0,
        10.0 ** ((unit[:, 2:6] - WEIGHT_OFF_BELOW) / (1.0 - WEIGHT_OFF_BELOW) * 3.0 - 2.0),
    )
    norms = bin_index(unit[:, 6], len(NORM_CHOICES))
    dims = bin_index(unit[:, 7], len(DENSE_L_DIM_CHOICES))
    depths = bin_index(unit[:, 8], 101)  # 0..100
    ctx_ks = bin_index(unit[:, 10], 8) + 3  # 3..10; v1.0.4 had 1..10, see v1_to_current

    return [
        {
            "bm25_k1": 0.3 + 1.7 * row[0],
            "bm25_b": row[1],
            **dict(zip(WEIGHT_NAMES, (float(w) for w in weights[i]))),
            "norm": NORM_CHOICES[norms[i]],
            "dense_l_dim": DENSE_L_DIM_CHOICES[dims[i]],
            "rerank_depth": int(depths[i]),
            "rerank_alpha": row[9],
            "ctx_k": int(ctx_ks[i]),
        }
        for i, row in enumerate(unit.tolist())
    ]


def v1_to_current(unit: np.ndarray) -> np.ndarray:
    """Re-encode designs from the v1.0.4 space (ctx_k 1..10 on the last coordinate) for the current one
    (ctx_k 3..10): drop rows with ctx_k 1 or 2 and rescale that coordinate. The decoded configs are unchanged."""

    unit = np.array(unit, dtype=float)
    unit = unit[unit[:, 10] >= 0.2]
    unit[:, 10] = (unit[:, 10] - 0.2) / 0.8
    return unit


def offline_unit_designs(n: int) -> np.ndarray:
    """The first n designs of the offline dataset: the scrambled Sobol sequence drawn in the v1.0.4 space and
    passed through v1_to_current, so Stage A's 800 points with ctx_k >= 3 are designs 0..799."""

    from scipy.stats import qmc

    sobol = qmc.Sobol(DIMENSION, scramble=True, seed=OFFLINE_DATA["sobol_seed"])
    kept = []
    while sum(map(len, kept)) < n:
        kept.append(v1_to_current(sobol.random(1024)))
    return np.concatenate(kept)[:n]
