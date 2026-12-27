import math

import numpy as np
import pytest

from llm_design_bench.tasks.rag_harness import (
    answer_from_output,
    build_messages,
    evaluate,
    hotpotqa_scores,
    ndcg_at_10,
)
from llm_design_bench.tasks.rag_spec import DENSE_L_DIM_CHOICES, SYSTEM_PROMPT, decode_unit_designs


@pytest.mark.parametrize(
    ("prediction", "gold", "f1", "em"),
    [
        ("The Eiffel Tower.", "eiffel tower", 1.0, 1.0),
        ("Paris, France", "Paris", 2 / 3, 0.0),
        ("yes", "no", 0.0, 0.0),
        ("No.", "no", 1.0, 1.0),
        ("yes it is", "yes", 0.0, 0.0),  # gold is yes/no and differs: zero, as in the official script
        ("", "Paris", 0.0, 0.0),
    ],
)
def test_hotpotqa_scores_follow_the_official_script(prediction, gold, f1, em):
    assert hotpotqa_scores(prediction, gold) == (pytest.approx(f1), em)


def test_answer_is_first_non_blank_line():
    assert answer_from_output("\n  Paris \nBecause the passage says so.") == "Paris"
    assert answer_from_output("   ") == ""


def test_messages_use_the_frozen_prompt():
    messages = build_messages("Who?", [{"title": "A", "text": "x"}, {"title": "B", "text": "y"}])
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert messages[1] == {"role": "user", "content": "Passages:\n[1] A: x\n[2] B: y\n\nQuestion: Who?\nAnswer:"}


def test_ndcg_at_10():
    assert ndcg_at_10([1, 7], [1, 7]) == pytest.approx(1.0)
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_10([5, 1, 7], [1, 7]) == pytest.approx(expected)


def test_evaluate_scores_and_generates_each_context_once():
    zeros = np.zeros((2, 3))
    cache = {
        "passage_ids": np.array([[0, 1, -1], [1, 2, -1]]),
        "dense_s": np.array([[0.9, 0.1, 0.0], [0.2, 0.8, 0.0]]),
        **{key: zeros for key in ("sparse", "hyde", "rerank", *(f"dense_l_{d}" for d in DENSE_L_DIM_CHOICES))},
        "bm25_tf": np.zeros((2, 3, 1)),
        "bm25_term_weight": np.zeros((2, 1)),
        "bm25_doc_len": np.ones((2, 3)),
        "bm25_avgdl": np.array(1.0),
    }
    questions = [
        {"id": "q1", "question": "Q1?", "answer": "alpha", "gold_passages": [0]},
        {"id": "q2", "question": "Q2?", "answer": "beta", "gold_passages": [2]},
    ]
    corpus = [{"title": f"T{i}", "text": f"text {i}"} for i in range(3)]
    batches = []

    def generate(prompts):
        batches.append(len(prompts))
        return ["alpha\nextra" if "[1] T0:" in p[1]["content"] else "gamma" for p in prompts]

    config = {**decode_unit_designs(np.zeros((1, 11)))[0], "ctx_k": 1}  # every route off, no rerank
    memo = {}
    same_contexts = {**config, "rerank_alpha": 0.9}  # alpha is inactive without rerank
    results = evaluate([config, same_contexts, {**config, "ctx_k": 2}], cache, questions, corpus, generate, memo)
    assert results[0] == results[1] == {"f1": 0.5, "em": 0.5, "ndcg@10": 1.0}
    assert batches == [4] and len(memo) == 4  # 2 questions x (top-1, top-2) contexts, one call
    evaluate([same_contexts], cache, questions, corpus, generate, memo)
    assert batches == [4]
