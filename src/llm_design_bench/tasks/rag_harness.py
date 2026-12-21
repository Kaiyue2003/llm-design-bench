"""RAG harness: retrieval -> fixed-prompt generation (memoized) -> official answer F1/EM."""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from .rag_retrieval import rank_passages
from .rag_spec import GENERATION, PASSAGE_TEMPLATE, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

Messages = list[dict[str, str]]
_PUNCTUATION = set(string.punctuation)


def normalize_answer(text: str) -> str:
    """HotpotQA / SQuAD answer normalization: lower, drop punctuation, drop articles, fix spaces."""

    text = "".join(ch for ch in text.lower() if ch not in _PUNCTUATION)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def hotpotqa_scores(prediction: str, gold: str) -> tuple[float, float]:
    """(F1, EM) exactly as the answer part of the official ``hotpot_evaluate_v1.py``."""

    pred, truth = normalize_answer(prediction), normalize_answer(gold)
    em = float(pred == truth)
    if pred != truth and (pred in ("yes", "no", "noanswer") or truth in ("yes", "no", "noanswer")):
        return 0.0, em
    pred_tokens, truth_tokens = pred.split(), truth.split()
    same = sum((Counter(pred_tokens) & Counter(truth_tokens)).values())
    if same == 0:
        return 0.0, em
    precision, recall = same / len(pred_tokens), same / len(truth_tokens)
    return 2 * precision * recall / (precision + recall), em


def answer_from_output(output: str) -> str:
    """First non-blank line of the generator output, stripped."""

    lines = output.strip().splitlines()
    return lines[0].strip() if lines else ""


def build_messages(question: str, passages: Sequence[Mapping[str, str]]) -> Messages:
    """Chat messages for the frozen prompt; passages must already be truncated to the token limit."""

    block = "\n".join(
        PASSAGE_TEMPLATE.format(rank=rank, title=p["title"], text=p["text"]) for rank, p in enumerate(passages, 1)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(passages=block, question=question)},
    ]


def vllm_generator(model: str, revision: str | None = None) -> Callable[..., list[str]]:
    """Greedy vLLM chat generator with the frozen decoding parameters; needs a GPU and the vllm package."""

    from vllm import LLM, SamplingParams

    g = GENERATION
    llm = LLM(model, revision=revision, dtype=g["dtype"], seed=g["seed"], max_model_len=8192)

    def generate(prompts: list[Messages], max_tokens: int = g["max_new_tokens"]) -> list[str]:
        params = SamplingParams(temperature=g["temperature"], max_tokens=max_tokens, seed=g["seed"])
        return [o.outputs[0].text for o in llm.chat(prompts, params, use_tqdm=False)]

    return generate


def ndcg_at_10(ranked: Sequence[int], gold: Sequence[int]) -> float:
    """Binary-gain nDCG@10 with the supporting passages as the relevant set."""

    gold = set(gold)
    discounts = 1.0 / np.log2(np.arange(2, 12))
    dcg = sum(discounts[i] for i, pid in enumerate(ranked[:10]) if pid in gold)
    ideal = discounts[: min(len(gold), 10)].sum()
    return float(dcg / ideal) if ideal else 0.0


def evaluate(
    configs: Sequence[Mapping],
    cache: Mapping[str, np.ndarray],
    questions: Sequence[Mapping],
    corpus: Sequence[Mapping[str, str]],
    generate: Callable[[list[Messages]], list[str]],
    memo: dict[tuple[str, tuple[int, ...]], str],
) -> list[dict[str, float]]:
    """Run decoded configurations with one generation call for every context not in ``memo``.

    ``memo`` maps (question id, ordered passage ids) to the answer and is updated in place.
    """

    if len(questions) != len(cache["passage_ids"]):
        raise ValueError("questions and retrieval cache rows do not match")
    runs = []
    for config in configs:
        ranked = [[int(pid) for pid in row if pid >= 0] for row in rank_passages(cache, config)]
        runs.append((ranked, [(q["id"], tuple(row[: config["ctx_k"]])) for q, row in zip(questions, ranked)]))
    text = {q["id"]: q["question"] for q in questions}
    missing = list(dict.fromkeys(key for _, keys in runs for key in keys if key not in memo))
    if missing:
        outputs = generate([build_messages(text[qid], [corpus[pid] for pid in ctx]) for qid, ctx in missing])
        if len(outputs) != len(missing):
            raise RuntimeError("generator returned a different number of outputs than prompts")
        memo.update(zip(missing, map(answer_from_output, outputs)))

    results = []
    for ranked, keys in runs:
        scores = np.array([hotpotqa_scores(memo[key], q["answer"]) for key, q in zip(keys, questions)])
        ndcg = np.mean([ndcg_at_10(row, q["gold_passages"]) for row, q in zip(ranked, questions)])
        results.append({"f1": float(scores[:, 0].mean()), "em": float(scores[:, 1].mean()), "ndcg@10": float(ndcg)})
    return results
