"""Phase 1 data build for the RAG task: sample questions, pool dev-set paragraphs into a corpus."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def stratified_sample(labels: Sequence[str], n: int, seed: int) -> list[int]:
    """Sorted indices of a size-n sample that keeps each label's share (largest remainder)."""

    labels = np.asarray(labels)
    if not 0 < n <= len(labels):
        raise ValueError("n must be between 1 and the number of items")
    names, counts = np.unique(labels, return_counts=True)
    quota = counts * n / counts.sum()
    take = np.floor(quota).astype(int)
    take[np.argsort(-(quota - take), kind="stable")[: n - take.sum()]] += 1
    rng = np.random.default_rng(seed)
    picked = [rng.choice(np.flatnonzero(labels == name), size=k, replace=False) for name, k in zip(names, take)]
    return sorted(int(i) for i in np.concatenate(picked))


def build_hotpotqa(rows: Sequence[dict], n_queries: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Return (sampled questions, corpus) from ``hotpotqa/hotpot_qa`` distractor rows.

    The corpus is every row's paragraphs, deduplicated by (title, text), so it uses
    the whole dev set rather than only the sampled questions.
    """

    passage_ids: dict[tuple[str, str], int] = {}
    corpus: list[dict] = []
    own_passages: list[dict[str, int]] = []
    for row in rows:
        own = {}
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"]):
            key = (title, "".join(sentences).strip())  # later sentences carry their own leading space
            if key not in passage_ids:
                passage_ids[key] = len(corpus)
                corpus.append({"id": len(corpus), "title": title, "text": key[1]})
            own[title] = passage_ids[key]
        own_passages.append(own)

    questions = []
    for i in stratified_sample([row["type"] for row in rows], n_queries, seed):
        row, own = rows[i], own_passages[i]
        missing = set(row["supporting_facts"]["title"]) - own.keys()
        if missing:
            raise ValueError(f"question {row['id']}: supporting titles not in its context: {sorted(missing)}")
        questions.append(
            {
                "id": row["id"],
                "question": row["question"],
                "answer": row["answer"],
                "type": row["type"],
                "gold_passages": sorted({own[t] for t in row["supporting_facts"]["title"]}),
            }
        )
    return questions, corpus
