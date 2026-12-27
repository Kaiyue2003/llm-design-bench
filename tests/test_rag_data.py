import pytest

from llm_design_bench.tasks.rag_data import build_hotpotqa, stratified_sample


def test_stratified_sample_keeps_shares_and_is_deterministic():
    labels = ["bridge"] * 80 + ["comparison"] * 20
    picked = stratified_sample(labels, 10, seed=0)
    assert picked == stratified_sample(labels, 10, seed=0)
    assert picked == sorted(set(picked)) and len(picked) == 10
    assert sum(labels[i] == "comparison" for i in picked) == 2


def test_stratified_sample_gives_leftover_slots_to_largest_remainders():
    labels = ["a"] * 5 + ["b"] * 3 + ["c"] * 2  # quotas for n=4: 2.0, 1.2, 0.8
    picked = [labels[i] for i in stratified_sample(labels, 4, seed=1)]
    assert (picked.count("a"), picked.count("b"), picked.count("c")) == (2, 1, 1)


def _row(qid, kind, titles, support):
    return {
        "id": qid,
        "question": f"question {qid}",
        "answer": "x",
        "type": kind,
        "context": {"title": titles, "sentences": [[f"{t} one.", f" {t} two."] for t in titles]},
        "supporting_facts": {"title": support, "sent_id": [0] * len(support)},
    }


def test_build_hotpotqa_pools_and_deduplicates_paragraphs():
    rows = [_row("q1", "bridge", ["A", "B"], ["A", "B", "A"]), _row("q2", "comparison", ["B", "C"], ["C"])]
    questions, corpus = build_hotpotqa(rows, n_queries=2, seed=0)
    assert [p["title"] for p in corpus] == ["A", "B", "C"]
    assert corpus[1]["text"] == "B one. B two."
    assert [q["gold_passages"] for q in questions] == [[0, 1], [2]]


def test_build_hotpotqa_rejects_a_supporting_title_outside_the_context():
    with pytest.raises(ValueError, match="supporting titles"):
        build_hotpotqa([_row("q1", "bridge", ["A"], ["Z"])], n_queries=1, seed=0)
