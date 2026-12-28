import json
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from llm_design_bench.problem import OfflineProblem
from llm_design_bench.registry import make
from llm_design_bench.tasks import rag_spec as spec
from llm_design_bench.tasks.rag_spec import DENSE_L_DIM_CHOICES
from llm_design_bench.tasks.rag_task import RagTask


def test_registered_rag_trial_keeps_reference_and_generation_outside_search(tmp_path):
    from llm_design_bench import make_task, run_task

    write_root(tmp_path)
    calls = []

    def generate(prompts):
        calls.append(len(prompts))
        return ["alpha"] * len(prompts)

    task = make_task("rag-hotpotqa", root=tmp_path, generate=generate)
    problem = task.build_problem(0)
    assert task.description == problem.description == RagTask.description
    assert not calls and problem.sample_count == 3
    assert len(problem.metadata.description.design_variables) == spec.DIMENSION
    assert problem.metadata.description.utility.startswith("Mean answer F1")
    report = run_task(
        task, methods=("random_search",), seeds=(0,), candidate_budget=2,
        results_dir=tmp_path / "results", experiment_id="rag-test",
    )
    row = report.per_seed.iloc[0]
    assert calls and row["status"] == "success"
    assert row["raw_max_utility"] == pytest.approx(0.5)
    assert row["refnorm_max_score"] == pytest.approx(RagTask.normalize([0.5])["normalized"][0])
    assert row["d_best_utility"] == pytest.approx(0.52)


def write_root(root):
    zeros = np.zeros((2, 3))
    np.savez(
        root / "cache.npz",
        passage_ids=np.array([[0, 1, -1], [1, 2, -1]]),
        dense_s=np.array([[0.9, 0.1, 0.0], [0.2, 0.8, 0.0]]),
        **{key: zeros for key in ("sparse", "hyde", "rerank", *(f"dense_l_{d}" for d in DENSE_L_DIM_CHOICES))},
        bm25_tf=np.zeros((2, 3, 1)),
        bm25_term_weight=np.zeros((2, 1)),
        bm25_doc_len=np.ones((2, 3)),
        bm25_avgdl=np.array(1.0),
    )
    questions = [
        {"id": "q1", "question": "Q1?", "answer": "alpha", "gold_passages": [0]},
        {"id": "q2", "question": "Q2?", "answer": "beta", "gold_passages": [2]},
    ]
    corpus = [{"title": f"T{i}", "text": f"text {i}"} for i in range(3)]
    release = [{"index": i, "unit": [0.1 * i] * 11, "f1": 0.5 + 0.01 * i} for i in range(3)]
    for name, rows in (("questions", questions), ("corpus", corpus), ("release", release)):
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_rag_task_logs_the_release_and_predicts_with_the_harness(tmp_path):
    write_root(tmp_path)
    prompts = []

    def generate(batch):
        prompts.extend(batch)
        return ["alpha" if "[1] T0:" in p[1]["content"] else "gamma" for p in batch]

    task = make("rag-hotpotqa", root=tmp_path, generate=generate)
    assert task.logged_x.mixtures.shape == (3, 11)
    np.testing.assert_allclose(task.logged_y, [0.5, 0.51, 0.52])

    designs = np.zeros((2, 11))  # every route off, no rerank, ctx_k 3: both questions keep Dense-S order
    f1 = task.predict(task.at_target_fidelity(designs))
    np.testing.assert_allclose(f1, [0.5, 0.5])  # q1 answers alpha (T0 first), q2 answers gamma
    assert len(prompts) == 2 and len(task.memo) == 2  # the duplicate design reuses the memo

    with pytest.raises(ValueError, match="outside"):
        task.predict(task.at_target_fidelity(np.full((1, 11), 1.5)))

    problem = OfflineProblem.from_task(task)
    assert problem.design_dim == 11 and problem.sample_count == 3


def test_rag_task_normalization_uses_the_frozen_references():
    d = spec.OFFLINE_DATA
    out = RagTask.normalize([d["y_min"], d["d_best"], d["y_max"]])
    np.testing.assert_allclose(out["normalized"], [0.0, (d["d_best"] - d["y_min"]) / (d["y_max"] - d["y_min"]), 1.0])
    np.testing.assert_allclose(out["gap_closed"], [(d["y_min"] - d["d_best"]) / (d["y_max"] - d["d_best"]), 0.0, 1.0])


def test_rag_summary_requires_scores_for_the_actual_proposals(tmp_path):
    write_root(tmp_path)
    script = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "rag_methods.py"))
    output = tmp_path / "results"
    script["cmd_propose"](tmp_path, output, ["random_search"], [0], 2)
    method = output / "random_search"
    designs = np.load(method / "designs.npy")
    rows = [{"index": i, "unit": x.tolist(), "f1": 0.5} for i, x in enumerate(designs)]
    shard = method / "shard000.jsonl"
    shard.write_text("".join(json.dumps(row) + "\n" for row in rows))
    script["cmd_summary"](output)
    assert json.loads((output / "summary.json").read_text())["random_search"]["best"]["f1"] == [0.5]
    with pytest.raises(ValueError, match="fresh results"):
        script["cmd_propose"](tmp_path, output, ["random_search"], [1], 2)
    shard.write_text(json.dumps(rows[0]) + "\n" + json.dumps(rows[0]))
    with pytest.raises(ValueError, match="duplicate"):
        script["cmd_summary"](output)
    rows[0]["unit"] = rows[1]["unit"]
    shard.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="differs"):
        script["cmd_summary"](output)
    # The GPU job must reject stale rows before loading its model.
    jobs = Path(__file__).parents[1] / "scripts" / "rag_jobs.py"
    result = subprocess.run(
        [sys.executable, str(jobs), "evaluate", str(tmp_path), str(method),
         "--designs", str(method / "designs.npy")],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0 and "Candidate 0 changed" in result.stderr
