"""Exercise the shared task API with a tiny synthetic memory release."""

from dataclasses import FrozenInstanceError, fields

import pytest
from memory_fixtures import write_memory_release

from llm_design_bench import BenchmarkTask, TaskDescription, make_task, run_task, task_names
from llm_design_bench.evaluation.memory_plan import load_memory_plan
from llm_design_bench.evaluation.memory_protocol import (
    MemorySplitConfig,
    prepare_memory_manifest,
    selector_view,
)
from llm_design_bench.evaluation.memory_run import verify_memory_plan_results
from llm_design_bench.tasks.memory_retrieval import load_memory_dataset


@pytest.fixture
def prepared(tmp_path):
    dataset = load_memory_dataset(write_memory_release(tmp_path, sol_missing=True))
    manifest = prepare_memory_manifest(
        dataset, MemorySplitConfig(0.5, 0.25, 7, ("deepseek", "sol"))
    )
    return dataset, manifest


@pytest.mark.parametrize("partition", ["validation", "holdout"])
def test_memory_problem_is_fixed_and_only_training_has_labels(prepared, partition):
    dataset, manifest = prepared
    assert "memory" in task_names()
    task = make_task("memory", dataset=dataset, manifest=manifest, partition=partition)
    assert isinstance(task, BenchmarkTask)
    assert task.task_id == "memory"
    assert task.method_kind == "memory_selector"
    assert task.method_ids == ("empty", "rank1", "top2", "uniform")
    problem = task.build_problem(seed=0)
    assert isinstance(task.description, TaskDescription)
    assert task.description == problem.description == problem.training_view.description
    text = task.description.prompt_text()
    assert "one ordered tuple" in text and "rank 1 through 8" in text
    assert "ranks 1 and 2 in that order" in text and "answer F1" in text
    assert manifest.train_task_ids[0] not in text
    assert all(query.context_id not in text for query in problem.queries)
    assert problem == task.build_problem(seed=38)
    assert {field.name for field in fields(problem)} == {"training_view", "queries"}
    assert problem.training_view == selector_view(dataset, manifest, "train")
    assert problem.queries == selector_view(dataset, manifest, partition).queries
    assert problem.training_view.training_examples and problem.queries
    assert set(manifest.train_task_ids).isdisjoint(q.task_id for q in problem.queries)
    with pytest.raises(FrozenInstanceError):
        problem.queries = ()


def test_memory_run_preserves_native_plan_replay_and_resume(tmp_path, prepared):
    dataset, manifest = prepared
    task = make_task("memory", dataset=dataset, manifest=manifest, partition="holdout")
    root = tmp_path / "results"
    request = dict(
        methods=("empty", "uniform"),
        seeds=(0,),
        results_dir=root,
        experiment_id="memory-task-test",
    )
    outcomes = run_task(task, **request)
    assert [(o.method_id, o.method_seed) for o in outcomes] == [
        ("empty", 0),
        ("uniform", 0),
    ]
    assert all(not o.reused and o.report.partition == "holdout" for o in outcomes)
    assert outcomes[0].report.agents[0].metrics.reward_minus_paired_empty == 0.0
    assert not outcomes[0].report.agents[1].rank_eligible
    plan = load_memory_plan(next(root.glob("*/plan.json")), dataset, manifest)
    assert "tasks/memory_task.py" in dict(plan.source.files)
    assert plan.budget.decisions_per_context == 1
    verified = verify_memory_plan_results(dataset, manifest, plan, root)
    resumed = run_task(task, **request, resume=True, candidate_budget=1)
    assert resumed == verified and all(o.reused for o in resumed)
    assert [o.report for o in resumed] == [o.report for o in outcomes]


def test_memory_rejects_training_partition(prepared):
    dataset, manifest = prepared
    with pytest.raises(ValueError, match="partition"):
        make_task("memory", dataset=dataset, manifest=manifest, partition="train")


@pytest.mark.parametrize(
    "options", [{"methods": ("spade",)}, {"device": "cuda"}, {"candidate_budget": 128}]
)
def test_memory_rejects_incompatible_requests(tmp_path, prepared, options):
    dataset, manifest = prepared
    task = make_task(
        "memory", dataset=dataset, manifest=manifest, partition="validation"
    )
    root = tmp_path / "results"
    with pytest.raises(ValueError):
        run_task(
            task,
            seeds=(0,),
            results_dir=root,
            experiment_id="memory-task-test",
            **({"methods": ("empty",)} | options),
        )
    assert not root.exists()
