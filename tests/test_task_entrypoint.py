"""Numerical tasks exposed through the public benchmark entry point."""

from pathlib import Path
from dataclasses import replace
import json

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from llm_design_bench import (
    BenchmarkTask,
    OfflineProblem,
    TaskDescription,
    TaskRun,
    make,
    make_task,
    register_task,
    run_task,
    task_names,
)
from llm_design_bench import llmdm_cli, registry
from llm_design_bench.evaluation import BenchmarkTaskSpec, BenchmarkTrial, UnifiedBenchmarkResult
from llm_design_bench.evaluation.data_manifest import prepare_data_manifest
from llm_design_bench.evaluation.formal_methods import FORMAL_METHOD_IDS
from llm_design_bench.evaluation.run_artifacts import verify_successful_attempt
from llm_design_bench.tasks.synthetic_functions import (
    DEFAULT_SYNTHETIC_FUNCTIONS,
    SyntheticFunctionTask,
)
from test_data_manifest import CHECKPOINT, make_fake_root


def test_discover_numerical_tasks_without_external_data() -> None:
    names = task_names()
    assert "data-recipes" in names
    assert "memory" in names
    listed = CliRunner().invoke(llmdm_cli.app, ["tasks"])
    assert listed.exit_code == 0
    assert tuple(json.loads(listed.stdout)) == names
    assert {f"synthetic-{name}" for name in DEFAULT_SYNTHETIC_FUNCTIONS} <= set(names)
    assert len(names) == len(set(names))


def test_synthetic_problem_matches_legacy_dataset_for_each_seed() -> None:
    task = make_task("synthetic-ackley", logged_samples=16)
    assert isinstance(task, BenchmarkTask)
    assert isinstance(task, BenchmarkTaskSpec)
    assert task.task_id == "ackley"
    assert task.method_kind == "offline_bbo"
    assert set(FORMAL_METHOD_IDS) <= set(task.method_ids)

    for seed in (0, 1):
        dataset = make("synthetic-ackley", logged_samples=16, seed=seed)
        assert isinstance(dataset, SyntheticFunctionTask)
        expected = OfflineProblem.from_task(dataset)
        problem = task.build_problem(seed=seed)
        assert task.description == problem.description == expected.description
        assert isinstance(problem, OfflineProblem)
        assert problem.sample_count == 16
        assert torch.equal(problem.train_designs, expected.train_designs)
        assert torch.equal(problem.train_utility, expected.train_utility)
        assert not hasattr(problem, "predict")
        assert not hasattr(problem, "reference_utility")


def test_data_recipes_exposes_only_scale_stratified_rows(tmp_path: Path) -> None:
    root = make_fake_root(tmp_path / "data-recipes")
    task = make_task("data-recipes", data_recipes_root=root)
    assert isinstance(task, BenchmarkTaskSpec)
    assert task.method_kind == "offline_bbo"
    assert set(FORMAL_METHOD_IDS) <= set(task.method_ids)
    problem = task.build_problem(seed=0)
    assert problem.metadata.extra["visible_row_ids"] == [7, 8, 9, 10]
    assert problem.train_utility.tolist() == [-103, -4, -104, -5]
    assert problem.target_context.tolist() == [1000, 19500]
    assert "reference_utility" not in problem.metadata.extra

    fixed = make_task("data-recipes", data_recipes_root=root, logged_model_scale=1000)
    subset = fixed.build_problem(seed=38)
    assert subset.metadata.extra["visible_row_ids"] == [8, 10]
    mask = problem.train_context[:, 0] == 1000
    assert torch.equal(subset.train_utility, problem.train_utility[mask])
    bundle = prepare_data_manifest(root, [root / CHECKPOINT])
    frozen = make_task("data-recipes-1b", data_recipes_root=root, bundle=bundle)
    assert frozen.evaluator_id == bundle.manifest_id
    view = frozen.build_problem(38)
    assert task.description == problem.description == fixed.description == subset.description
    assert frozen.description == view.description == task.description
    assert torch.equal(view.train_utility, subset.train_utility)
    view.train_utility.zero_()
    assert torch.equal(frozen.build_problem(38).train_utility, subset.train_utility)
    with pytest.raises(ValueError, match="frozen data bundle"):
        run_task(
            task, methods=("sobol",), seeds=(0,), experiment_id="trial",
            results_dir=tmp_path / "unversioned", resume=True,
        )


def test_run_task_saves_verifiable_candidates_and_native_report(tmp_path: Path) -> None:
    task = make_task("synthetic-ackley", logged_samples=16)
    results = tmp_path / "results"
    report = run_task(
        task,
        methods=("random_search",),
        seeds=(0,),
        results_dir=results,
        experiment_id="trial",
        candidate_budget=4,
    )
    assert isinstance(report, UnifiedBenchmarkResult)
    assert (results / "method_seed_summary.csv").is_file()
    assert len(report.per_seed) == 1
    row = report.per_seed.iloc[0]
    assert row["status"] == "success"
    assert row["method_id"] == "random_search"
    assert row["task_id"] == task.task_id
    assert row["method_seed"] == 0
    attempt = Path(row["artifact_dir"])
    _, saved = verify_successful_attempt(attempt)
    with np.load(attempt / "candidates.npz", allow_pickle=False) as archive:
        candidates = archive["candidates"]
    dataset = make("synthetic-ackley", logged_samples=16, seed=0)
    assert candidates.shape == (4, dataset.mixture_dim)
    utility = dataset.predict(dataset.at_target_fidelity(candidates))
    assert saved["raw_max_utility"] == pytest.approx(utility.max())


def test_incompatible_method_rejected_before_any_run(tmp_path: Path) -> None:
    task = make_task("synthetic-ackley", logged_samples=16)
    results = tmp_path / "results"
    with pytest.raises(ValueError, match="empty"):
        run_task(
            task,
            methods=("random_search", "empty"),
            seeds=(0,),
            results_dir=results,
            experiment_id="trial",
            candidate_budget=4,
        )
    assert not results.exists()


def test_task_run_rejects_duplicate_seeds(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seeds"):
        TaskRun(
            methods=("random_search",),
            seeds=(0, 0),
            results_dir=tmp_path,
            experiment_id="trial",
        )


def test_registered_numerical_evaluator_needs_no_fidelity_api(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "_TASKS", registry._TASKS.copy())
    root = tmp_path / "demo"
    calls = []

    class Sphere:
        def evaluate(self, designs):
            assert list(root.rglob("candidates.npz"))
            calls.append(len(designs))
            return -np.square(designs).sum(axis=1)

    # An extension may use a context-free OfflineProblem and a raw-array oracle.
    sphere = make_task("synthetic-sphere", logged_samples=16)
    description = replace(sphere.description, context_variables=())

    def trial(seed):
        problem = sphere.build_problem(seed)
        problem = replace(
            problem,
            train_context=torch.empty(problem.sample_count, 0),
            target_context=torch.empty(0),
            metadata=replace(problem.metadata, description=description),
        )
        return BenchmarkTrial(Sphere(), problem, problem.train_utility.numpy())

    def factory():
        return BenchmarkTaskSpec(
            "sphere-demo", "Sphere", "custom", "box", "Box", trial,
            description=description, evaluator_id="v1",
        )

    register_task("sphere-demo", factory)
    with pytest.raises(ValueError, match="already registered"):
        register_task("sphere-demo", factory)
    task = make_task("sphere-demo")
    assert task.build_problem(0).context_dim == 0 and not calls
    options = dict(
        methods=("random_search",), seeds=(0,), results_dir=root,
        experiment_id="001", candidate_budget=4,
    )
    report = run_task(task, **options)
    assert report.per_seed.iloc[0]["experiment_id"] == "001"
    assert report.per_seed.iloc[0]["status"] == "success"
    run_task(task, **options, resume=True)
    assert calls == [4]
    with pytest.raises(ValueError, match="provenance"):
        run_task(replace(task, evaluator_id="v2"), **options, resume=True)
    assert calls == [4]


def test_task_factory_contract(monkeypatch):
    monkeypatch.setattr(registry, "_TASKS", registry._TASKS.copy())
    register_task("bad-task", lambda: object())
    with pytest.raises(TypeError, match="BenchmarkTask"):
        make_task("bad-task")
    with pytest.raises(KeyError, match="unknown task"):
        make_task("never-registered")


def test_custom_task_requires_description_before_any_run(monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "_TASKS", registry._TASKS.copy())

    class CustomTask(BenchmarkTask):
        task_id = "custom"
        method_kind = "custom_selector"
        method_ids = ("select",)

        def build_problem(self, seed):
            pytest.fail("validation must not load any data")

        def run(self, request):
            pytest.fail("validation must precede execution")

    with pytest.raises(TypeError, match="description"):
        CustomTask()

    class InvalidTask(CustomTask):
        description = None

    register_task("invalid", InvalidTask)
    with pytest.raises(TypeError, match="TaskDescription"):
        make_task("invalid")
    with pytest.raises(TypeError, match="TaskDescription"):
        run_task(
            InvalidTask(), methods=("select",), seeds=(0,),
            results_dir=tmp_path, experiment_id="invalid",
        )


def test_task_description_needs_no_trial_and_must_match_every_seed(tmp_path):
    sphere = make_task("synthetic-sphere", logged_samples=4)

    def unexpected_trial(seed):
        pytest.fail("accessing a description must not generate a trial")

    lazy = replace(sphere, trial_factory=unexpected_trial)
    assert isinstance(lazy.description, TaskDescription)
    assert lazy.description.prompt_text().strip()
    with pytest.raises(TypeError, match="TaskDescription"):
        replace(sphere, description=None)

    inconsistent = replace(sphere, description=replace(sphere.description, utility="Changed"))
    with pytest.raises(ValueError, match="trial description"):
        inconsistent.build_problem(38)
    with pytest.raises(ValueError, match="trial description"):
        run_task(
            inconsistent, methods=("best_logged",), seeds=(38,),
            results_dir=tmp_path, experiment_id="inconsistent",
        )
