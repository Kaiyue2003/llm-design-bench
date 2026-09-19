"""Opt-in check of the external v1 release; never writes a real-data manifest."""

from __future__ import annotations

import os

import pytest

from llm_design_bench.evaluation.memory_decisions import (
    prepare_memory_decisions,
    save_memory_decisions,
)
from llm_design_bench.evaluation.memory_protocol import (
    MemorySplitConfig,
    prepare_memory_manifest,
    selector_view,
)
from llm_design_bench.evaluation.memory_replay_io import (
    evaluate_saved_memory_decisions,
    verify_memory_replay,
)
from llm_design_bench.optimizers.memory_baselines import (
    MEMORY_BASELINE_IDS,
    select_memory_baseline,
)
from llm_design_bench.tasks.memory_retrieval import load_memory_dataset

_ZIP_PATH = os.environ.get("MEMORY_RETRIEVAL_V1_ZIP")
pytestmark = pytest.mark.skipif(
    not _ZIP_PATH, reason="set MEMORY_RETRIEVAL_V1_ZIP for the external release"
)


@pytest.fixture(scope="module")
def release_dataset():
    assert _ZIP_PATH is not None
    return load_memory_dataset(
        _ZIP_PATH,
        expected_sha256="64942e0c130f784b22078fdc560e79e620397ab62f72e8f510388993cf1b6fd7",
    )


def test_pinned_memory_release_counts_grouping_and_safe_views(release_dataset):
    dataset = release_dataset
    assert len(dataset.memories) == 22_770
    assert len(dataset.file_sha256) == 27
    for agent, contexts, evaluations, missing in (
        ("deepseek", 1_231, 27_358, 0),
        ("sol", 1_032, 27_509, 41),
    ):
        corpus = dataset.corpora[agent]
        assert len(corpus.task_ids) == 1_000
        assert len(corpus.contexts) == contexts
        assert len(corpus.evaluations) == evaluations
        assert len(corpus.missing_evaluations) == missing

    # Diagnostic fractions only: no official configuration or manifest is saved.
    manifest = prepare_memory_manifest(
        dataset, MemorySplitConfig(0.6, 0.2, 0, agents=("deepseek", "sol"))
    )
    assert len(manifest.quarantined_task_ids) == 51
    partitions = (
        set(manifest.train_task_ids),
        set(manifest.validation_task_ids),
        set(manifest.holdout_task_ids),
        set(manifest.quarantined_task_ids),
    )
    assert sum(map(len, partitions[:3])) == 949
    assert sum(map(len, partitions)) == len(set.union(*partitions)) == 1_000
    for scope, expected, missing in zip(
        manifest.agent_scopes, (19_860, 19_958), (0, 32), strict=True
    ):
        assert sum(part.evaluation_count for part in scope.partitions) == expected
        assert sum(part.missing_count for part in scope.partitions) == missing
    for partition in ("train", "validation", "holdout"):
        view = selector_view(dataset, manifest, partition)
        assert view.queries
        assert bool(view.training_examples) == (partition == "train")
        expected_tasks = set(getattr(manifest, partition + "_task_ids"))
        assert {query.task_id for query in view.queries} == expected_tasks


@pytest.mark.parametrize("method_id", MEMORY_BASELINE_IDS)
def test_real_release_baseline_replay_and_artifact_verification(
    release_dataset, tmp_path, method_id
):
    # Diagnostic split only; pytest temporary outputs are not a formal experiment.
    dataset = release_dataset
    manifest = prepare_memory_manifest(
        dataset, MemorySplitConfig(0.6, 0.2, 0, ("deepseek", "sol"))
    )
    view = selector_view(dataset, manifest, "holdout")
    batch = prepare_memory_decisions(
        dataset,
        manifest,
        partition="holdout",
        method_id=method_id,
        method_seed=0,
        decisions=select_memory_baseline(
            view.queries, method_id=method_id, method_seed=0
        ),
    )
    choices = save_memory_decisions(
        batch, tmp_path / "choices.json", dataset=dataset, manifest=manifest
    )
    report = evaluate_saved_memory_decisions(
        dataset, manifest, choices, tmp_path / "replay"
    )
    assert report == verify_memory_replay(
        tmp_path / "replay", dataset=dataset, manifest=manifest
    )
    deepseek, sol = report.agents
    assert deepseek.rank_eligible and not sol.rank_eligible
    assert deepseek.coverage.missing == 0 and deepseek.coverage.coverage == 1
    assert deepseek.task_count == sol.task_count == len(manifest.holdout_task_ids)
    assert (
        deepseek.metrics.answer_f1 is not None and 0 <= deepseek.metrics.answer_f1 <= 1
    )
    if sol.coverage.missing:
        assert sol.metrics.answer_f1 is None
    if method_id == "empty":
        assert deepseek.metrics.reward_minus_paired_empty == 0
        assert sol.metrics.reward_minus_paired_empty == 0


def test_real_release_frozen_runner_and_resume(release_dataset, tmp_path, monkeypatch):
    """Temporary diagnostic plan only; never freezes a shared official split."""
    from llm_design_bench.evaluation import memory_run
    from llm_design_bench.evaluation.memory_plan import freeze_memory_plan

    dataset = release_dataset
    manifest = prepare_memory_manifest(
        dataset, MemorySplitConfig(0.6, 0.2, 0, ("deepseek",))
    )
    plan = freeze_memory_plan(
        dataset,
        manifest,
        experiment_id="pytest-diagnostic-only",
        partition="holdout",
        methods=MEMORY_BASELINE_IDS,
        method_seeds=(0,),
    )
    output = tmp_path / "runs"
    results = memory_run.run_memory_plan(dataset, manifest, plan, output)
    assert len(results) == 4 and all(not row.reused for row in results)

    def forbid_selection(*args, **kwargs):
        raise AssertionError("completed real-release resume must not select again")

    monkeypatch.setattr(memory_run, "create_memory_selector", forbid_selection)
    reused = memory_run.run_memory_plan(dataset, manifest, plan, output, resume=True)
    assert all(row.reused for row in reused)
    assert reused == memory_run.verify_memory_plan_results(
        dataset, manifest, plan, output
    )
