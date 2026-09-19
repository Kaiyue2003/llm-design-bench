"""Exact replay identity, missingness, and evaluator-boundary regression tests."""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest
from memory_fixtures import (
    MEMORY_IDS,
    jsonl_bytes,
    memory_release_files,
    read_rows,
    refresh_collection_counts,
    write_memory_release,
)

from llm_design_bench.evaluation.memory_decisions import prepare_memory_decisions
from llm_design_bench.evaluation.memory_protocol import (
    MemorySplitConfig,
    prepare_memory_manifest,
)
from llm_design_bench.evaluation.memory_replay import replay_memory_decisions
from llm_design_bench.evaluation.memory_replay_types import MemoryDecision
from llm_design_bench.tasks.memory_retrieval import load_memory_dataset


def _loaded(tmp_path, *, files=None, sol_missing=True):
    dataset = load_memory_dataset(
        write_memory_release(tmp_path, files=files, sol_missing=sol_missing)
    )
    manifest = prepare_memory_manifest(
        dataset, MemorySplitConfig(0.5, 0.25, 31, ("deepseek", "sol"))
    )
    return dataset, manifest


def _partition(manifest, task_id="train/task-1"):
    return next(
        name
        for name in ("train", "validation", "holdout")
        if task_id in getattr(manifest, f"{name}_task_ids")
    )


def _batch(dataset, manifest, *, action=(MEMORY_IDS[0],), partition=None):
    partition = partition or _partition(manifest)
    return prepare_memory_decisions(
        dataset,
        manifest,
        partition=partition,
        method_id="fixture_selector",
        method_seed=7,
        decisions=tuple(
            MemoryDecision(agent.agent, context_id, action)
            for agent in manifest.agent_scopes
            for scope in agent.partitions
            if scope.partition == partition
            for context_id in scope.context_ids
        ),
    )


def _add_group(
    files,
    *,
    suffix,
    seed,
    rollout,
    baseline_reward,
    selected_reward,
    parent=None,
    context_id=None,
):
    context_path = "datasets/deepseek/contexts.jsonl"
    evaluation_path = "datasets/deepseek/evaluations.jsonl"
    contexts = read_rows(files, context_path)
    original = next(
        row for row in contexts if row["context_id"] == "deepseek:context-1"
    )
    if context_id is not None:
        contexts.append(
            original | {"context_id": context_id, "parent_episode_ids": [parent]}
        )
    elif parent is not None and parent not in original["parent_episode_ids"]:
        original["parent_episode_ids"].append(parent)
    files[context_path] = jsonl_bytes(contexts)
    rows = read_rows(files, evaluation_path)
    copies = []
    for row in rows:
        if (
            row["context_id"] != "deepseek:context-1"
            or row["seed"] != 3000
            or row["rollout_index"] != 0
            or row["parent_episode_id"] != "deepseek-parent-1"
        ):
            continue
        reward = selected_reward if row["selected_memory_ids"] else baseline_reward
        copies.append(
            row
            | {
                "evaluation_id": row["evaluation_id"] + suffix,
                "baseline_evaluation_id": row["baseline_evaluation_id"] + suffix,
                "seed": seed,
                "rollout_index": rollout,
                "parent_episode_id": parent or row["parent_episode_id"],
                "context_id": context_id or row["context_id"],
                "reward": reward,
                "answer_em": float(reward == 1),
                "reward_minus_paired_empty": reward - baseline_reward,
            }
        )
    files[evaluation_path] = jsonl_bytes(rows + copies)
    refresh_collection_counts(files, "deepseek")


def test_exact_original_replay_retains_missing_and_full_partition_scope(tmp_path):
    dataset, manifest = _loaded(tmp_path)
    batch = _batch(dataset, manifest)
    result = replay_memory_decisions(dataset, manifest, batch)
    assert result.manifest_id == manifest.manifest_id
    assert result.decision_id == batch.decision_id
    assert (result.method_id, result.method_seed, result.partition) == (
        "fixture_selector",
        7,
        batch.partition,
    )
    assert len(result.observations) == 2 * len(
        getattr(manifest, batch.partition + "_task_ids")
    )
    missing = [row for row in result.observations if row.status == "missing"]
    assert len(missing) == 1
    row = missing[0]
    assert (row.agent, row.task_id, row.environment_seed, row.rollout_index) == (
        "sol",
        "train/task-1",
        3000,
        0,
    )
    assert (
        row.evaluation_id
        is row.reward
        is row.answer_em
        is row.paired_delta
        is row.source_status
        is None
    )
    assert row.baseline_evaluation_id == "sol:evaluation-1-0"
    assert row.baseline_reward == 0.25
    assert row.missing_reason == dataset.corpora["sol"].missing_evaluations[0].reason
    for row in result.observations:
        assert row.task_id != "train/task-0"
        assert not hasattr(row, "prediction")
        if row.status == "observed":
            assert row.reward == row.baseline_reward == 0.25
            assert row.paired_delta == 0
            assert row.source_status == "completed"
            assert row.missing_reason is None
    for actual, source in zip(result.scopes, manifest.agent_scopes, strict=True):
        scope = next(
            item for item in source.partitions if item.partition == batch.partition
        )
        assert actual.context_ids == scope.context_ids
        assert actual.task_ids == getattr(manifest, batch.partition + "_task_ids")
        assert actual.canonical_observation_count == scope.evaluation_count
        assert actual.canonical_missing_count == scope.missing_count


def test_parent_environment_seed_rollout_and_context_are_all_part_of_lookup(tmp_path):
    files = memory_release_files()
    _add_group(
        files,
        suffix="-seed",
        seed=4000,
        rollout=0,
        baseline_reward=0.6,
        selected_reward=0.9,
    )
    _add_group(
        files,
        suffix="-rollout",
        seed=4000,
        rollout=1,
        baseline_reward=0.2,
        selected_reward=0.4,
    )
    _add_group(
        files,
        suffix="-parent",
        seed=3000,
        rollout=0,
        baseline_reward=0.8,
        selected_reward=0.1,
        parent="other-parent",
    )
    _add_group(
        files,
        suffix="-context",
        seed=3000,
        rollout=0,
        baseline_reward=0,
        selected_reward=0.7,
        parent="other-context-parent",
        context_id="deepseek:another-context",
    )
    dataset, manifest = _loaded(tmp_path, files=files)
    result = replay_memory_decisions(dataset, manifest, _batch(dataset, manifest))
    rows = [
        row
        for row in result.observations
        if row.agent == "deepseek" and row.task_id == "train/task-1"
    ]
    actual = {
        (
            row.context_id,
            row.parent_episode_id,
            row.environment_seed,
            row.rollout_index,
        ): (row.reward, row.baseline_reward, row.paired_delta)
        for row in rows
    }
    assert len(rows) == len(actual) == 5
    assert actual[("deepseek:context-1", "deepseek-parent-1", 3000, 0)] == (
        0.25,
        0.25,
        0,
    )
    assert actual[
        ("deepseek:context-1", "deepseek-parent-1", 4000, 0)
    ] == pytest.approx((0.9, 0.6, 0.3))
    assert actual[
        ("deepseek:context-1", "deepseek-parent-1", 4000, 1)
    ] == pytest.approx((0.4, 0.2, 0.2))
    assert actual[("deepseek:context-1", "other-parent", 3000, 0)] == pytest.approx(
        (0.1, 0.8, -0.7)
    )
    assert actual[
        ("deepseek:another-context", "other-context-parent", 3000, 0)
    ] == pytest.approx((0.7, 0, 0.7))


def test_empty_and_ordered_pair_actions_replay_their_actual_rows(tmp_path):
    dataset, manifest = _loaded(tmp_path)
    empty = replay_memory_decisions(
        dataset, manifest, _batch(dataset, manifest, action=())
    )
    assert all(
        row.reward == row.baseline_reward and row.paired_delta == 0
        for row in empty.observations
    )
    pair = replay_memory_decisions(
        dataset, manifest, _batch(dataset, manifest, action=MEMORY_IDS[:2])
    )
    assert all(
        row.selected_memory_ids == MEMORY_IDS[:2]
        and row.reward == 1
        and row.paired_delta == 0.75
        for row in pair.observations
    )
    with pytest.raises(ValueError):
        replay_memory_decisions(
            dataset, manifest, _batch(dataset, manifest, action=MEMORY_IDS[1::-1])
        )


@pytest.mark.parametrize(
    "action", [(MEMORY_IDS[8],), (MEMORY_IDS[9],), ("unknown",), MEMORY_IDS[:3]]
)
def test_recorded_tail_extension_or_unsupported_actions_cannot_be_replayed(
    tmp_path, action
):
    dataset, manifest = _loaded(tmp_path)
    with pytest.raises(ValueError):
        replay_memory_decisions(
            dataset, manifest, _batch(dataset, manifest, action=action)
        )


@pytest.mark.parametrize("partition", ["train", "validation", "holdout"])
def test_only_selected_partition_and_agents_are_replayed(tmp_path, partition):
    dataset, _ = _loaded(tmp_path)
    manifest = prepare_memory_manifest(
        dataset, MemorySplitConfig(0.5, 0.25, 31, ("deepseek",))
    )
    result = replay_memory_decisions(
        dataset, manifest, _batch(dataset, manifest, partition=partition)
    )
    assert {row.agent for row in result.observations} == {"deepseek"}
    assert {row.task_id for row in result.observations} == set(
        getattr(manifest, partition + "_task_ids")
    )
    assert len(result.scopes) == 1


def test_all_missing_group_retains_null_baseline_and_rewards(tmp_path):
    files = memory_release_files()
    path = "datasets/sol/evaluations.jsonl"
    source = read_rows(files, path)
    removed = [row for row in source if row["task_id"] == "train/task-1"]
    files[path] = jsonl_bytes([row for row in source if row not in removed])
    files["datasets/sol/missing_evaluations.jsonl"] = jsonl_bytes(
        [
            {
                key: row[key]
                for key in (
                    "task_id",
                    "context_id",
                    "parent_episode_id",
                    "seed",
                    "rollout_index",
                    "selected_memory_ids",
                )
            }
            | {"collection_phase": "schedule", "reason": "Entire group unavailable."}
            for row in removed
            if row["collection_phase"] == "original"
        ]
    )
    refresh_collection_counts(files, "sol")
    dataset, manifest = _loaded(tmp_path, files=files)
    result = replay_memory_decisions(dataset, manifest, _batch(dataset, manifest))
    row = next(
        row
        for row in result.observations
        if row.agent == "sol" and row.task_id == "train/task-1"
    )
    assert row.status == "missing"
    assert (
        row.reward
        is row.baseline_reward
        is row.baseline_evaluation_id
        is row.paired_delta
        is None
    )


def test_extension_cannot_supply_missing_original_outcome(tmp_path):
    dataset, manifest = _loaded(tmp_path)
    corpus = dataset.corpora["sol"]
    empty = next(
        row for row in corpus.evaluations if row.evaluation_id == "sol:evaluation-1-0"
    )
    extension = replace(
        empty,
        evaluation_id="sol:extension-imposter",
        selected_memory_ids=(MEMORY_IDS[0],),
        collection_phase="reranker_extension",
        reward=1,
        answer_em=1,
        reward_minus_paired_empty=0.75,
    )
    # A loaded release would reject the collision too. Exercise the replay boundary
    # independently with a directly constructed corpus that contains both records.
    corpus = replace(corpus, evaluations=(*corpus.evaluations, extension))
    dataset = replace(dataset, corpora=dict(dataset.corpora) | {"sol": corpus})
    manifest = prepare_memory_manifest(dataset, manifest.config)
    result = replay_memory_decisions(dataset, manifest, _batch(dataset, manifest))
    row = next(
        row
        for row in result.observations
        if row.agent == "sol" and row.task_id == "train/task-1"
    )
    assert row.status == "missing" and row.reward is None


@pytest.mark.parametrize(
    "change", ["seed", "baseline", "delta", "reward", "reward_large", "em", "duplicate"]
)
def test_replay_rechecks_pairing_and_labels_after_direct_record_replacement(
    tmp_path, change
):
    dataset, manifest = _loaded(tmp_path)
    corpus = dataset.corpora["deepseek"]
    rows = list(corpus.evaluations)
    index = next(
        i
        for i, row in enumerate(rows)
        if row.evaluation_id == "deepseek:evaluation-1-1"
    )
    if change == "duplicate":
        rows.append(rows[index])
    else:
        kwargs = {
            "seed": {"seed": 3001},
            "baseline": {"baseline_evaluation_id": "deepseek:evaluation-2-0"},
            "delta": {"reward_minus_paired_empty": 0.5},
            "reward": {"reward": float("nan")},
            "reward_large": {"reward": 10**4000},
            "em": {"answer_em": 0.5},
        }[change]
        rows[index] = replace(rows[index], **kwargs)
    dataset = replace(
        dataset,
        corpora=dict(dataset.corpora)
        | {"deepseek": replace(corpus, evaluations=tuple(rows))},
    )
    with pytest.raises(ValueError):
        replay_memory_decisions(dataset, manifest, _batch(dataset, manifest))


def test_source_order_and_method_seed_do_not_change_replayed_rewards(tmp_path):
    dataset, manifest = _loaded(tmp_path)
    batch = _batch(dataset, manifest)
    result = replay_memory_decisions(dataset, manifest, batch)
    reordered = replace(
        dataset,
        corpora={
            agent: replace(
                corpus,
                evaluations=tuple(reversed(corpus.evaluations)),
                missing_evaluations=tuple(reversed(corpus.missing_evaluations)),
            )
            for agent, corpus in reversed(list(dataset.corpora.items()))
        },
    )
    assert replay_memory_decisions(reordered, manifest, batch) == result
    second = replay_memory_decisions(
        dataset, manifest, replace(batch, method_seed=9999)
    )
    assert second.observations == result.observations
    assert second.decision_id != result.decision_id


@pytest.mark.parametrize(
    "change",
    ["untyped", "manifest", "partition", "missing", "duplicate", "unknown_context"],
)
def test_invalid_decision_batches_fail_before_replay(tmp_path, change):
    dataset, manifest = _loaded(tmp_path)
    batch = _batch(dataset, manifest)
    if change == "untyped":
        batch = asdict(batch)
    elif change == "manifest":
        batch = replace(batch, manifest_id="0" * 64)
    elif change == "partition":
        batch = replace(batch, partition="quarantine")
    elif change == "missing":
        batch = replace(batch, decisions=batch.decisions[1:])
    elif change == "duplicate":
        batch = replace(batch, decisions=(*batch.decisions, batch.decisions[0]))
    else:
        batch = replace(
            batch,
            decisions=(
                replace(batch.decisions[0], context_id="deepseek:unknown"),
                *batch.decisions[1:],
            ),
        )
    with pytest.raises(ValueError):
        replay_memory_decisions(dataset, manifest, batch)
