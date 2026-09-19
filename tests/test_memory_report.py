from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from llm_design_bench.evaluation.memory_replay_types import (
    MemoryReplayObservation,
    MemoryReplayResult,
    MemoryReplayScope,
)
from llm_design_bench.evaluation.memory_report import (
    MEMORY_AGGREGATION_POLICY,
    MEMORY_COMPARISON_POLICY,
    summarize_memory_replay,
)


def _row(
    task,
    parent,
    rollout,
    reward,
    em,
    baseline,
    *,
    agent="deepseek",
    context=None,
    seed=3000,
    source_status="completed",
):
    identity = f"{agent}:{parent}:{seed}:{rollout}"
    return MemoryReplayObservation(
        agent=agent,
        task_id=task,
        context_id=context or f"context-{task}",
        parent_episode_id=parent,
        environment_seed=seed,
        rollout_index=rollout,
        selected_memory_ids=("memory-00",),
        status="observed",
        evaluation_id=f"{identity}:chosen",
        reward=reward,
        answer_em=em,
        baseline_evaluation_id=f"{identity}:empty",
        baseline_reward=baseline,
        paired_delta=reward - baseline,
        source_status=source_status,
        missing_reason=None,
    )


def _missing(row):
    return replace(
        row,
        status="missing",
        evaluation_id=None,
        reward=None,
        answer_em=None,
        baseline_evaluation_id=None,
        baseline_reward=None,
        paired_delta=None,
        source_status=None,
        missing_reason="Explicitly missing source observation.",
    )


def _result(rows, *, canonical_missing=None):
    rows = tuple(rows)
    scopes = []
    for agent in sorted({row.agent for row in rows}):
        group = [row for row in rows if row.agent == agent]
        missing = (
            canonical_missing[agent]
            if canonical_missing is not None
            else sum(row.status == "missing" for row in group)
        )
        scopes.append(
            MemoryReplayScope(
                agent=agent,
                task_ids=tuple(sorted({row.task_id for row in group})),
                context_ids=tuple(sorted({row.context_id for row in group})),
                canonical_observation_count=10 * len(group) - missing,
                canonical_missing_count=missing,
            )
        )
    return MemoryReplayResult(
        manifest_id="f" * 64,
        decision_id="d" * 64,
        partition="holdout",
        method_id="fixture_selector",
        method_seed=17,
        scopes=tuple(scopes),
        observations=rows,
    )


@pytest.fixture
def uneven_result():
    # Task A: three parents, two sharing a context, with 2/1/1 rollouts.
    # Task B: one parent with three rollouts. All three weighting levels differ.
    return _result(
        (
            _row("task-a", "parent-a1", 0, 1.0, 1, 0.2, context="context-a-shared"),
            _row(
                "task-a",
                "parent-a1",
                1,
                0.0,
                0,
                0.8,
                context="context-a-shared",
                source_status="truncated",
            ),
            _row("task-a", "parent-a2", 0, 0.9, 0, 0.1, context="context-a-shared"),
            _row("task-a", "parent-a3", 0, 0.3, 0, 0.5, context="context-a-other"),
            _row("task-b", "parent-b1", 0, 0.0, 0, 0.0),
            _row("task-b", "parent-b1", 1, 0.5, 0, 0.5, source_status="truncated"),
            _row("task-b", "parent-b1", 2, 1.0, 1, 0.5),
        )
    )


def test_hand_calculated_rollout_parent_task_equal_weighting(uneven_result):
    report = summarize_memory_replay(uneven_result)
    parents = {parent.parent_episode_id: parent for parent in report.parents}
    assert parents["parent-a1"].metrics.answer_f1 == 0.5
    assert parents["parent-a1"].metrics.answer_em == 0.5
    assert parents["parent-a1"].metrics.reward_minus_paired_empty == pytest.approx(0.0)
    assert parents["parent-a1"].coverage.expected == 2
    assert parents["parent-b1"].coverage.expected == 3
    tasks = {task.task_id: task for task in report.tasks}
    assert tasks["task-a"].parent_count == 3
    assert tasks["task-a"].metrics.answer_f1 == pytest.approx(17 / 30)
    assert tasks["task-a"].metrics.answer_em == pytest.approx(1 / 6)
    assert tasks["task-a"].metrics.reward_minus_paired_empty == pytest.approx(1 / 5)
    assert tasks["task-b"].metrics.answer_f1 == 0.5
    assert tasks["task-b"].metrics.answer_em == pytest.approx(1 / 3)
    assert tasks["task-b"].metrics.reward_minus_paired_empty == pytest.approx(1 / 6)
    agent = report.agents[0]
    assert agent.metrics.answer_f1 == pytest.approx(8 / 15)
    assert agent.metrics.answer_em == 0.25
    assert agent.metrics.reward_minus_paired_empty == pytest.approx(11 / 60)
    assert agent.metrics.answer_f1 != pytest.approx(3.7 / 7)  # Flat rollout mean.
    assert agent.metrics.answer_f1 != pytest.approx(0.55)  # Flat parent mean.
    assert agent.metrics.answer_f1 != pytest.approx(0.5)  # Context-weighted mean.
    assert agent.metrics.answer_f1 != 1.0  # Maximum chosen/candidate reward.
    assert agent.rank_eligible
    assert agent.rank_ineligible_reason is None


def test_coverage_counts_are_rollout_counts_and_truncated_is_retained(uneven_result):
    report = summarize_memory_replay(uneven_result)
    agent = report.agents[0]
    assert asdict(agent.coverage) == {
        "expected": 7,
        "observed": 7,
        "missing": 0,
        "truncated": 2,
        "coverage": 1.0,
    }
    assert agent.canonical_observation_count == 70
    assert agent.canonical_missing_count == 0
    assert (
        agent.task_count,
        agent.parent_count,
        agent.complete_parent_count,
        agent.complete_task_count,
    ) == (2, 4, 4, 2)
    assert report.parents[0].coverage.truncated == 1
    assert report.tasks[0].coverage.truncated == 1


def test_one_missing_selected_observation_propagates_without_available_only_means(
    uneven_result,
):
    rows = list(uneven_result.observations)
    rows[1] = _missing(rows[1])
    report = summarize_memory_replay(_result(rows))
    incomplete_parent = report.parents[0]
    assert asdict(incomplete_parent.metrics) == {
        "answer_f1": None,
        "answer_em": None,
        "reward_minus_paired_empty": None,
    }
    assert incomplete_parent.coverage.coverage == 0.5
    assert report.tasks[0].metrics == incomplete_parent.metrics
    assert report.tasks[0].complete_parent_count == 2
    assert report.tasks[1].metrics.answer_f1 == 0.5
    agent = report.agents[0]
    assert agent.metrics == incomplete_parent.metrics
    assert asdict(agent.coverage) == {
        "expected": 7,
        "observed": 6,
        "missing": 1,
        "truncated": 1,
        "coverage": 6 / 7,
    }
    assert (agent.complete_parent_count, agent.complete_task_count) == (3, 1)
    assert not agent.rank_eligible
    assert agent.rank_ineligible_reason == "canonical_observations_missing"


def test_entire_missing_task_remains_in_counts_and_primary_denominator(uneven_result):
    rows = tuple(
        _missing(row) if row.task_id == "task-b" else row
        for row in uneven_result.observations
    )
    report = summarize_memory_replay(_result(rows))
    task = report.tasks[1]
    assert task.task_id == "task-b"
    assert task.metrics.answer_f1 is None
    assert asdict(task.coverage) == {
        "expected": 3,
        "observed": 0,
        "missing": 3,
        "truncated": 0,
        "coverage": 0.0,
    }
    assert report.agents[0].task_count == 2
    assert report.agents[0].complete_task_count == 1
    assert report.agents[0].metrics.answer_f1 is None


@pytest.mark.parametrize(
    "agent,canonical_missing,reason",
    [
        ("deepseek", 1, "canonical_observations_missing"),
        ("sol", 0, "diagnostic_agent_pending_common_evaluation_policy"),
        ("sol", 1, "diagnostic_agent_pending_common_evaluation_policy"),
    ],
)
def test_chosen_action_coverage_does_not_imply_comparison_eligibility(
    agent, canonical_missing, reason
):
    row = _row("task", "parent", 0, 0.7, 0, 0.2, agent=agent)
    summary = summarize_memory_replay(
        _result((row,), canonical_missing={agent: canonical_missing})
    ).agents[0]
    assert summary.metrics.answer_f1 == 0.7
    assert summary.coverage.coverage == 1.0
    assert summary.coverage.missing == 0
    assert summary.canonical_missing_count == canonical_missing
    assert not summary.rank_eligible
    assert summary.rank_ineligible_reason == reason


def test_agents_never_mix_even_when_task_and_parent_identifiers_match():
    rows = (
        _row("task", "parent", 0, 0.0, 0, 0.2, agent="deepseek"),
        _row("task", "parent", 0, 1.0, 1, 0.3, agent="sol"),
    )
    report = summarize_memory_replay(_result(rows))
    assert [agent.agent for agent in report.agents] == ["deepseek", "sol"]
    assert [agent.metrics.answer_f1 for agent in report.agents] == [0.0, 1.0]
    assert len(report.parents) == len(report.tasks) == 2
    assert report.agents[0].rank_eligible
    assert not report.agents[1].rank_eligible


def test_environment_seeds_are_repetitions_within_parent_not_method_seeds():
    result = _result(
        (
            _row("task", "parent", 0, 0.0, 0, 0.2, seed=3000),
            _row("task", "parent", 0, 1.0, 1, 0.3, seed=9000),
        )
    )
    report = summarize_memory_replay(result)
    assert len(report.parents) == 1
    assert report.parents[0].coverage.expected == 2
    assert report.parents[0].metrics.answer_f1 == 0.5
    assert report.method_seed == 17


def test_deterministic_order_and_frozen_result_identity(uneven_result):
    report = summarize_memory_replay(uneven_result)
    shuffled = replace(
        uneven_result,
        scopes=tuple(
            replace(
                scope,
                task_ids=tuple(reversed(scope.task_ids)),
                context_ids=tuple(reversed(scope.context_ids)),
            )
            for scope in reversed(uneven_result.scopes)
        ),
        observations=tuple(reversed(uneven_result.observations)),
    )
    assert summarize_memory_replay(shuffled) == report
    assert (
        report.manifest_id,
        report.decision_id,
        report.partition,
        report.method_id,
        report.method_seed,
    ) == (
        uneven_result.manifest_id,
        uneven_result.decision_id,
        uneven_result.partition,
        uneven_result.method_id,
        uneven_result.method_seed,
    )
    assert (
        report.aggregation_policy
        == MEMORY_AGGREGATION_POLICY
        == "rollout-parent-task-macro-v1"
    )
    assert (
        report.comparison_policy
        == MEMORY_COMPARISON_POLICY
        == "deepseek-complete-canonical10-v1"
    )
    with pytest.raises(FrozenInstanceError):
        report.agents[0].metrics.answer_f1 = 0


def test_inconsistent_paired_delta_cannot_enter_report():
    row = _row("task", "parent", 0, 0.7, 0, 0.1)
    with pytest.raises(ValueError, match="paired delta"):
        summarize_memory_replay(_result((replace(row, paired_delta=0.9),)))


@pytest.mark.parametrize(
    "change,error",
    [
        ("drop_task", "task/context scope"),
        ("drop_rollout", "canonical10 scope"),
        ("duplicate", "duplicate selected"),
        ("parent_context", "multiple task/context"),
        ("context_action", "inconsistent task or selected"),
        ("fabricated_missing", "cannot carry metric"),
        ("nonfinite", "finite numeric"),
    ],
)
def test_invalid_replay_structure_cannot_shrink_denominators(
    uneven_result, change, error
):
    rows = list(uneven_result.observations)
    if change == "drop_task":
        rows = [row for row in rows if row.task_id != "task-b"]
    elif change == "drop_rollout":
        rows.pop(1)
    elif change == "duplicate":
        rows.append(rows[0])
    elif change == "parent_context":
        rows[1] = replace(rows[1], context_id="different-context")
    elif change == "context_action":
        rows[1] = replace(rows[1], selected_memory_ids=())
    elif change == "fabricated_missing":
        rows[1] = replace(rows[1], status="missing")
    elif change == "nonfinite":
        rows[1] = replace(rows[1], reward=float("nan"))
    changed = replace(uneven_result, observations=tuple(rows))
    if change == "fabricated_missing":
        changed = replace(
            changed,
            scopes=(
                replace(
                    changed.scopes[0],
                    canonical_observation_count=69,
                    canonical_missing_count=1,
                ),
            ),
        )
    with pytest.raises(ValueError, match=error):
        summarize_memory_replay(changed)
