"""Parent- and task-balanced summaries of evaluator-owned memory replay.

Each parent's rollouts have equal weight; each task's parents have equal weight;
and each agent's tasks have equal weight. Contexts do not introduce another
weighting layer. Missing selected observations propagate as unavailable metrics,
not zero rewards or available-only averages.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import fsum, isclose, isfinite

from llm_design_bench.evaluation.memory_replay_types import (
    MEMORY_REPLAY_SCHEMA_VERSION,
    MemoryReplayObservation,
    MemoryReplayResult,
    MemoryReplayScope,
)

MEMORY_REPORT_SCHEMA_VERSION = 1
MEMORY_AGGREGATION_POLICY = "rollout-parent-task-macro-v1"
MEMORY_COMPARISON_POLICY = "deepseek-complete-canonical10-v1"


@dataclass(frozen=True, slots=True)
class MemoryReplayMetrics:
    answer_f1: float | None
    answer_em: float | None
    reward_minus_paired_empty: float | None


@dataclass(frozen=True, slots=True)
class MemoryReplayCoverage:
    expected: int
    observed: int
    missing: int
    truncated: int
    coverage: float


@dataclass(frozen=True, slots=True)
class MemoryParentReport:
    agent: str
    task_id: str
    context_id: str
    parent_episode_id: str
    metrics: MemoryReplayMetrics
    coverage: MemoryReplayCoverage


@dataclass(frozen=True, slots=True)
class MemoryTaskReport:
    agent: str
    task_id: str
    parent_count: int
    complete_parent_count: int
    metrics: MemoryReplayMetrics
    coverage: MemoryReplayCoverage


@dataclass(frozen=True, slots=True)
class MemoryAgentReport:
    agent: str
    task_count: int
    parent_count: int
    complete_parent_count: int
    complete_task_count: int
    metrics: MemoryReplayMetrics
    coverage: MemoryReplayCoverage
    canonical_observation_count: int
    canonical_missing_count: int
    rank_eligible: bool
    rank_ineligible_reason: str | None


@dataclass(frozen=True, slots=True)
class MemoryReplayReport:
    schema_version: int
    manifest_id: str
    decision_id: str
    partition: str
    method_id: str
    method_seed: int
    aggregation_policy: str
    comparison_policy: str
    parents: tuple[MemoryParentReport, ...]
    tasks: tuple[MemoryTaskReport, ...]
    agents: tuple[MemoryAgentReport, ...]


def _strict_mean(values: tuple[float | None, ...]) -> float | None:
    """A single unavailable child makes its parent's metric unavailable."""
    if not values or any(value is None for value in values):
        return None
    return fsum(value for value in values if value is not None) / len(values)


def _mean_metrics(metrics: tuple[MemoryReplayMetrics, ...]) -> MemoryReplayMetrics:
    return MemoryReplayMetrics(
        answer_f1=_strict_mean(tuple(item.answer_f1 for item in metrics)),
        answer_em=_strict_mean(tuple(item.answer_em for item in metrics)),
        reward_minus_paired_empty=_strict_mean(
            tuple(item.reward_minus_paired_empty for item in metrics)
        ),
    )


def _sum_coverage(coverage: tuple[MemoryReplayCoverage, ...]) -> MemoryReplayCoverage:
    expected = sum(item.expected for item in coverage)
    observed = sum(item.observed for item in coverage)
    return MemoryReplayCoverage(
        expected=expected,
        observed=observed,
        missing=sum(item.missing for item in coverage),
        truncated=sum(item.truncated for item in coverage),
        coverage=observed / expected if expected else 0.0,
    )


def _observation_metrics(row: MemoryReplayObservation) -> MemoryReplayMetrics:
    values = (row.reward, row.answer_em, row.paired_delta)
    if row.status == "missing":
        if any(value is not None for value in values):
            raise ValueError("missing replay observations cannot carry metric values")
        return MemoryReplayMetrics(None, None, None)
    if row.status != "observed" or row.source_status not in ("completed", "truncated"):
        raise ValueError("unknown replay observation status")
    for value in (*values, row.baseline_reward):
        if value is None or type(value) not in (int, float) or not isfinite(value):
            raise ValueError("observed replay metrics must be finite numeric values")
    # The checks above narrow values at runtime; explicit None checks also make
    # the evaluator-owned optional fields safe for static type checkers.
    if (
        row.reward is None
        or row.answer_em is None
        or row.paired_delta is None
        or row.baseline_reward is None
    ):
        raise ValueError("observed replay metrics must not be missing")
    if not (
        0 <= row.reward <= 1
        and row.answer_em in (0, 1)
        and 0 <= row.baseline_reward <= 1
    ):
        raise ValueError("replay F1, exact match, or baseline reward is out of range")
    if not isclose(
        row.paired_delta, row.reward - row.baseline_reward, rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("replay paired delta disagrees with its paired empty reward")
    return MemoryReplayMetrics(row.reward, row.answer_em, row.paired_delta)


def _validate_scope(
    scope: MemoryReplayScope, rows: tuple[MemoryReplayObservation, ...]
) -> None:
    """A missing task or selected rollout must not become a smaller denominator."""
    if (
        not scope.task_ids
        or not scope.context_ids
        or len(set(scope.task_ids)) != len(scope.task_ids)
        or len(set(scope.context_ids)) != len(scope.context_ids)
        or {row.task_id for row in rows} != set(scope.task_ids)
        or {row.context_id for row in rows} != set(scope.context_ids)
    ):
        raise ValueError(
            "replay observations do not cover the declared task/context scope"
        )
    counts = (scope.canonical_observation_count, scope.canonical_missing_count)
    if any(type(count) is not int or count < 0 for count in counts) or sum(
        counts
    ) != 10 * len(rows):
        raise ValueError(
            "replay selected rollout count disagrees with canonical10 scope"
        )
    if sum(row.status == "missing" for row in rows) > scope.canonical_missing_count:
        raise ValueError("selected missing observations exceed canonical missing scope")


def _parent_report(rows: tuple[MemoryReplayObservation, ...]) -> MemoryParentReport:
    first = rows[0]
    observed = sum(row.status == "observed" for row in rows)
    return MemoryParentReport(
        agent=first.agent,
        task_id=first.task_id,
        context_id=first.context_id,
        parent_episode_id=first.parent_episode_id,
        metrics=_mean_metrics(tuple(_observation_metrics(row) for row in rows)),
        coverage=MemoryReplayCoverage(
            expected=len(rows),
            observed=observed,
            missing=len(rows) - observed,
            truncated=sum(
                row.status == "observed" and row.source_status == "truncated"
                for row in rows
            ),
            coverage=observed / len(rows),
        ),
    )


def _task_report(
    agent: str, task_id: str, parents: tuple[MemoryParentReport, ...]
) -> MemoryTaskReport:
    return MemoryTaskReport(
        agent=agent,
        task_id=task_id,
        parent_count=len(parents),
        complete_parent_count=sum(parent.coverage.missing == 0 for parent in parents),
        metrics=_mean_metrics(tuple(parent.metrics for parent in parents)),
        coverage=_sum_coverage(tuple(parent.coverage for parent in parents)),
    )


def _agent_report(
    scope: MemoryReplayScope, tasks: tuple[MemoryTaskReport, ...]
) -> MemoryAgentReport:
    coverage = _sum_coverage(tuple(task.coverage for task in tasks))
    if scope.agent != "deepseek":
        reason = "diagnostic_agent_pending_common_evaluation_policy"
    elif scope.canonical_missing_count:
        reason = "canonical_observations_missing"
    elif coverage.missing or not coverage.expected:
        reason = "selected_observations_missing"
    else:
        reason = None
    return MemoryAgentReport(
        agent=scope.agent,
        task_count=len(tasks),
        parent_count=sum(task.parent_count for task in tasks),
        complete_parent_count=sum(task.complete_parent_count for task in tasks),
        complete_task_count=sum(task.coverage.missing == 0 for task in tasks),
        metrics=_mean_metrics(tuple(task.metrics for task in tasks)),
        coverage=coverage,
        canonical_observation_count=scope.canonical_observation_count,
        canonical_missing_count=scope.canonical_missing_count,
        rank_eligible=reason is None,
        rank_ineligible_reason=reason,
    )


def summarize_memory_replay(result: MemoryReplayResult) -> MemoryReplayReport:
    """Summarize one fixed decision batch without dropping incomplete outcomes.

    The input comes from the evaluator, never a method-generated results table.
    Environment seeds and rollout indices remain repeated observations within a
    parent; ``method_seed`` is preserved solely as this decision batch's identity.
    DeepSeek requires complete canonical support to be rank eligible. Sol stays
    diagnostic even when the chosen actions happen to have complete observations.
    """
    if (
        type(result.schema_version) is not int
        or result.schema_version != MEMORY_REPLAY_SCHEMA_VERSION
    ):
        raise ValueError("unknown memory replay schema version")
    scopes = tuple(sorted(result.scopes, key=lambda scope: scope.agent))
    if not scopes or len({scope.agent for scope in scopes}) != len(scopes):
        raise ValueError("replay scopes must contain unique agents")
    if {row.agent for row in result.observations} != {scope.agent for scope in scopes}:
        raise ValueError("replay observation agents disagree with declared scope")
    grouped: dict[tuple[str, str, str], list[MemoryReplayObservation]] = defaultdict(
        list
    )
    parent_identity: dict[tuple[str, str], tuple[str, str]] = {}
    context_identity: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {}
    observation_keys: set[tuple[str, str, int, int]] = set()
    for row in result.observations:
        parent_key = (row.agent, row.parent_episode_id)
        identity = (row.task_id, row.context_id)
        if parent_identity.setdefault(parent_key, identity) != identity:
            raise ValueError("a replay parent maps to multiple task/context identities")
        context_key = (row.agent, row.context_id)
        decision = (row.task_id, row.selected_memory_ids)
        if context_identity.setdefault(context_key, decision) != decision:
            raise ValueError(
                "a replay context has inconsistent task or selected action"
            )
        key = (*parent_key, row.environment_seed, row.rollout_index)
        if key in observation_keys:
            raise ValueError("duplicate selected replay rollout")
        observation_keys.add(key)
        grouped[(row.agent, row.task_id, row.parent_episode_id)].append(row)
    for scope in scopes:
        _validate_scope(
            scope, tuple(row for row in result.observations if row.agent == scope.agent)
        )
    parents = tuple(
        _parent_report(
            tuple(
                sorted(
                    grouped[key],
                    key=lambda row: (row.environment_seed, row.rollout_index),
                )
            )
        )
        for key in sorted(grouped)
    )
    tasks = tuple(
        _task_report(
            scope.agent,
            task_id,
            tuple(
                parent
                for parent in parents
                if parent.agent == scope.agent and parent.task_id == task_id
            ),
        )
        for scope in scopes
        for task_id in sorted(scope.task_ids)
    )
    return MemoryReplayReport(
        schema_version=MEMORY_REPORT_SCHEMA_VERSION,
        manifest_id=result.manifest_id,
        decision_id=result.decision_id,
        partition=result.partition,
        method_id=result.method_id,
        method_seed=result.method_seed,
        aggregation_policy=MEMORY_AGGREGATION_POLICY,
        comparison_policy=MEMORY_COMPARISON_POLICY,
        parents=parents,
        tasks=tasks,
        agents=tuple(
            _agent_report(
                scope, tuple(task for task in tasks if task.agent == scope.agent)
            )
            for scope in scopes
        ),
    )
