"""Exact original-observation replay for frozen memory-retrieval decisions."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TypeAlias, cast

from llm_design_bench.evaluation.memory_decisions import validate_decision_batch
from llm_design_bench.evaluation.memory_protocol import (
    MemoryManifest,
    MemoryPartition,
)
from llm_design_bench.evaluation.memory_replay_types import (
    MemoryDecisionBatch,
    MemoryReplayObservation,
    MemoryReplayResult,
    MemoryReplayScope,
)
from llm_design_bench.tasks.memory_types import (
    MemoryContext,
    MemoryDataset,
    MemoryEvaluation,
    MissingMemoryEvaluation,
)

_RolloutKey: TypeAlias = tuple[str, str, str, int, int]
_ObservationKey: TypeAlias = tuple[str, str, str, int, int, tuple[str, ...]]


def _observation_key(
    row: MemoryEvaluation | MissingMemoryEvaluation,
    agent: str,
    contexts: Mapping[str, MemoryContext],
    allowed_contexts: set[str],
    action_ranks: tuple[tuple[int, ...], ...],
) -> _ObservationKey:
    """Check group identity again at the replay boundary, including scalar types."""
    if row.agent != agent or row.context_id not in allowed_contexts:
        raise ValueError("replay observation is outside the agent/context scope")
    context = contexts[row.context_id]
    if (
        row.task_id != context.task_id
        or row.parent_episode_id not in context.parent_episode_ids
    ):
        raise ValueError("replay observation task/parent does not match its context")
    if any(
        type(value) is not int or value < 0 for value in (row.seed, row.rollout_index)
    ):
        raise ValueError("replay seed and rollout_index must be nonnegative integers")
    actions = {
        tuple(context.candidate_memory_ids[rank - 1] for rank in ranks)
        for ranks in action_ranks
    }
    if row.selected_memory_ids not in actions:
        raise ValueError(
            "replay observation is outside the ordered canonical action scope"
        )
    return (
        agent,
        row.context_id,
        row.parent_episode_id,
        row.seed,
        row.rollout_index,
        row.selected_memory_ids,
    )


def _scoped_observations(
    dataset: MemoryDataset, manifest: MemoryManifest, partition: MemoryPartition
) -> tuple[
    dict[_ObservationKey, MemoryEvaluation],
    dict[_ObservationKey, MissingMemoryEvaluation],
]:
    """Index only the manifest's original rows and explicit scheduled missing rows."""
    observed: dict[_ObservationKey, MemoryEvaluation] = {}
    missing: dict[_ObservationKey, MissingMemoryEvaluation] = {}
    for agent_scope in manifest.agent_scopes:
        agent = agent_scope.agent
        corpus = dataset.corpora[agent]
        scope = next(
            item for item in agent_scope.partitions if item.partition == partition
        )
        context_ids = set(scope.context_ids)
        evaluation_ids = set(scope.evaluation_ids)
        seen_ids: set[str] = set()
        for row in corpus.evaluations:
            if row.evaluation_id not in evaluation_ids:
                continue
            if row.collection_phase != "original":
                raise ValueError("replay must not use extension observations")
            key = _observation_key(
                row, agent, corpus.contexts, context_ids, manifest.action_ranks
            )
            if row.evaluation_id in seen_ids or key in observed:
                raise ValueError("duplicate original replay observation")
            seen_ids.add(row.evaluation_id)
            observed[key] = row
        if seen_ids != evaluation_ids:
            raise ValueError(
                "manifest replay evaluation IDs are absent from the dataset"
            )
        requested_missing = {
            (
                row.agent,
                row.context_id,
                row.parent_episode_id,
                row.seed,
                row.rollout_index,
                row.selected_memory_ids,
                row.collection_phase,
            )
            for row in scope.missing_keys
        }
        seen_missing = set()
        for missing_row in corpus.missing_evaluations:
            identity = (
                missing_row.agent,
                missing_row.context_id,
                missing_row.parent_episode_id,
                missing_row.seed,
                missing_row.rollout_index,
                missing_row.selected_memory_ids,
                missing_row.collection_phase,
            )
            if identity not in requested_missing:
                continue
            if missing_row.collection_phase not in ("original", "schedule"):
                raise ValueError("replay must not use extension missing records")
            key = _observation_key(
                missing_row, agent, corpus.contexts, context_ids, manifest.action_ranks
            )
            if key in observed or key in missing:
                raise ValueError("duplicate or colliding scheduled replay observation")
            missing[key] = missing_row
            seen_missing.add(identity)
        if seen_missing != requested_missing:
            raise ValueError("manifest replay missing keys are absent from the dataset")
    return observed, missing


def _checked_reward(row: MemoryEvaluation) -> float:
    if (
        type(row.reward) not in (int, float)
        or not 0 <= row.reward <= 1
        or not math.isfinite(row.reward)
    ):
        raise ValueError("replay reward must be a finite answer F1 in [0, 1]")
    if type(row.answer_em) not in (int, float) or row.answer_em not in (0, 1):
        raise ValueError("replay answer_em must be 0 or 1")
    if row.status not in ("completed", "truncated"):
        raise ValueError("replay observation status must be completed or truncated")
    return float(row.reward)


def _checked_pair(
    row: MemoryEvaluation, baseline: MemoryEvaluation
) -> tuple[float, float]:
    reward = _checked_reward(row)
    baseline_reward = _checked_reward(baseline)
    if (
        row.baseline_evaluation_id != baseline.evaluation_id
        or baseline.baseline_evaluation_id != baseline.evaluation_id
    ):
        raise ValueError(
            "replay baseline does not identify the same-rollout empty observation"
        )
    delta = row.reward_minus_paired_empty
    if (
        type(delta) not in (int, float)
        or not -1 <= delta <= 1
        or not math.isfinite(delta)
        or not math.isclose(delta, reward - baseline_reward, rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError(
            "replay reward_minus_paired_empty disagrees with the paired baseline"
        )
    if (
        type(baseline.reward_minus_paired_empty) not in (int, float)
        or baseline.reward_minus_paired_empty != 0
    ):
        raise ValueError("empty replay baseline must have zero paired delta")
    return reward, baseline_reward


def _replay_group(
    dataset: MemoryDataset,
    group: _RolloutKey,
    action: tuple[str, ...],
    observed: Mapping[_ObservationKey, MemoryEvaluation],
    missing: Mapping[_ObservationKey, MissingMemoryEvaluation],
) -> MemoryReplayObservation:
    key = (*group, action)
    baseline_key = (*group, ())
    row = observed.get(key)
    absent = missing.get(key)
    baseline = observed.get(baseline_key)
    if row is None and absent is None:
        raise ValueError(
            "selected replay action has neither an original observation nor an explicit missing record"
        )
    if baseline is None and baseline_key not in missing:
        raise ValueError(
            "replay group has no original or explicitly missing empty baseline"
        )
    reward = None
    baseline_reward = None
    if row is not None:
        if baseline is None:
            raise ValueError(
                "observed replay action requires its observed paired empty baseline"
            )
        reward, baseline_reward = _checked_pair(row, baseline)
    elif baseline is not None:
        baseline_reward, _ = _checked_pair(baseline, baseline)
    if absent is not None and (not isinstance(absent.reason, str) or not absent.reason):
        raise ValueError(
            "scheduled missing replay observation requires its recorded reason"
        )
    agent, context_id, parent, environment_seed, rollout = group
    return MemoryReplayObservation(
        agent=agent,
        task_id=dataset.corpora[agent].contexts[context_id].task_id,
        context_id=context_id,
        parent_episode_id=parent,
        environment_seed=environment_seed,
        rollout_index=rollout,
        selected_memory_ids=action,
        status="observed" if row is not None else "missing",
        evaluation_id=row.evaluation_id if row is not None else None,
        reward=reward,
        answer_em=float(row.answer_em) if row is not None else None,
        baseline_evaluation_id=baseline.evaluation_id if baseline is not None else None,
        baseline_reward=baseline_reward,
        paired_delta=reward - baseline_reward
        if reward is not None and baseline_reward is not None
        else None,
        source_status=row.status if row is not None else None,
        missing_reason=absent.reason if absent is not None else None,
    )


def replay_memory_decisions(
    dataset: MemoryDataset, manifest: MemoryManifest, batch: MemoryDecisionBatch
) -> MemoryReplayResult:
    """Replay each committed context decision against every scoped rollout.

    Decision validation also validates the manifest against the source dataset.
    All reward lookup uses the evaluator-owned original records. No selector
    training view, extension record, different parent/seed, or unobserved action
    may provide a replacement reward. Missing observations retain null labels.
    """
    validate_decision_batch(dataset, manifest, batch)
    partition = cast(MemoryPartition, batch.partition)
    observed, missing = _scoped_observations(dataset, manifest, partition)
    actions = {
        (decision.agent, decision.context_id): decision.selected_memory_ids
        for decision in batch.decisions
    }
    groups: set[_RolloutKey] = {
        (key[0], key[1], key[2], key[3], key[4])
        for key in observed.keys() | missing.keys()
    }
    observations = tuple(
        _replay_group(dataset, group, actions[group[:2]], observed, missing)
        for group in sorted(groups)
    )
    task_ids = tuple(getattr(manifest, f"{partition}_task_ids"))
    scopes = tuple(
        MemoryReplayScope(
            agent=agent_scope.agent,
            task_ids=task_ids,
            context_ids=scope.context_ids,
            canonical_observation_count=scope.evaluation_count,
            canonical_missing_count=scope.missing_count,
        )
        for agent_scope in manifest.agent_scopes
        for scope in agent_scope.partitions
        if scope.partition == partition
    )
    return MemoryReplayResult(
        manifest_id=manifest.manifest_id,
        decision_id=batch.decision_id,
        partition=batch.partition,
        method_id=batch.method_id,
        method_seed=batch.method_seed,
        scopes=scopes,
        observations=observations,
    )
