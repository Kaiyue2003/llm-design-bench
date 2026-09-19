"""Evaluator-owned split manifests for memory retrieval development replay.

Version 1 uses original observations of the ten canonical actions, grouped by
task across contexts, parent episodes, and agents. Split fractions are explicit
inputs, not an assertion of an official benchmark split. Only ``selector_view``
crosses the method boundary; manifests and source corpora remain evaluator-owned.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from itertools import chain
from pathlib import Path
from typing import Any, Literal

from llm_design_bench.evaluation.run_artifacts import atomic_json, result_directory_lock
from llm_design_bench.tasks.memory_actions import CANONICAL_MEMORY_ACTION_RANKS
from llm_design_bench.tasks.memory_types import (
    MemoryCorpus,
    MemoryDataset,
    MemoryEvaluation,
    MemoryQuery,
    MemorySelectorView,
    MemoryTrainingExample,
    MissingMemoryEvaluation,
)

MEMORY_MANIFEST_SCHEMA_VERSION = 1
MEMORY_PROTOCOL_ID = "memory-retrieval-original-canonical10-v1"
MEMORY_SPLIT_ALGORITHM = "sha256-task-id-v1"
MemoryPartition = Literal["train", "validation", "holdout"]
_PARTITIONS = ("train", "validation", "holdout")
_ACTION_RANKS = CANONICAL_MEMORY_ACTION_RANKS


@dataclass(frozen=True, slots=True)
class MemorySplitConfig:
    """User-chosen fractions and seed; holdout receives the positive remainder."""

    train_fraction: float
    validation_fraction: float
    split_seed: int
    agents: tuple[str, ...] = ("deepseek",)

    def __post_init__(self) -> None:
        for name in ("train_fraction", "validation_fraction"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number, not a boolean")
            if not 0 < value < 1:
                raise ValueError(f"{name} must be strictly between zero and one")
        if self.train_fraction + self.validation_fraction >= 1:
            raise ValueError("split fractions must leave a positive holdout fraction")
        if type(self.split_seed) is not int or self.split_seed < 0:
            raise ValueError("split_seed must be a nonnegative integer, not a boolean")
        if (
            type(self.agents) is not tuple
            or not self.agents
            or any(
                type(agent) is not str or agent not in ("deepseek", "sol")
                for agent in self.agents
            )
            or len(set(self.agents)) != len(self.agents)
        ):
            raise ValueError(
                "agents must be a nonempty tuple of unique deepseek/sol names"
            )
        object.__setattr__(self, "agents", tuple(sorted(self.agents)))


@dataclass(frozen=True, slots=True)
class MemorySourceFingerprint:
    dataset_id: str
    release_name: str
    archive_sha256: str
    file_sha256: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class MemoryMissingKey:
    """Identity of an absent scheduled observation, without any inferred label."""

    agent: str
    task_id: str
    context_id: str
    parent_episode_id: str
    selected_memory_ids: tuple[str, ...]
    seed: int
    rollout_index: int
    collection_phase: str


@dataclass(frozen=True, slots=True)
class MemoryPartitionScope:
    partition: str
    context_ids: tuple[str, ...]
    evaluation_ids: tuple[str, ...]
    missing_keys: tuple[MemoryMissingKey, ...]
    task_count: int
    context_count: int
    evaluation_count: int
    missing_count: int


@dataclass(frozen=True, slots=True)
class MemoryAgentScope:
    agent: str
    source_task_count: int
    source_context_count: int
    source_evaluation_count: int
    source_missing_count: int
    partitions: tuple[MemoryPartitionScope, ...]


@dataclass(frozen=True, slots=True)
class MemoryManifest:
    """Immutable evaluator artifact. Never pass this object to a selector."""

    schema_version: int
    protocol_id: str
    stage: str
    utility: str
    split_algorithm: str
    group_by: str
    collection_phase: str
    action_ranks: tuple[tuple[int, ...], ...]
    config: MemorySplitConfig
    source: MemorySourceFingerprint
    task_ids: tuple[str, ...]
    train_task_ids: tuple[str, ...]
    validation_task_ids: tuple[str, ...]
    holdout_task_ids: tuple[str, ...]
    quarantined_task_ids: tuple[str, ...]
    agent_scopes: tuple[MemoryAgentScope, ...]
    manifest_id: str


def _plain(value: Any) -> Any:
    """Serialize only our typed immutable records and ordinary JSON primitives."""
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _plain(getattr(value, field.name)) for field in fields(value)
        }
    if type(value) is tuple:
        return [_plain(item) for item in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError(f"unexpected manifest value type: {type(value).__name__}")


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _fingerprint(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _manifest_payload(manifest: MemoryManifest) -> dict[str, Any]:
    if type(manifest) is not MemoryManifest:
        raise ValueError("expected a typed MemoryManifest")
    payload = _plain(manifest)
    payload.pop("manifest_id")
    return payload


def _verify_integrity(manifest: MemoryManifest) -> None:
    payload = _manifest_payload(manifest)
    fixed = {
        "schema_version": MEMORY_MANIFEST_SCHEMA_VERSION,
        "protocol_id": MEMORY_PROTOCOL_ID,
        "stage": "development_replay",
        "utility": "answer_f1",
        "split_algorithm": MEMORY_SPLIT_ALGORITHM,
        "group_by": "task_id_across_all_agents",
        "collection_phase": "original",
        "action_ranks": [list(action) for action in _ACTION_RANKS],
    }
    if any(
        _canonical(payload[name]) != _canonical(value) for name, value in fixed.items()
    ):
        raise ValueError("unknown memory manifest schema or protocol rules")
    if type(manifest.manifest_id) is not str or manifest.manifest_id != _fingerprint(
        payload
    ):
        raise ValueError("memory manifest content hash mismatch")


def _missing_key(row: MissingMemoryEvaluation) -> MemoryMissingKey:
    return MemoryMissingKey(
        agent=row.agent,
        task_id=row.task_id,
        context_id=row.context_id,
        parent_episode_id=row.parent_episode_id,
        selected_memory_ids=tuple(row.selected_memory_ids),
        seed=row.seed,
        rollout_index=row.rollout_index,
        collection_phase=row.collection_phase,
    )


def _task_partitions(
    dataset: MemoryDataset, config: MemorySplitConfig
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Quarantine overlap tasks and split the full shared roster exactly once."""
    if not dataset.corpora or any(
        agent not in dataset.corpora for agent in config.agents
    ):
        raise ValueError("requested agents are not present in the memory dataset")
    rosters = [set(corpus.task_ids) for corpus in dataset.corpora.values()]
    if any(roster != rosters[0] for roster in rosters[1:]):
        raise ValueError("all agent task rosters must agree for a shared task split")
    task_ids = tuple(sorted(rosters[0]))
    quarantined = set(dataset.source_task_ids).intersection(task_ids)
    for corpus in dataset.corpora.values():
        quarantined.update(set(corpus.source_overlap_task_ids).intersection(task_ids))
    eligible = set(task_ids).difference(quarantined)

    def split_key(task_id: str) -> tuple[str, str]:
        digest = _fingerprint(
            {
                "version": MEMORY_SPLIT_ALGORITHM,
                "seed": config.split_seed,
                "task_id": task_id,
            }
        )
        return digest, task_id

    ranked = sorted(eligible, key=split_key)
    train_count = math.floor(len(ranked) * config.train_fraction)
    validation_count = math.floor(len(ranked) * config.validation_fraction)
    if (
        min(train_count, validation_count, len(ranked) - train_count - validation_count)
        < 1
    ):
        raise ValueError(
            "explicit fractions must produce nonempty train, validation, and holdout partitions"
        )
    assignments = {
        "train": tuple(sorted(ranked[:train_count])),
        "validation": tuple(
            sorted(ranked[train_count : train_count + validation_count])
        ),
        "holdout": tuple(sorted(ranked[train_count + validation_count :])),
        "quarantine": tuple(sorted(quarantined)),
    }
    return task_ids, assignments


def _canonical_observations(
    agent: str, corpus: MemoryCorpus
) -> tuple[tuple[MemoryEvaluation, ...], tuple[MissingMemoryEvaluation, ...]]:
    """Require original canonical10 coverage and select actual/missing records."""
    canonical_actions: dict[str, set[tuple[str, ...]]] = {}
    for context_id, context in corpus.contexts.items():
        if len(context.candidate_memory_ids) < 8:
            raise ValueError(
                "canonical10 requires at least eight ranked candidate memories per context"
            )
        canonical_actions[context_id] = {
            tuple(context.candidate_memory_ids[rank - 1] for rank in action)
            for action in _ACTION_RANKS
        }
    original_rows = tuple(
        row for row in corpus.evaluations if row.collection_phase == "original"
    )
    planned_missing = tuple(
        row
        for row in corpus.missing_evaluations
        if row.collection_phase in ("original", "schedule")
    )
    evidence: dict[tuple[str, str, int, int], set[tuple[str, ...]]] = {}
    # Include tail actions in the evidence: a group with only rank-nine
    # observations still owes coverage for the ten canonical actions.
    evidence_rows: Iterable[MemoryEvaluation | MissingMemoryEvaluation] = chain(
        original_rows, planned_missing
    )
    for row in evidence_rows:
        key = (row.context_id, row.parent_episode_id, row.seed, row.rollout_index)
        evidence.setdefault(key, set()).add(tuple(row.selected_memory_ids))
    represented_parents = {(key[0], key[1]) for key in evidence}
    for context_id, context in corpus.contexts.items():
        for parent in context.parent_episode_ids:
            if (context_id, parent) not in represented_parents:
                raise ValueError(
                    f"parent has no original/scheduled evidence: {agent}, {context_id}, {parent}"
                )
    for (context_id, parent, seed, rollout), actions in evidence.items():
        absent = canonical_actions[context_id] - actions
        if absent:
            raise ValueError(
                "incomplete canonical10 coverage; original observations or explicit "
                f"missing records required for {agent}, {context_id}, {parent}, "
                f"seed={seed}, rollout={rollout}: {sorted(absent)!r}"
            )
    selected_rows = tuple(
        row
        for row in original_rows
        if tuple(row.selected_memory_ids) in canonical_actions[row.context_id]
    )
    missing_rows = tuple(
        row
        for row in planned_missing
        if tuple(row.selected_memory_ids) in canonical_actions[row.context_id]
    )
    return selected_rows, missing_rows


def _partition_scope(
    partition: str,
    assigned: tuple[str, ...],
    corpus: MemoryCorpus,
    selected_rows: tuple[MemoryEvaluation, ...],
    missing_rows: tuple[MissingMemoryEvaluation, ...],
) -> MemoryPartitionScope:
    """Freeze sorted record identities and counts for one agent's partition."""
    members = set(assigned)
    context_ids = tuple(
        sorted(
            context_id
            for context_id, context in corpus.contexts.items()
            if context.task_id in members
        )
    )
    evaluation_ids = tuple(
        sorted(row.evaluation_id for row in selected_rows if row.task_id in members)
    )
    missing_keys = tuple(
        sorted(
            (_missing_key(row) for row in missing_rows if row.task_id in members),
            key=lambda key: _canonical(_plain(key)),
        )
    )
    return MemoryPartitionScope(
        partition=partition,
        context_ids=context_ids,
        evaluation_ids=evaluation_ids,
        missing_keys=missing_keys,
        task_count=len(assigned),
        context_count=len(context_ids),
        evaluation_count=len(evaluation_ids),
        missing_count=len(missing_keys),
    )


def _agent_scope(
    agent: str,
    corpus: MemoryCorpus,
    assignments: Mapping[str, tuple[str, ...]],
) -> MemoryAgentScope:
    """Apply shared task assignments to one agent's canonical observations."""
    selected_rows, missing_rows = _canonical_observations(agent, corpus)
    return MemoryAgentScope(
        agent=agent,
        source_task_count=len(corpus.task_ids),
        source_context_count=len(corpus.contexts),
        source_evaluation_count=len(corpus.evaluations),
        source_missing_count=len(corpus.missing_evaluations),
        partitions=tuple(
            _partition_scope(partition, assigned, corpus, selected_rows, missing_rows)
            for partition, assigned in assignments.items()
        ),
    )


def prepare_memory_manifest(
    dataset: MemoryDataset, config: MemorySplitConfig
) -> MemoryManifest:
    """Freeze task grouping and exact original canonical-action source membership.

    All agent rosters must agree. Incomplete observations (including Sol's known
    scheduled missing rows) are counted in their partition, never imputed and
    never used to remove a task from the shared roster. Source-overlap tasks are
    quarantined before splitting; their memories and candidate pools stay intact.
    Every declared parent must have original or scheduled evidence, and every
    evidenced (parent, seed, rollout) must account for all ten canonical actions
    through original observations or explicit missing records.
    """
    if type(config) is not MemorySplitConfig:
        raise ValueError("an explicit MemorySplitConfig is required")
    # Re-run validation even if someone has bypassed frozen dataclass protection.
    config = MemorySplitConfig(
        config.train_fraction,
        config.validation_fraction,
        config.split_seed,
        config.agents,
    )
    task_ids, assignments = _task_partitions(dataset, config)
    agent_scopes = tuple(
        _agent_scope(agent, dataset.corpora[agent], assignments)
        for agent in config.agents
    )
    manifest = MemoryManifest(
        schema_version=MEMORY_MANIFEST_SCHEMA_VERSION,
        protocol_id=MEMORY_PROTOCOL_ID,
        stage="development_replay",
        utility="answer_f1",
        split_algorithm=MEMORY_SPLIT_ALGORITHM,
        group_by="task_id_across_all_agents",
        collection_phase="original",
        action_ranks=_ACTION_RANKS,
        config=config,
        source=MemorySourceFingerprint(
            dataset_id=dataset.dataset_id,
            release_name=dataset.release_name,
            archive_sha256=dataset.archive_sha256,
            file_sha256=tuple(sorted(dataset.file_sha256.items())),
        ),
        task_ids=task_ids,
        train_task_ids=assignments["train"],
        validation_task_ids=assignments["validation"],
        holdout_task_ids=assignments["holdout"],
        quarantined_task_ids=assignments["quarantine"],
        agent_scopes=agent_scopes,
        manifest_id="",
    )
    return replace(manifest, manifest_id=_fingerprint(_manifest_payload(manifest)))


def validate_memory_manifest(manifest: MemoryManifest, dataset: MemoryDataset) -> None:
    """Verify the hash AND recompute membership and counts from the source dataset."""
    _verify_integrity(manifest)
    expected = prepare_memory_manifest(dataset, manifest.config)
    if _canonical(_plain(manifest)) != _canonical(_plain(expected)):
        raise ValueError(
            "memory manifest source, assignments, membership, or counts mismatch"
        )


def save_memory_manifest(manifest: MemoryManifest, path: str | Path) -> Path:
    """Atomically write one JSON manifest, rejecting overwrite or concurrent writers."""
    _verify_integrity(manifest)
    payload = _plain(manifest)
    _canonical(payload)  # Fail on nonfinite values before atomic_json's conversion.
    target = Path(path)
    with result_directory_lock(target.parent):
        atomic_json(target, payload, replace=False)
    return target


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate manifest JSON field: {name}")
        result[name] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"nonfinite manifest JSON number: {value}")


def load_memory_manifest(path: str | Path, dataset: MemoryDataset) -> MemoryManifest:
    """Load an exact v1 schema, then rebuild it from the explicitly supplied source.

    Source filenames are fingerprint metadata only: this function never follows
    paths from the manifest or opens source files named by untrusted JSON.
    """
    raw = json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_invalid_constant,
    )
    if (
        type(raw) is not dict
        or type(raw.get("schema_version")) is not int
        or raw["schema_version"] != MEMORY_MANIFEST_SCHEMA_VERSION
    ):
        raise ValueError("unknown memory manifest schema version")
    if type(raw.get("manifest_id")) is not str:
        raise ValueError("memory manifest content hash is missing")
    payload = {name: value for name, value in raw.items() if name != "manifest_id"}
    if raw["manifest_id"] != _fingerprint(payload):
        raise ValueError("memory manifest content hash mismatch")
    config_data = raw.get("config")
    if (
        type(config_data) is not dict
        or set(config_data)
        != {"train_fraction", "validation_fraction", "split_seed", "agents"}
        or type(config_data["agents"]) is not list
    ):
        raise ValueError("unknown memory manifest configuration schema")
    config = MemorySplitConfig(
        train_fraction=config_data["train_fraction"],
        validation_fraction=config_data["validation_fraction"],
        split_seed=config_data["split_seed"],
        agents=tuple(config_data["agents"]),
    )
    expected = prepare_memory_manifest(dataset, config)
    # Exact canonical JSON comparison validates all nested keys and numeric types,
    # including bool versus int and float counts. A recomputed attacker hash alone
    # cannot authorize alternate rows, task assignments, rules, or source counts.
    if _canonical(raw) != _canonical(_plain(expected)):
        raise ValueError(
            "memory manifest schema, source, assignments, membership, or counts mismatch"
        )
    return expected


def selector_view(
    dataset: MemoryDataset, manifest: MemoryManifest, partition: MemoryPartition
) -> MemorySelectorView:
    """Expose sanitized queries and labels only for the training partition."""
    if partition not in _PARTITIONS:
        raise ValueError("partition must be train, validation, or holdout")
    validate_memory_manifest(manifest, dataset)
    queries: list[MemoryQuery] = []
    training_examples: list[MemoryTrainingExample] = []
    for agent_scope in manifest.agent_scopes:
        scope = next(
            item for item in agent_scope.partitions if item.partition == partition
        )
        agent = agent_scope.agent
        query_by_id = {
            context_id: dataset.query(agent, context_id)
            for context_id in scope.context_ids
        }
        queries.extend(query_by_id.values())
        if partition == "train":
            selected_ids = set(scope.evaluation_ids)
            rows = sorted(
                (
                    row
                    for row in dataset.corpora[agent].evaluations
                    if row.evaluation_id in selected_ids
                ),
                key=lambda row: row.evaluation_id,
            )
            training_examples.extend(
                MemoryTrainingExample(
                    query=query_by_id[row.context_id],
                    selected_memory_ids=tuple(row.selected_memory_ids),
                    reward=row.reward,
                )
                for row in rows
            )
    return MemorySelectorView(
        queries=tuple(queries), training_examples=tuple(training_examples)
    )
