"""Validate and commit selector outputs before evaluator-owned score lookup."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from llm_design_bench.evaluation.memory_protocol import (
    MemoryManifest,
    validate_memory_manifest,
)
from llm_design_bench.evaluation.memory_replay_types import (
    MEMORY_DECISION_SCHEMA_VERSION,
    MemoryDecision,
    MemoryDecisionBatch,
)
from llm_design_bench.evaluation.run_artifacts import atomic_json, result_directory_lock
from llm_design_bench.tasks._memory_archive import read_json_object
from llm_design_bench.tasks.memory_actions import (
    MEMORY_ACTION_SPACE_ID,
    validate_memory_action,
)
from llm_design_bench.tasks.memory_types import MemoryDataset

_METHOD_ID = re.compile(r"[a-z][a-z0-9_]{0,127}\Z")
_PARTITIONS = ("train", "validation", "holdout")


def _validate_header(batch: MemoryDecisionBatch) -> None:
    if type(batch) is not MemoryDecisionBatch:
        raise ValueError("expected a typed MemoryDecisionBatch")
    if (
        type(batch.schema_version) is not int
        or batch.schema_version != MEMORY_DECISION_SCHEMA_VERSION
        or batch.action_space_id != MEMORY_ACTION_SPACE_ID
        or batch.partition not in _PARTITIONS
    ):
        raise ValueError("unknown decision schema, partition, or action space")
    if type(batch.method_id) is not str or not _METHOD_ID.fullmatch(batch.method_id):
        raise ValueError("method_id must be a short lowercase method identifier")
    if type(batch.method_seed) is not int or batch.method_seed < 0:
        raise ValueError("method_seed must be a nonnegative integer, not boolean")


def validate_decision_batch(
    dataset: MemoryDataset, manifest: MemoryManifest, batch: MemoryDecisionBatch
) -> None:
    """Require exactly one legal decision for every selected partition context."""
    validate_memory_manifest(manifest, dataset)
    _validate_header(batch)
    if batch.manifest_id != manifest.manifest_id:
        raise ValueError("decisions belong to a different data manifest")
    expected = {
        (scope.agent, context_id)
        for scope in manifest.agent_scopes
        for part in scope.partitions
        if part.partition == batch.partition
        for context_id in part.context_ids
    }
    observed: list[tuple[str, str]] = []
    for decision in batch.decisions:
        if (
            type(decision) is not MemoryDecision
            or type(decision.agent) is not str
            or type(decision.context_id) is not str
        ):
            raise ValueError("decision must have typed agent and context IDs")
        key = (decision.agent, decision.context_id)
        if key not in expected:
            raise ValueError("decision context is outside the selected partition")
        validate_memory_action(dataset.query(*key), decision.selected_memory_ids)
        observed.append(key)
    if len(set(observed)) != len(observed) or set(observed) != expected:
        raise ValueError("exactly one decision per partition context is required")
    if observed != sorted(observed):
        raise ValueError("decisions must be in canonical agent/context order")


def prepare_memory_decisions(
    dataset: MemoryDataset,
    manifest: MemoryManifest,
    *,
    partition: str,
    method_id: str,
    method_seed: int,
    decisions: Iterable[MemoryDecision],
) -> MemoryDecisionBatch:
    """Bind preselected actions to a dataset split; this function does not score."""
    items = tuple(decisions)
    if any(type(item) is not MemoryDecision for item in items):
        raise ValueError("decisions must be typed MemoryDecision records")
    if any(
        type(item.agent) is not str or type(item.context_id) is not str
        for item in items
    ):
        raise ValueError("decision identities must be strings")
    batch = MemoryDecisionBatch(
        manifest_id=manifest.manifest_id,
        partition=partition,
        method_id=method_id,
        method_seed=method_seed,
        action_space_id=MEMORY_ACTION_SPACE_ID,
        decisions=tuple(sorted(items, key=lambda item: (item.agent, item.context_id))),
    )
    validate_decision_batch(dataset, manifest, batch)
    return batch


def save_memory_decisions(
    batch: MemoryDecisionBatch,
    path: str | Path,
    *,
    dataset: MemoryDataset,
    manifest: MemoryManifest,
) -> Path:
    """Immutable, locked commit of choices; no score lookup occurs here."""
    validate_decision_batch(dataset, manifest, batch)
    target = Path(path)
    with result_directory_lock(target.parent):
        atomic_json(target, {**asdict(batch), "decision_id": batch.decision_id})
    return target


def load_memory_decisions(
    path: str | Path,
    *,
    dataset: MemoryDataset,
    manifest: MemoryManifest,
) -> MemoryDecisionBatch:
    raw = read_json_object(Path(path).read_bytes())
    expected = {
        "manifest_id",
        "partition",
        "method_id",
        "method_seed",
        "action_space_id",
        "decisions",
        "schema_version",
        "decision_id",
    }
    if set(raw) != expected or type(raw["decisions"]) is not list:
        raise ValueError("unknown memory decisions JSON schema")
    items = []
    for row in raw["decisions"]:
        if (
            type(row) is not dict
            or set(row) != {"agent", "context_id", "selected_memory_ids"}
            or type(row["selected_memory_ids"]) is not list
        ):
            raise ValueError("invalid memory decision record schema")
        items.append(MemoryDecision(**row))
    batch = MemoryDecisionBatch(
        **{
            key: value
            for key, value in raw.items()
            if key not in ("decision_id", "decisions")
        },
        decisions=tuple(items),
    )
    validate_decision_batch(dataset, manifest, batch)
    if type(raw["decision_id"]) is not str or raw["decision_id"] != batch.decision_id:
        raise ValueError("memory decision content hash mismatch")
    return batch
