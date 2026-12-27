"""Immutable memory-release records and deliberately narrow selector inputs.

The dataset/corpus records belong to the evaluator. Give a method only the
allowlisted query/training views produced by the memory protocol, not a dataset.
This is an API boundary, not a sandbox against hostile code in the same process.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar

from llm_design_bench.problem import TaskDescription


MEMORY_DESCRIPTION = TaskDescription(
    summary=(
        "Choose memories to help an agent answer each query. Each training example "
        "pairs a query and a recorded selection with its observed answer score."
    ),
    design_variables=(
        "Return one ordered tuple of memory IDs per query. Select no memories, "
        "one memory at rank 1 through 8, or the pair at ranks 1 and 2 in that order.",
    ),
    context_variables=(
        "The agent's context before the selection.",
        "The original list of candidate memories, each with an ID, title and text. "
        "Ranks start at 1.",
    ),
    utility="Maximize the recorded answer F1 for the selected action.",
)


def _tuples(instance: object, *names: str) -> None:
    for name in names:
        object.__setattr__(instance, name, tuple(getattr(instance, name)))


@dataclass(frozen=True, slots=True)
class MemoryUnit:
    memory_id: str
    text: str
    title: str
    source_task_id: str
    source_episode_id: str


@dataclass(frozen=True, slots=True)
class MemoryContext:
    agent: str
    context_id: str
    task_id: str
    context_text: str
    candidate_memory_ids: tuple[str, ...]
    parent_episode_ids: tuple[str, ...]
    decision_idx: int
    pool_policy: str

    def __post_init__(self) -> None:
        _tuples(self, "candidate_memory_ids", "parent_episode_ids")


@dataclass(frozen=True, slots=True)
class MemoryEvaluation:
    agent: str
    evaluation_id: str
    context_id: str
    task_id: str
    parent_episode_id: str
    selected_memory_ids: tuple[str, ...]
    reward: float
    answer_em: float
    seed: int
    rollout_index: int
    baseline_evaluation_id: str
    reward_minus_paired_empty: float
    collection_phase: str
    status: str
    prediction: str

    def __post_init__(self) -> None:
        _tuples(self, "selected_memory_ids")


@dataclass(frozen=True, slots=True)
class MissingMemoryEvaluation:
    agent: str
    task_id: str
    context_id: str
    parent_episode_id: str
    selected_memory_ids: tuple[str, ...]
    seed: int
    rollout_index: int
    collection_phase: str
    reason: str

    def __post_init__(self) -> None:
        _tuples(self, "selected_memory_ids")


@dataclass(frozen=True, slots=True)
class MemoryCorpus:
    agent: str
    contexts: Mapping[str, MemoryContext]
    evaluations: tuple[MemoryEvaluation, ...]
    missing_evaluations: tuple[MissingMemoryEvaluation, ...]
    task_ids: tuple[str, ...]
    source_overlap_task_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "contexts", MappingProxyType(dict(self.contexts)))
        _tuples(
            self,
            "evaluations",
            "missing_evaluations",
            "task_ids",
            "source_overlap_task_ids",
        )


@dataclass(frozen=True, slots=True)
class MemoryCandidate:
    """Selector-visible store text; no source-task labels or episode metadata."""

    memory_id: str
    text: str
    title: str


@dataclass(frozen=True, slots=True)
class MemoryQuery:
    agent: str
    context_id: str
    task_id: str
    context_text: str
    candidates: tuple[MemoryCandidate, ...]

    def __post_init__(self) -> None:
        _tuples(self, "candidates")


@dataclass(frozen=True, slots=True)
class MemoryTrainingExample:
    """Only a training-partition observation may become a supervised example."""

    query: MemoryQuery
    selected_memory_ids: tuple[str, ...]
    reward: float

    def __post_init__(self) -> None:
        _tuples(self, "selected_memory_ids")


@dataclass(frozen=True, slots=True)
class MemorySelectorView:
    description: ClassVar[TaskDescription] = MEMORY_DESCRIPTION
    queries: tuple[MemoryQuery, ...]
    training_examples: tuple[MemoryTrainingExample, ...]

    def __post_init__(self) -> None:
        _tuples(self, "queries", "training_examples")


@dataclass(frozen=True, slots=True)
class MemoryDataset:
    """Validated, evaluator-owned release; build it via load_memory_dataset.

    Source identity is about the archived inputs, not a trained model or a fresh
    final test. Mapping snapshots cannot mutate when caller dictionaries change.
    """

    release_name: str
    archive_sha256: str
    file_sha256: Mapping[str, str]
    memories: Mapping[str, MemoryUnit]
    corpora: Mapping[str, MemoryCorpus]
    source_task_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("file_sha256", "memories", "corpora"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        _tuples(self, "source_task_ids")

    @property
    def dataset_id(self) -> str:
        payload = {
            "adapter_schema_version": 1,
            "release_name": self.release_name,
            "archive_sha256": self.archive_sha256,
            "file_sha256": dict(self.file_sha256),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def query(self, agent: str, context_id: str) -> MemoryQuery:
        """Construct an allowlisted query, never copy a raw release row."""

        context = self.corpora[agent].contexts[context_id]
        candidates = tuple(
            MemoryCandidate(unit.memory_id, unit.text, unit.title)
            for memory_id in context.candidate_memory_ids
            for unit in (self.memories[memory_id],)
        )
        return MemoryQuery(
            agent=context.agent,
            context_id=context.context_id,
            task_id=context.task_id,
            context_text=context.context_text,
            candidates=candidates,
        )
