"""Immutable identities and evaluator outputs for finite-action memory replay."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal

MEMORY_DECISION_SCHEMA_VERSION = 1
MEMORY_REPLAY_SCHEMA_VERSION = 1


def _action_ids(value: object) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)) or any(
        type(item) is not str or not item for item in value
    ):
        raise ValueError("selected_memory_ids must be a tuple/list of nonempty strings")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class MemoryDecision:
    agent: str
    context_id: str
    selected_memory_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "selected_memory_ids", _action_ids(self.selected_memory_ids)
        )


@dataclass(frozen=True, slots=True)
class MemoryDecisionBatch:
    """Committed choices; method_seed is NOT an environment rollout seed."""

    manifest_id: str
    partition: str
    method_id: str
    method_seed: int
    action_space_id: str
    decisions: tuple[MemoryDecision, ...]
    schema_version: int = MEMORY_DECISION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "decisions", tuple(self.decisions))

    @property
    def decision_id(self) -> str:
        encoded = json.dumps(
            asdict(self),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class MemoryReplayObservation:
    agent: str
    task_id: str
    context_id: str
    parent_episode_id: str
    environment_seed: int
    rollout_index: int
    selected_memory_ids: tuple[str, ...]
    status: Literal["observed", "missing"]
    evaluation_id: str | None
    reward: float | None
    answer_em: float | None
    baseline_evaluation_id: str | None
    baseline_reward: float | None
    paired_delta: float | None
    source_status: str | None
    missing_reason: str | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "selected_memory_ids", _action_ids(self.selected_memory_ids)
        )


@dataclass(frozen=True, slots=True)
class MemoryReplayScope:
    """Full partition scope, independent of the method's selected actions."""

    agent: str
    task_ids: tuple[str, ...]
    context_ids: tuple[str, ...]
    canonical_observation_count: int
    canonical_missing_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_ids", tuple(self.task_ids))
        object.__setattr__(self, "context_ids", tuple(self.context_ids))


@dataclass(frozen=True, slots=True)
class MemoryReplayResult:
    manifest_id: str
    decision_id: str
    partition: str
    method_id: str
    method_seed: int
    scopes: tuple[MemoryReplayScope, ...]
    observations: tuple[MemoryReplayObservation, ...]
    schema_version: int = MEMORY_REPLAY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "scopes", tuple(self.scopes))
        object.__setattr__(self, "observations", tuple(self.observations))
