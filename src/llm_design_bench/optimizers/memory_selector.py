"""A narrow fit/select boundary for discrete, text-conditioned memory methods.

Only the four outcome-blind baselines are registered here. Continuous data
mixture optimizers are not implicitly adapted to this task. The evaluator owns
the dataset and split manifest; methods receive sanitized training views and
label-free evaluation queries, never those evaluator-owned objects.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from math import isfinite
from types import MappingProxyType

from llm_design_bench.evaluation.memory_replay_types import MemoryDecision
from llm_design_bench.optimizers.memory_baselines import (
    MEMORY_BASELINE_IDS,
    MEMORY_BASELINE_VERSION,
    select_memory_baseline,
)
from llm_design_bench.tasks.memory_actions import (
    canonical_memory_actions,
    validate_memory_action,
)
from llm_design_bench.tasks.memory_types import (
    MemoryCandidate,
    MemoryQuery,
    MemorySelectorView,
    MemoryTrainingExample,
)


class MemorySelector(ABC):
    """Contract independent of the continuous BBO ``optimize`` interface.

    The runner must supply a training-partition view to ``fit`` before selecting
    actions. This is an API isolation boundary, not a sandbox against hostile
    Python code or proof of partition membership supplied by arbitrary callers.
    """

    @abstractmethod
    def fit(self, training_view: MemorySelectorView) -> None:
        """Fit using only the evaluator's sanitized training view."""

    @abstractmethod
    def select(self, queries: Sequence[MemoryQuery]) -> tuple[MemoryDecision, ...]:
        """Return exactly one legal ordered action for each label-free query."""


def _validate_queries(
    queries: Sequence[MemoryQuery],
) -> dict[tuple[str, str], MemoryQuery]:
    if not isinstance(queries, Sequence) or isinstance(queries, (str, bytes)):
        raise TypeError("queries must be a sequence of MemoryQuery objects")
    indexed = {}
    for query in queries:
        if type(query) is not MemoryQuery:
            raise ValueError("queries must contain only MemoryQuery objects")
        if (
            any(
                type(value) is not str or not value
                for value in (query.agent, query.context_id, query.task_id)
            )
            or type(query.context_text) is not str
        ):
            raise ValueError("queries require string identities and context text")
        for candidate in query.candidates:
            if type(candidate) is not MemoryCandidate or any(
                type(value) is not str
                for value in (candidate.memory_id, candidate.text, candidate.title)
            ):
                raise ValueError("queries require typed MemoryCandidate text fields")
        canonical_memory_actions(query)
        identity = (query.agent, query.context_id)
        if identity in indexed:
            raise ValueError("duplicate selector query")
        indexed[identity] = query
    return indexed


def _validate_training_view(training_view: MemorySelectorView) -> None:
    if type(training_view) is not MemorySelectorView:
        raise ValueError("fit requires a sanitized MemorySelectorView")
    queries = _validate_queries(training_view.queries)
    for example in training_view.training_examples:
        if type(example) is not MemoryTrainingExample:
            raise ValueError("training examples must be MemoryTrainingExample objects")
        query = example.query
        if type(query) is not MemoryQuery:
            raise ValueError("training example requires a MemoryQuery")
        _validate_queries((query,))
        # Equality also checks the text and complete ordered pool. An identity
        # match alone must not allow a different query or pool into training.
        if queries.get((query.agent, query.context_id)) != query:
            raise ValueError("training example query is absent from the training view")
        validate_memory_action(query, example.selected_memory_ids)
        if (
            type(example.reward) not in (int, float)
            or not isfinite(example.reward)
            or not 0 <= example.reward <= 1
        ):
            raise ValueError("training reward must be finite answer_f1 in [0, 1]")


class _MemoryBaselineSelector(MemorySelector):
    """Lifecycle adapter without retaining labels or altering baseline choices."""

    def __init__(self, method_id: str, method_seed: int) -> None:
        self._method_id = method_id
        self._method_seed = method_seed
        self._config: Mapping[str, object] = MappingProxyType({})
        self._is_fitted = False

    @property
    def method_id(self) -> str:
        return self._method_id

    @property
    def method_seed(self) -> int:
        return self._method_seed

    @property
    def config(self) -> Mapping[str, object]:
        return self._config

    @property
    def implementation_version(self) -> str:
        return MEMORY_BASELINE_VERSION

    def fit(self, training_view: MemorySelectorView) -> None:
        _validate_training_view(training_view)
        self._is_fitted = True

    def select(self, queries: Sequence[MemoryQuery]) -> tuple[MemoryDecision, ...]:
        if not self._is_fitted:
            raise RuntimeError("fit must complete before select")
        _validate_queries(queries)
        return select_memory_baseline(
            queries, method_id=self.method_id, method_seed=self.method_seed
        )


def create_memory_selector(
    method_id: str,
    *,
    method_seed: int,
    config: Mapping[str, object] | None = None,
) -> MemorySelector:
    """Construct a supported selector with an explicit reproducibility seed.

    Baselines have no tunable configuration: unknown keys are errors, not
    silently ignored settings. Seeds distinguish method choices, not fresh
    environment or LLM rollouts.
    """
    if type(method_id) is not str or method_id not in MEMORY_BASELINE_IDS:
        raise ValueError(f"unknown memory selector: {method_id!r}")
    if type(method_seed) is not int or method_seed < 0:
        raise ValueError("method_seed must be a nonnegative integer, not boolean")
    if config is not None and (not isinstance(config, Mapping) or len(config) != 0):
        raise ValueError("memory baselines accept only an empty configuration mapping")
    return _MemoryBaselineSelector(method_id, method_seed)
