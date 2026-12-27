"""Public task contract and compatibility protocol for numerical datasets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Generic, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

from llm_design_bench._integer_parameters import require_integer
from llm_design_bench.problem import TaskDescription
from llm_design_bench.types import CandidateBatch

ProblemT = TypeVar("ProblemT")
ResultT = TypeVar("ResultT")


@dataclass(frozen=True)
class TaskRun:
    """A request shared across task families. Each family owns its scoring rules."""

    methods: tuple[str, ...]
    seeds: tuple[int, ...]
    results_dir: Path
    experiment_id: str
    resume: bool = False
    candidate_budget: int | None = None
    device: str = "cpu"

    def __post_init__(self) -> None:
        if isinstance(self.methods, str) or not self.methods or any(
            not isinstance(name, str) or not name.strip() for name in self.methods
        ):
            raise ValueError("methods must be a nonempty sequence of method IDs")
        if len(set(self.methods)) != len(self.methods):
            raise ValueError("methods must be unique")
        seeds = tuple(require_integer(s, name="seed") for s in self.seeds)
        if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be nonempty, unique and non-negative")
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id must not be empty")
        if type(self.resume) is not bool:
            raise TypeError("resume must be boolean")
        if self.candidate_budget is not None:
            budget = require_integer(self.candidate_budget, name="candidate_budget")
            if budget < 1:
                raise ValueError("candidate_budget must be positive")
            object.__setattr__(self, "candidate_budget", budget)
        object.__setattr__(self, "methods", tuple(self.methods))
        object.__setattr__(self, "seeds", seeds)
        object.__setattr__(self, "results_dir", Path(self.results_dir))


class BenchmarkTask(ABC, Generic[ProblemT, ResultT]):
    """Evaluator-owned task. Only the problem may be given to a method.

    A task family defines its submission type, validation, scoring and reporting
    through its execution backend. The public entry point never assumes a
    continuous search space, a fidelity context, or a particular score.
    """

    task_id: str
    method_kind: ClassVar[str]

    @property
    @abstractmethod
    def description(self) -> TaskDescription:
        """Public task semantics, independent of the seed and hidden outcomes."""

    @property
    @abstractmethod
    def method_ids(self) -> tuple[str, ...]:
        """Registered methods for this task's decision interface."""

    @abstractmethod
    def build_problem(self, seed: int) -> ProblemT:
        """Return visible training data and queries without held-out labels."""

    @abstractmethod
    def run(self, request: TaskRun) -> ResultT:
        """Run the native backend, committing decisions before scoring."""


def validate_task_description(task: BenchmarkTask[ProblemT, ResultT]) -> None:
    """Check third-party tasks too, without constructing a problem or a trial."""
    if not isinstance(task.description, TaskDescription):
        raise TypeError(f"task {task.task_id!r} must provide a TaskDescription")


def run_task(
    task: BenchmarkTask[ProblemT, ResultT],
    *,
    methods: Sequence[str],
    seeds: Sequence[int],
    results_dir: str | Path,
    experiment_id: str,
    resume: bool = False,
    candidate_budget: int | None = None,
    device: str = "cpu",
) -> ResultT:
    """Run a task using its own evaluation rules and return its native report."""
    if not isinstance(task, BenchmarkTask):
        raise TypeError("run_task requires a BenchmarkTask from make_task()")
    validate_task_description(task)
    if isinstance(methods, str):
        raise TypeError("pass a sequence of method IDs, e.g. methods=('rank1',)")
    request = TaskRun(
        methods=tuple(methods), seeds=tuple(seeds), results_dir=Path(results_dir),
        experiment_id=experiment_id, resume=resume, candidate_budget=candidate_budget,
        device=device,
    )
    available = task.method_ids
    unknown = [method for method in request.methods if method not in available]
    if unknown:
        raise ValueError(
            f"unsupported methods {unknown} for task {task.task_id!r} "
            f"({task.method_kind}); available: {', '.join(available)}"
        )
    return task.run(request)


@dataclass(frozen=True)
class MetricSpec:
    name: str
    history_column: str
    maximize: bool


class Task(Protocol):
    """Legacy numerical dataset protocol used by make() and OfflineProblem.from_task."""

    mixture_dim: int
    target_model_scale: float
    target_training_steps: float

    @property
    def logged_x(self) -> CandidateBatch: ...

    @property
    def logged_y(self) -> NDArray[np.generic]: ...

    def validate(self, batch: CandidateBatch) -> None: ...

    def predict(self, batch: CandidateBatch) -> NDArray[np.generic]: ...

    def cost(self, batch: CandidateBatch) -> NDArray[np.generic]: ...

    def at_target_fidelity(self, designs: NDArray[np.generic]) -> CandidateBatch: ...
