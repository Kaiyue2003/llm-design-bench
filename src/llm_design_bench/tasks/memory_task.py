"""Memory retrieval as a task with a discrete, per-query selector interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

from llm_design_bench.evaluation.memory_plan import freeze_memory_plan
from llm_design_bench.evaluation.memory_protocol import MemoryManifest, selector_view
from llm_design_bench.evaluation.memory_run_io import MemoryRunOutcome
from llm_design_bench.optimizers.memory_baselines import MEMORY_BASELINE_IDS
from llm_design_bench.problem import TaskDescription
from llm_design_bench.tasks.base import BenchmarkTask, TaskRun
from llm_design_bench.tasks.memory_types import (
    MEMORY_DESCRIPTION,
    MemoryDataset,
    MemoryQuery,
    MemorySelectorView,
)


@dataclass(frozen=True, slots=True)
class MemoryProblem:
    """Only training examples have labels. Evaluation queries are outcome-free."""

    description: ClassVar[TaskDescription] = MEMORY_DESCRIPTION
    training_view: MemorySelectorView
    queries: tuple[MemoryQuery, ...]


class MemoryTask(BenchmarkTask[MemoryProblem, tuple[MemoryRunOutcome, ...]]):
    """Bind a verified split to the original canonical-action replay protocol."""

    task_id = "memory"
    method_kind = "memory_selector"
    description = MEMORY_DESCRIPTION

    def __init__(
        self,
        *,
        dataset: MemoryDataset,
        manifest: MemoryManifest,
        partition: Literal["validation", "holdout"],
    ) -> None:
        if type(partition) is not str or partition not in ("validation", "holdout"):
            raise ValueError("memory partition must be validation or holdout")
        self._dataset = dataset
        self._manifest = manifest
        self._partition = partition

    @property
    def method_ids(self) -> tuple[str, ...]:
        return MEMORY_BASELINE_IDS

    def build_problem(self, seed: int) -> MemoryProblem:
        """The manifest fixes the data. Only the selector uses the method seed."""
        if type(seed) is not int or seed < 0:
            raise ValueError("memory seed must be a nonnegative integer")
        training = selector_view(self._dataset, self._manifest, "train")
        evaluation = selector_view(self._dataset, self._manifest, self._partition)
        return MemoryProblem(training_view=training, queries=evaluation.queries)

    def run(self, request: TaskRun) -> tuple[MemoryRunOutcome, ...]:
        # The native runner also uses this task to build the selector inputs.
        from llm_design_bench.evaluation.memory_run import run_memory_plan

        if request.device != "cpu":
            raise ValueError("memory selectors require device='cpu'")
        if request.candidate_budget not in (None, 1):
            raise ValueError(
                "memory requires one decision per context (candidate_budget=1)"
            )
        plan = freeze_memory_plan(
            self._dataset,
            self._manifest,
            experiment_id=request.experiment_id,
            partition=self._partition,
            methods=request.methods,
            method_seeds=request.seeds,
        )
        return run_memory_plan(
            self._dataset,
            self._manifest,
            plan,
            request.results_dir,
            resume=request.resume,
        )
