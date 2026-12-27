"""One task catalog. Construction is lazy so discovery needs no external data."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from llm_design_bench.tasks.base import BenchmarkTask, Task, validate_task_description
from llm_design_bench.tasks.data_recipes import DataRecipesTask
from llm_design_bench.tasks.lorahub import LORAHUB_TASKS, LoRAHubTask
from llm_design_bench.tasks.rag_task import RagTask
from llm_design_bench.tasks.synthetic_functions import (
    DEFAULT_SYNTHETIC_FUNCTIONS,
    SyntheticFunctionTask,
)

TaskFactory = Callable[..., BenchmarkTask[Any, Any]]


@dataclass(frozen=True)
class _Entry:
    factory: TaskFactory
    dataset_factory: Callable[..., Task] | None = None


_TASKS: dict[str, _Entry] = {}


def register_task(
    name: str,
    factory: TaskFactory,
    *,
    dataset_factory: Callable[..., Task] | None = None,
) -> None:
    """Register a task factory. Existing names cannot be silently replaced."""
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError("task name must be a nonempty string without surrounding spaces")
    if name in _TASKS:
        raise ValueError(f"task {name!r} is already registered")
    if not callable(factory) or (dataset_factory is not None and not callable(dataset_factory)):
        raise TypeError("task factories must be callable")
    _TASKS[name] = _Entry(factory, dataset_factory)


def task_names() -> tuple[str, ...]:
    """List registered names without opening data, loading checkpoints or fitting."""
    return tuple(sorted(_TASKS))


def _lookup(name: str) -> _Entry:
    try:
        return _TASKS[name]
    except KeyError as exc:
        available = ", ".join(task_names())
        raise KeyError(f"unknown task {name!r}; available tasks: {available}") from exc


def make_task(name: str, **kwargs: Any) -> BenchmarkTask[Any, Any]:
    """Create an evaluator-owned task suitable for run_task()."""
    task = _lookup(name).factory(**kwargs)
    if not isinstance(task, BenchmarkTask):
        raise TypeError(f"factory for {name!r} must return a BenchmarkTask")
    validate_task_description(task)
    return task


def make(name: str, **kwargs: Any) -> Task | BenchmarkTask[Any, Any]:
    """Preserve raw numerical dataset access for existing Python callers."""
    dataset = _lookup(name).dataset_factory
    return dataset(**kwargs) if dataset is not None else make_task(name, **kwargs)


def _data_recipes(**kwargs: Any) -> BenchmarkTask[Any, Any]:
    if "bundle" in kwargs:
        from llm_design_bench.evaluation.data_manifest import make_frozen_data_recipes_task_spec

        return make_frozen_data_recipes_task_spec(**kwargs)

    from llm_design_bench.evaluation.task_specs import make_data_recipes_task_spec

    return make_data_recipes_task_spec(**kwargs)


def _synthetic(function_name: str, **kwargs: Any) -> BenchmarkTask[Any, Any]:
    from llm_design_bench.evaluation.task_specs import make_synthetic_task_spec

    return make_synthetic_task_spec(function_name, **kwargs)


def _memory(**kwargs: Any) -> BenchmarkTask[Any, Any]:
    from llm_design_bench.tasks.memory_task import MemoryTask

    return MemoryTask(**kwargs)


def _rag(**kwargs: Any) -> BenchmarkTask[Any, Any]:
    from llm_design_bench.evaluation.task_specs import make_rag_task_spec

    return make_rag_task_spec(**kwargs)


def _lorahub(task: str, **kwargs: Any) -> BenchmarkTask[Any, Any]:
    from llm_design_bench.evaluation.task_specs import make_lorahub_task_spec

    return make_lorahub_task_spec(task, **kwargs)


for _name in ("data-recipes", "data-recipes-stack-exchange"):
    register_task(_name, _data_recipes, dataset_factory=DataRecipesTask)
register_task(
    "data-recipes-1b",
    lambda **kw: _data_recipes(logged_model_scale=1000, **kw),
    dataset_factory=lambda **kw: DataRecipesTask(logged_model_scale=1000, **kw),
)
for _name in DEFAULT_SYNTHETIC_FUNCTIONS:
    register_task(
        f"synthetic-{_name}",
        partial(_synthetic, _name),
        dataset_factory=partial(SyntheticFunctionTask, _name),
    )
register_task("memory", _memory)
register_task(RagTask.name, _rag, dataset_factory=RagTask)
for _spec in LORAHUB_TASKS.values():
    register_task(
        _spec.registry_name,
        partial(_lorahub, _spec.key),
        dataset_factory=partial(LoRAHubTask, _spec.key),
    )
