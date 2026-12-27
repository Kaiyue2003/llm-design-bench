from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, cast

import numpy as np
import torch

from llm_design_bench._integer_parameters import (
    optional_nonnegative_integer,
    require_integer,
)
from llm_design_bench.spaces import BoxSpace, DesignSpace, SimplexSpace

if TYPE_CHECKING:
    from llm_design_bench.tasks.base import Task


@dataclass(frozen=True)
class TaskDescription:
    """Plain-language task context for methods that read text, such as LLM optimizers.

    Describe the decisions a method can make and the context it observes.
    For numerical problems each visible column gets one entry, in column order:
    ``design_variables`` describes ``train_designs`` and ``context_variables``
    describes ``train_context`` and ``target_context``. ``OfflineProblem`` checks
    the counts. Other tasks can describe structured decisions such as a memory
    selection without converting them to numerical columns.

    State meaning, not numbers the tensors already carry (bounds, sizes, data).
    Never state the optimum or the best reachable utility, anything about rows
    the method may not see, or a name that identifies a known test function.
    See ``docs/ADDING_TASKS.md``.
    """

    summary: str
    """What is optimized, what one logged row is, where final candidates are scored."""
    design_variables: tuple[str, ...]
    """Decisions and their constraints, in column order for numerical tasks."""
    context_variables: tuple[str, ...]
    """Visible context, in column order for numerical tasks."""
    utility: str
    """What y measures, for example "negative loss, higher is better"."""

    def __post_init__(self) -> None:
        for name in ("summary", "utility"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"description {name} must be a non-empty string")
        for name in ("design_variables", "context_variables"):
            entries = getattr(self, name)
            # A str is itself a sequence, so only an explicit tuple is accepted.
            if not isinstance(entries, tuple):
                raise TypeError(f"description {name} must be a tuple of strings")
            if not all(isinstance(entry, str) and entry.strip() for entry in entries):
                raise ValueError(f"description {name} entries must be non-empty strings")

    def prompt_text(self) -> str:
        """The only metadata text a prompt may contain.

        ``ProblemMetadata`` names (``task_name``, ``objective_name``) are for
        reporting: they can identify a function whose optimum an LLM has memorized.
        """
        return "\n".join(
            [
                self.summary,
                "Design variables:",
                *(f"{i}. {text}" for i, text in enumerate(self.design_variables, 1)),
                "Context variables:",
                *(f"{i}. {text}" for i, text in enumerate(self.context_variables, 1)),
                f"Utility: {self.utility}",
            ]
        )


@dataclass(frozen=True)
class ProblemMetadata:
    task_name: str
    objective_name: str = "utility"
    utility_direction: str = "maximize"
    source: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)
    # Optional here so unit-test problems stay small; BenchmarkTrial requires it.
    description: TaskDescription | None = None

    def __post_init__(self) -> None:
        if not self.task_name:
            raise ValueError("task_name must not be empty")
        if not self.objective_name:
            raise ValueError("objective_name must not be empty")
        if self.utility_direction != "maximize":
            raise ValueError("offline problems must expose maximization utility")
        if self.description is not None and not isinstance(
            self.description, TaskDescription
        ):
            raise TypeError("description must be a TaskDescription")


@dataclass(frozen=True)
class OfflineProblem:
    """The complete data boundary visible to an offline optimization method."""

    train_designs: torch.Tensor
    train_context: torch.Tensor
    train_utility: torch.Tensor
    target_context: torch.Tensor
    design_space: DesignSpace
    metadata: ProblemMetadata

    def __post_init__(self) -> None:
        if not isinstance(self.design_space, DesignSpace):
            raise TypeError("design_space must implement DesignSpace")
        _validate_float_tensor("train_designs", self.train_designs, dimensions=2)
        _validate_float_tensor("train_context", self.train_context, dimensions=2)
        _validate_float_tensor("train_utility", self.train_utility, dimensions=1)
        _validate_float_tensor("target_context", self.target_context, dimensions=1)

        count = len(self.train_designs)
        if count < 1:
            raise ValueError("the offline dataset must not be empty")
        if len(self.train_context) != count or len(self.train_utility) != count:
            raise ValueError("designs, context, and utility must have equal row counts")
        if self.train_designs.shape[1] != self.design_space.dimension:
            raise ValueError("train_designs do not match the design-space dimension")
        if self.train_context.shape[1] != len(self.target_context):
            raise ValueError("target_context must match the logged context dimension")
        description = self.metadata.description
        if description is not None:
            if len(description.design_variables) != self.design_space.dimension:
                raise ValueError(
                    "description design_variables need one entry per design column"
                )
            if len(description.context_variables) != len(self.target_context):
                raise ValueError(
                    "description context_variables need one entry per context column"
                )
        if not (
            self.train_designs.device
            == self.train_context.device
            == self.train_utility.device
            == self.target_context.device
        ):
            raise ValueError("all problem tensors must be on the same device")
        if not (
            self.train_designs.dtype
            == self.train_context.dtype
            == self.train_utility.dtype
            == self.target_context.dtype
        ):
            raise ValueError("all problem tensors must use the same dtype")
        self.design_space.validate(self.train_designs)

    @property
    def description(self) -> TaskDescription | None:
        """Always present for benchmark trials. Standalone problems may omit it."""
        return self.metadata.description

    @property
    def sample_count(self) -> int:
        return len(self.train_designs)

    @property
    def design_dim(self) -> int:
        return self.design_space.dimension

    @property
    def context_dim(self) -> int:
        return int(self.train_context.shape[1])

    @property
    def train_features(self) -> torch.Tensor:
        return torch.cat([self.train_designs, self.train_context], dim=1)

    def features_at_target(self, designs: torch.Tensor) -> torch.Tensor:
        self.design_space.validate(designs)
        if designs.device != self.target_context.device:
            raise ValueError("designs and target_context must be on the same device")
        if designs.dtype != self.target_context.dtype:
            raise ValueError("designs and target_context must use the same dtype")
        context = self.target_context.unsqueeze(0).expand(len(designs), -1)
        return torch.cat([designs, context], dim=1)

    def standardized_utility(
        self,
        minimum_std: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if minimum_std <= 0:
            raise ValueError("minimum_std must be positive")
        mean = self.train_utility.mean()
        std = self.train_utility.std(unbiased=False).clamp_min(minimum_std)
        return (self.train_utility - mean) / std, mean, std

    def to(
        self,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
        *,
        copy: bool = False,
    ) -> "OfflineProblem":
        """Convert tensors, optionally isolating all method-visible input data.

        ``copy=True`` also clones the design space and deeply copies metadata,
        including nested mutable values in ``extra``. With ``copy=False``,
        metadata and the design space remain shared as before.
        """
        dtype = dtype or self.train_designs.dtype

        def convert(value: torch.Tensor) -> torch.Tensor:
            converted = value.to(device=device, dtype=dtype)
            return converted.clone() if copy else converted

        return OfflineProblem(
            train_designs=convert(self.train_designs),
            train_context=convert(self.train_context),
            train_utility=convert(self.train_utility),
            target_context=convert(self.target_context),
            design_space=self.design_space.clone() if copy else self.design_space,
            metadata=deepcopy(self.metadata) if copy else self.metadata,
        )

    @classmethod
    def from_task(
        cls,
        task: Task,
        *,
        design_space: DesignSpace | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        metadata: ProblemMetadata | None = None,
    ) -> "OfflineProblem":
        logged_x = task.logged_x
        designs = torch.as_tensor(
            logged_x.mixtures,
            device=device,
            dtype=dtype,
        ).clone()
        context_array = np.column_stack(
            [logged_x.model_scales, logged_x.training_steps]
        )
        context = torch.as_tensor(context_array, device=device, dtype=dtype).clone()
        utility = torch.as_tensor(task.logged_y, device=device, dtype=dtype).clone()
        target_context = torch.tensor(
            [
                float(getattr(task, "target_model_scale", 1.0)),
                float(getattr(task, "target_training_steps", 1.0)),
            ],
            device=device,
            dtype=dtype,
        )
        if design_space is None:
            bounds = getattr(task, "design_bounds", None)
            if bounds is None:
                design_space = SimplexSpace(int(task.mixture_dim))
            else:
                # Domain metadata must retain precision independently of model
                # tensors; rounded float32 endpoints can lie outside the oracle.
                design_space = BoxSpace(torch.as_tensor(bounds, dtype=torch.float64))
        if metadata is None:
            metric = getattr(task, "metric", None)
            objective_name = getattr(metric, "name", getattr(task, "name", "utility"))
            description = getattr(task, "description", None)
            metadata = ProblemMetadata(
                task_name=str(getattr(task, "name", task.__class__.__name__)),
                objective_name=str(objective_name),
                source=task.__class__.__module__,
                description=description if isinstance(description, TaskDescription) else None,
            )
        return cls(
            train_designs=designs,
            train_context=context,
            train_utility=utility,
            target_context=target_context,
            design_space=design_space,
            metadata=metadata,
        )


@dataclass(frozen=True)
class RunContext:
    method_seed: int
    candidate_budget: int
    device: torch.device | str = torch.device("cpu")
    dtype: torch.dtype = torch.float32
    dataset_seed: int | None = None
    split_seed: int | None = None

    def __post_init__(self) -> None:
        method_seed = require_integer(self.method_seed, name="method_seed")
        if method_seed < 0:
            raise ValueError("method_seed must be non-negative")
        candidate_budget = require_integer(
            self.candidate_budget, name="candidate_budget"
        )
        if candidate_budget < 1:
            raise ValueError("candidate_budget must be positive")
        dataset_seed = optional_nonnegative_integer(
            self.dataset_seed, name="dataset_seed"
        )
        split_seed = optional_nonnegative_integer(self.split_seed, name="split_seed")
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError("dtype must be a torch.dtype")
        if not torch.empty((), dtype=self.dtype).is_floating_point():
            raise TypeError("dtype must be floating point")
        object.__setattr__(self, "method_seed", method_seed)
        object.__setattr__(self, "candidate_budget", candidate_budget)
        object.__setattr__(self, "dataset_seed", dataset_seed)
        object.__setattr__(self, "split_seed", split_seed)
        object.__setattr__(self, "device", torch.device(self.device))

    def make_generator(self) -> torch.Generator:
        # __post_init__ normalizes the device string without narrowing its init type.
        device = cast(torch.device, self.device)
        generator_device = device if device.type in {"cpu", "cuda"} else "cpu"
        generator = torch.Generator(device=generator_device)
        generator.manual_seed(self.method_seed)
        return generator


@dataclass(frozen=True)
class MethodResult:
    """Unevaluated candidates and method-local diagnostics.

    Oracle utilities intentionally do not belong in this object.
    """

    candidates: torch.Tensor
    training_summary: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_float_tensor("candidates", self.candidates, dimensions=2)


def _validate_float_tensor(name: str, value: torch.Tensor, dimensions: int) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if not value.is_floating_point():
        raise TypeError(f"{name} must use a floating-point dtype")
    if value.ndim != dimensions:
        raise ValueError(f"{name} must have {dimensions} dimensions")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
