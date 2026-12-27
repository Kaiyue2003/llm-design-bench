from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from llm_design_bench.evaluation.data_manifest import stratified_percentile_mask
from llm_design_bench.evaluation.logged_data import LoggedDatasetView
from llm_design_bench.evaluation.lorahub_manifest import verify_lorahub
from llm_design_bench.evaluation.unified_report import (
    BenchmarkTaskSpec,
    BenchmarkTrial,
)
from llm_design_bench.problem import OfflineProblem, ProblemMetadata
from llm_design_bench.tasks.data_recipes import (
    DOMAIN_ORDER,
    MODEL_SCALE_LABELS,
    DataRecipesTask,
)
from llm_design_bench.tasks.lorahub import (
    BUNDLED_SHA256,
    LoRAHubTask,
    Oracle,
    bottom40,
    normalize_accuracy,
)
from llm_design_bench.tasks.synthetic_functions import (
    CATEGORY_DISPLAY_NAMES,
    SYNTHETIC_FUNCTIONS,
    SyntheticFunctionTask,
    synthetic_description,
)
from llm_design_bench.types import CandidateBatch


def make_rag_task_spec(
    *, root: str | Path, generate: Callable[..., list[str]] | None = None
) -> BenchmarkTaskSpec:
    """Load only the release during construction. Scoring loads the retrieval cache."""
    from llm_design_bench.tasks import rag_spec
    from llm_design_bench.tasks.rag_task import RagTask

    task = RagTask(root, generate=generate)
    problem = OfflineProblem.from_task(
        task,
        dtype=torch.float64,
        metadata=ProblemMetadata(
            task_name=task.name, objective_name="answer_f1",
            source=rag_spec.SPEC_VERSION, description=task.description,
        ),
    )
    reference = rag_spec.OFFLINE_DATA
    trial = BenchmarkTrial(
        evaluator_task=task, problem=problem,
        reference_utility=np.array([reference["y_min"], reference["y_max"]]),
        d_best_utility=float(task.logged_y.max()),
    )
    return BenchmarkTaskSpec(
        task_id=task.name, display_name="HotpotQA RAG", suite="rag",
        category="retrieval", category_display_name="Retrieval",
        description=task.description,
        trial_factory=lambda seed: trial,
        normalization_reference_id=f"{rag_spec.SPEC_VERSION}_full_logged",
    )


def make_synthetic_task_spec(
    function_name: str,
    *,
    logged_samples: int = 256,
) -> BenchmarkTaskSpec:
    """Build a task spec whose logged dataset is paired with the method seed."""

    if logged_samples < 1:
        raise ValueError("logged_samples must be positive")
    try:
        function_spec = SYNTHETIC_FUNCTIONS[function_name]
    except KeyError as exc:
        available = ", ".join(sorted(SYNTHETIC_FUNCTIONS))
        raise KeyError(
            f"unknown synthetic function {function_name!r}; available: {available}"
        ) from exc

    description = synthetic_description(function_spec)

    def trial_factory(seed: int) -> BenchmarkTrial:
        task = SyntheticFunctionTask(
            function_name,
            logged_samples=logged_samples,
            seed=seed,
        )
        problem = OfflineProblem.from_task(
            task,
            metadata=ProblemMetadata(
                task_name=task.name,
                objective_name=task.name,
                source=task.spec.source,
                description=description,
                extra={
                    "logged_samples": logged_samples,
                    "utility_transform": "negative_objective",
                },
            ),
        )
        return BenchmarkTrial(
            evaluator_task=task,
            problem=problem,
            reference_utility=task.logged_y,
            dataset_seed=seed,
            d_best_utility=float(task.logged_y.max()),
        )

    return BenchmarkTaskSpec(
        task_id=function_spec.name,
        display_name=function_spec.display_name,
        suite="synthetic",
        category=function_spec.category,
        category_display_name=CATEGORY_DISPLAY_NAMES[function_spec.category],
        description=description,
        trial_factory=trial_factory,
        normalization_reference_id=(f"synthetic_{function_spec.name}_paired_logged"),
        evaluator_id=f"synthetic-{function_spec.name}",
    )


def make_data_recipes_task_spec(
    *,
    data_recipes_root: str | Path | None = None,
    metric_index: int = 4,
    logged_model_scale: float | None = None,
    train_min_percentile: float = 0.0,
    train_max_percentile: float = 40.0,
) -> BenchmarkTaskSpec:
    """Build the primary multi-scale or fixed-scale LLM-DM task spec.

    Percentiles are computed within each model scale, then merged in original
    source order. Fixed-scale settings take a subset of those visible rows,
    without re-splitting. Both use the unfiltered full logged reference.

    Formal runs should use the shared frozen-data manifest API instead, so all
    methods consume identical versioned arrays rather than re-reading a pickle.
    """

    full_task = DataRecipesTask(
        data_recipes_root=data_recipes_root,
        metric_index=metric_index,
    )
    if logged_model_scale is not None and logged_model_scale not in MODEL_SCALE_LABELS:
        raise ValueError("logged_model_scale is not a supported scale")
    mask = stratified_percentile_mask(
        full_task.logged_y,
        full_task.logged_x.model_scales,
        min_percentile=train_min_percentile,
        max_percentile=train_max_percentile,
    )
    if logged_model_scale is not None:
        mask &= full_task.logged_x.model_scales == logged_model_scale
    if not mask.any():
        raise ValueError("selected setting has no rows in the main visible dataset")
    visible_task = LoggedDatasetView(
        full_task,
        CandidateBatch(
            full_task.logged_x.mixtures[mask],
            full_task.logged_x.model_scales[mask],
            full_task.logged_x.training_steps[mask],
        ),
        full_task.logged_y[mask],
    )
    setting = "multi_scale" if logged_model_scale is None else "fixed_scale"
    metric_key = visible_task.metric.name.removesuffix("_cross_entropy")
    task_id = f"data_recipes_{metric_key}"
    display_name = "LLM-DM"
    if metric_index != 4:
        display_name += f" ({visible_task.metric.name})"
    if logged_model_scale is not None:
        scale_label = MODEL_SCALE_LABELS[int(logged_model_scale)]
        task_id += f"_{scale_label.lower()}"
        display_name += f" ({scale_label} logged)"
    problem = OfflineProblem.from_task(
        visible_task,
        dtype=torch.float64,
        metadata=ProblemMetadata(
            task_name=task_id,
            objective_name=visible_task.metric.name,
            source="data-recipes",
            description=full_task.description,
            extra={
                "setting": setting,
                "logged_model_scale": logged_model_scale,
                "train_min_percentile": train_min_percentile,
                "train_max_percentile": train_max_percentile,
                "split_group_by": "model_scale",
                "quantile_method": "linear",
                "quantile_bounds": "inclusive",
                "domain_order": list(DOMAIN_ORDER),
                "visible_row_ids": full_task.logged_row_ids[mask].tolist(),
                "target_model_scale": visible_task.target_model_scale,
                "target_training_steps": visible_task.target_training_steps,
                "utility_transform": (
                    "identity" if visible_task.metric.maximize else "negative_loss"
                ),
            },
        ),
    )
    trial = BenchmarkTrial(
        evaluator_task=full_task,
        problem=problem,
        reference_utility=full_task.logged_y,
        dataset_seed=None,
        split_seed=None,
        d_best_utility=float(np.max(visible_task.logged_y)),
    )

    def trial_factory(seed: int) -> BenchmarkTrial:
        del seed
        return trial

    return BenchmarkTaskSpec(
        task_id=task_id,
        display_name=display_name,
        suite="data_mixture",
        category="data_mixture",
        category_display_name="Data Mixture",
        description=full_task.description,
        trial_factory=trial_factory,
        normalization_reference_id=f"data_recipes_metric_{metric_index}_full_logged",
    )


class _AccuracyEvaluator:
    """The shared runner needs raw utility to report both accuracy and refnorm."""

    def __init__(self, task: LoRAHubTask):
        self.task = task

    def at_target_fidelity(self, designs: np.ndarray) -> CandidateBatch:
        return self.task.at_target_fidelity(designs)

    def predict(self, batch: CandidateBatch) -> np.ndarray:
        return self.task.accuracy(batch)


def make_lorahub_task_spec(
    task: str, *, data_root: str | Path | None = None, oracle: Oracle
) -> BenchmarkTaskSpec:
    """Use a frozen, seed-independent visible split and a raw-accuracy oracle."""
    root = Path(data_root).expanduser().resolve() if data_root is not None else None
    identity = BUNDLED_SHA256 if root is None else verify_lorahub(root)
    adapter = LoRAHubTask(task, data_root=root, oracle=oracle)
    raw = adapter.reference()
    ids, stats = bottom40(raw, discrete_questions=adapter.spec.discrete_questions)
    if not np.array_equal(adapter.logged_y, normalize_accuracy(raw[ids], raw)):
        raise ValueError("Visible utility does not match the full reference")
    problem = OfflineProblem.from_task(
        adapter,
        dtype=torch.float64,
        metadata=ProblemMetadata(
            task_name=adapter.name,
            objective_name=adapter.metric.name,
            source="lorahub",
            description=adapter.description,
            extra={"training_utility_transform": "reference_minmax"},
        ),
    )
    trial = BenchmarkTrial(
        evaluator_task=_AccuracyEvaluator(adapter),
        problem=problem,
        reference_utility=raw,
        d_best_utility=stats["cutoff"],
    )
    return BenchmarkTaskSpec(
        task_id=adapter.name,
        display_name=adapter.display_name,
        suite="lorahub",
        category=adapter.category,
        category_display_name=adapter.category_display_name,
        description=adapter.description,
        trial_factory=lambda seed: trial,
        normalization_reference_id=f"{adapter.name}_full_{identity}",
    )
