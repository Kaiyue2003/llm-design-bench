from dataclasses import astuple

import numpy as np
import pytest
import torch

from llm_design_bench.evaluation.task_specs import make_synthetic_task_spec
from llm_design_bench.evaluation.unified_report import BenchmarkTrial
from llm_design_bench.problem import OfflineProblem, ProblemMetadata, TaskDescription
from llm_design_bench.spaces import SimplexSpace
from llm_design_bench.tasks.data_recipes import (
    DOMAIN_ORDER,
    METRICS,
    data_recipes_description,
)
from llm_design_bench.tasks.synthetic_functions import SYNTHETIC_FUNCTIONS


def _description(designs=2, contexts=2, **overrides):
    fields = {
        "summary": "Toy task.",
        "design_variables": tuple(f"Share {index}." for index in range(designs)),
        "context_variables": tuple(f"Context {index}." for index in range(contexts)),
        "utility": "Negative toy loss.",
    }
    return TaskDescription(**(fields | overrides))


def _problem(description, design_dim=2):
    return OfflineProblem(
        train_designs=torch.full((1, design_dim), 1.0 / design_dim),
        train_context=torch.tensor([[1000.0, 19_500.0]]),
        train_utility=torch.tensor([-1.0]),
        target_context=torch.tensor([1000.0, 19_500.0]),
        design_space=SimplexSpace(design_dim),
        metadata=ProblemMetadata(task_name="toy", description=description),
    )


class _Evaluator:
    def at_target_fidelity(self, designs):
        return designs

    def predict(self, batch):
        return np.zeros(len(batch))


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"summary": "  "}, ValueError),
        ({"utility": ""}, ValueError),
        ({"design_variables": ("Share A.", " ")}, ValueError),
        ({"design_variables": ["Share A.", "Share B."]}, TypeError),
        ({"context_variables": "Model size."}, TypeError),
    ],
)
def test_description_rejects_blank_or_untyped_fields(overrides, error):
    with pytest.raises(error):
        _description(**overrides)


def test_metadata_rejects_plain_text_description():
    with pytest.raises(TypeError, match="TaskDescription"):
        ProblemMetadata(task_name="toy", description="Toy task.")


@pytest.mark.parametrize(
    ("description", "message"),
    [
        (_description(designs=3), "one entry per design column"),
        (_description(contexts=1), "one entry per context column"),
    ],
)
def test_problem_requires_one_entry_per_visible_column(description, message):
    with pytest.raises(ValueError, match=message):
        _problem(description)


def test_benchmark_trial_requires_a_description():
    with pytest.raises(ValueError, match="ADDING_TASKS"):
        BenchmarkTrial(_Evaluator(), _problem(None), np.array([-1.0]))
    BenchmarkTrial(_Evaluator(), _problem(_description()), np.array([-1.0]))


@pytest.mark.parametrize("metric", METRICS, ids=lambda metric: metric.name)
def test_data_recipes_description_matches_every_metric(metric):
    # Builds the problem shape directly: the real task needs a data-recipes checkout.
    problem = _problem(data_recipes_description(metric), design_dim=len(DOMAIN_ORDER))
    assert metric.history_column in problem.metadata.description.utility


@pytest.mark.parametrize("name", sorted(SYNTHETIC_FUNCTIONS))
def test_synthetic_description_is_wired_and_never_names_the_function(name):
    trial = make_synthetic_task_spec(name, logged_samples=4).trial_factory(0)
    description = trial.problem.metadata.description
    text = " ".join(
        field if isinstance(field, str) else " ".join(field)
        for field in astuple(description)
    ).lower()
    spec = SYNTHETIC_FUNCTIONS[name]
    for label in {spec.name, spec.name.replace("_", " "), spec.display_name}:
        assert label.lower() not in text
