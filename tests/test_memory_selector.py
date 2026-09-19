"""Selectors see only sanitized views and preserve existing baseline behavior."""

from __future__ import annotations

import random
from dataclasses import fields, replace

import pytest
from memory_fixtures import write_memory_release

from llm_design_bench.evaluation.memory_protocol import (
    MemorySplitConfig,
    prepare_memory_manifest,
    selector_view,
)
from llm_design_bench.optimizers.memory_baselines import (
    MEMORY_BASELINE_IDS,
    MEMORY_BASELINE_VERSION,
    select_memory_baseline,
)
from llm_design_bench.optimizers.memory_selector import (
    MemorySelector,
    create_memory_selector,
)
from llm_design_bench.tasks.memory_retrieval import load_memory_dataset
from llm_design_bench.tasks.memory_types import (
    MemoryCandidate,
    MemoryQuery,
    MemorySelectorView,
    MemoryTrainingExample,
)


@pytest.fixture
def query():
    return MemoryQuery(
        "deepseek",
        "context-train",
        "task-train",
        "Training context",
        tuple(MemoryCandidate(f"memory-{i}", f"Text {i}", "") for i in range(50)),
    )


@pytest.fixture
def training_view(query):
    return MemorySelectorView((query,), (MemoryTrainingExample(query, (), 0.25),))


def test_interface_is_abstract():
    with pytest.raises(TypeError):
        MemorySelector()


@pytest.mark.parametrize("method_id", MEMORY_BASELINE_IDS)
def test_fit_then_select_preserves_baseline_choices(method_id, training_view, query):
    selector = create_memory_selector(method_id, method_seed=38, config={})
    assert isinstance(selector, MemorySelector)
    with pytest.raises(RuntimeError, match="fit must complete"):
        selector.select((query,))
    assert selector.fit(training_view) is None
    queries = tuple(
        replace(query, context_id=f"context-{i}", task_id=f"task-{i}")
        for i in range(20)
    )
    expected = select_memory_baseline(queries, method_id=method_id, method_seed=38)
    assert selector.select(queries) == expected
    assert selector.select(list(reversed(queries))) == expected
    assert selector.select(()) == ()
    assert selector.implementation_version == MEMORY_BASELINE_VERSION
    assert selector.method_id == method_id
    assert selector.method_seed == 38


def test_configuration_is_empty_frozen_snapshot():
    config = {}
    selector = create_memory_selector("empty", method_seed=0, config=config)
    config["injected"] = True
    assert dict(selector.config) == {}
    with pytest.raises(TypeError):
        selector.config["injected"] = True
    with pytest.raises(AttributeError):
        selector.method_seed = 1


@pytest.mark.parametrize("method_id", ["coms", "", None, 1, [], {}])
def test_registry_rejects_unadapted_or_invalid_methods(method_id):
    with pytest.raises(ValueError, match="unknown memory selector"):
        create_memory_selector(method_id, method_seed=0)


@pytest.mark.parametrize("seed", [-1, True, False, 0.0, "0", None])
def test_method_seed_must_be_explicit_nonnegative_integer(seed):
    with pytest.raises(ValueError, match="method_seed"):
        create_memory_selector("empty", method_seed=seed)


@pytest.mark.parametrize("config", [{"epochs": 1}, {"unused": None}, [], (), "", False])
def test_configuration_is_strictly_empty_mapping(config):
    with pytest.raises(ValueError, match="empty configuration mapping"):
        create_memory_selector("rank1", method_seed=0, config=config)


@pytest.mark.parametrize("value", [{}, [], None, object()])
def test_fit_rejects_raw_or_untyped_inputs(value, query):
    selector = create_memory_selector("empty", method_seed=0)
    with pytest.raises(ValueError, match="MemorySelectorView"):
        selector.fit(value)
    with pytest.raises(RuntimeError, match="fit must complete"):
        selector.select((query,))


def test_training_example_must_use_query_from_training_view(training_view, query):
    selector = create_memory_selector("empty", method_seed=0)
    for changed in (
        replace(query, context_id="holdout-context"),
        replace(query, context_text="Different hidden text"),
        replace(query, candidates=tuple(reversed(query.candidates))),
    ):
        invalid = replace(
            training_view,
            training_examples=(MemoryTrainingExample(changed, (), 0.5),),
        )
        with pytest.raises(ValueError, match="absent from the training view"):
            selector.fit(invalid)


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), -0.1, 1.1, True, "0.5"])
def test_fit_rejects_invalid_labels(training_view, reward):
    selector = create_memory_selector("empty", method_seed=0)
    example = replace(training_view.training_examples[0], reward=reward)
    with pytest.raises(ValueError, match="answer_f1"):
        selector.fit(replace(training_view, training_examples=(example,)))


def test_fit_checks_action_support(training_view, query):
    selector = create_memory_selector("empty", method_seed=0)
    unsupported = MemoryTrainingExample(query, (query.candidates[8].memory_id,), 0.5)
    with pytest.raises(ValueError, match="canonical10"):
        selector.fit(replace(training_view, training_examples=(unsupported,)))


def test_fit_checks_example_types(training_view):
    selector = create_memory_selector("empty", method_seed=0)
    with pytest.raises(ValueError, match="MemoryTrainingExample"):
        selector.fit(replace(training_view, training_examples=({},)))
    with pytest.raises(ValueError, match="MemoryQuery"):
        selector.fit(
            replace(
                training_view, training_examples=(MemoryTrainingExample({}, (), 0.5),)
            )
        )


def test_fit_rejects_malformed_example_identity(training_view, query):
    selector = create_memory_selector("empty", method_seed=0)
    malformed = MemoryTrainingExample(replace(query, agent=[]), (), 0.5)
    with pytest.raises(ValueError, match="string identities"):
        selector.fit(replace(training_view, training_examples=(malformed,)))


def test_protocol_training_and_holdout_views_work_end_to_end(tmp_path):
    dataset = load_memory_dataset(write_memory_release(tmp_path, sol_missing=True))
    manifest = prepare_memory_manifest(
        dataset, MemorySplitConfig(0.5, 0.25, 5, ("deepseek", "sol"))
    )
    training = selector_view(dataset, manifest, "train")
    held_out = selector_view(dataset, manifest, "holdout")
    assert training.training_examples
    assert held_out.training_examples == ()
    for method_id in MEMORY_BASELINE_IDS:
        selector = create_memory_selector(method_id, method_seed=38)
        selector.fit(training)
        assert selector.select(held_out.queries) == select_memory_baseline(
            held_out.queries, method_id=method_id, method_seed=38
        )


@pytest.mark.parametrize("value", [{}, "query", iter(())])
def test_select_rejects_non_sequence_inputs(training_view, value):
    selector = create_memory_selector("empty", method_seed=0)
    selector.fit(training_view)
    with pytest.raises(TypeError, match="sequence"):
        selector.select(value)


def test_select_and_fit_validate_sanitized_query_fields(training_view, query):
    selector = create_memory_selector("empty", method_seed=0)
    selector.fit(training_view)
    invalid_queries = (
        {},
        replace(query, task_id=""),
        replace(query, context_text=None),
        replace(query, candidates=({}, *query.candidates[1:])),
        replace(
            query,
            candidates=(replace(query.candidates[0], text=1), *query.candidates[1:]),
        ),
        replace(query, candidates=query.candidates[:-1]),
        replace(query, candidates=(query.candidates[1], *query.candidates[1:])),
    )
    for invalid in invalid_queries:
        with pytest.raises(ValueError):
            selector.select((invalid,))
        with pytest.raises(ValueError):
            selector.fit(MemorySelectorView((invalid,), ()))
    with pytest.raises(ValueError, match="duplicate"):
        selector.select((query, query))


def test_baselines_ignore_training_outcomes_without_retaining_them(
    training_view, query
):
    queries = tuple(replace(query, context_id=f"context-{i}") for i in range(20))
    selector = create_memory_selector("uniform", method_seed=45)
    selector.fit(training_view)
    before_rng = random.getstate()
    decisions = selector.select(queries)
    assert random.getstate() == before_rng
    selector.fit(replace(training_view, training_examples=()))
    assert selector.select(queries) == decisions
    selector.fit(
        replace(
            training_view,
            training_examples=(
                replace(training_view.training_examples[0], reward=0.9),
            ),
        )
    )
    assert selector.select(queries) == decisions
    assert not any(
        isinstance(value, (MemorySelectorView, MemoryQuery, MemoryTrainingExample))
        for value in vars(selector).values()
    )
    assert {field.name for field in fields(MemoryQuery)} == {
        "agent",
        "context_id",
        "task_id",
        "context_text",
        "candidates",
    }
    assert {field.name for field in fields(MemoryCandidate)} == {
        "memory_id",
        "text",
        "title",
    }
